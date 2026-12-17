import argparse
import gc
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, EsmModel

from losses_and_ema import (
    AA_ORDER, build_phys_table, DeepESMLoRA, ModelEMA,
    v9_multitask_loss, v9_kac_loss,
)
from protein_context import _compute_crop, _pool4_full, _slice_win61_from_full
from metrics import select_task_threshold, eval_binary
from balanced_eval import run_table3_ksucc_repeats

AA_TO_ID = {c: i + 1 for i, c in enumerate(AA_ORDER)}
TASKS = ["Kcr", "Ksucc", "Kac"]
EXTRA_CTX_DIM = 2560 + 2560 + 9


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _unit_vec(v):
    return v / max(float(np.linalg.norm(v)), 1e-6)


def _extract_pos9(seq_ctx: str, c_local: int, full_prot_len: int, full_c_idx: int, rel_pos: float, has_full: int):
    L = max(len(seq_ctx), 1)
    plen = max(int(full_prot_len), L, 1)
    fc = max(0, min(int(full_c_idx), plen - 1)) if full_c_idx >= 0 else c_local
    rp = float(rel_pos) if rel_pos >= 0 else (fc / max(plen - 1, 1))
    dist_n = min(fc, 200) / 200.0
    dist_c = min(max(plen - 1 - fc, 0), 200) / 200.0
    is_nt = 1.0 if (fc <= 30 and plen > 61) else 0.0
    is_ct = 1.0 if ((plen - 1 - fc) <= 30 and plen > 61) else 0.0
    log_plen = math.log1p(plen) / 8.0
    lo50, hi50 = max(0, c_local - 50), min(L, c_local + 51)
    sub50 = seq_ctx[lo50:hi50]
    k_dens = sum(1 for ch in seq_ctx if ch == "K") / L
    kr_dens50 = sum(1 for ch in sub50 if ch in ("K", "R")) / max(len(sub50), 1)
    return np.array([rp, dist_n, dist_c, is_nt, is_ct, log_plen, k_dens, kr_dens50, float(has_full)], dtype=np.float32)


@torch.no_grad()
def build_esm3b_bioclean_cache(df: pd.DataFrame, uniprot_seqs: dict, esm3b_dir: str,
                               cache_dir: Path, prefix: str, kac_mask: np.ndarray, max_crop: int = 510):
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / f"{prefix}_bioclean_3b.done"
    if marker.is_file():
        print(f"[CacheBioClean-3B] Reusing {prefix} cache", flush=True)
        return

    t0 = time.time()
    dev = torch.device("cuda")
    N = len(df)
    seqs = df["Dynamic_Sequence"].astype(str).tolist()
    centers = df["Center_K_Index"].to_numpy(int)
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    off_tok = np.zeros(N + 1, dtype=np.int64)
    off_tok[1:] = np.cumsum(lens + 2)
    kac_rows = np.nonzero(kac_mask)[0].astype(np.int64)
    kac_pos_map = {int(gi): ki for ki, gi in enumerate(kac_rows)}
    N_kac = max(len(kac_rows), 1)

    np.save(cache_dir / f"{prefix}_off_tok.npy", off_tok)
    np.save(cache_dir / f"{prefix}_kac_rows.npy", kac_rows)

    mm_h32 = np.lib.format.open_memmap(cache_dir / f"{prefix}_h32.npy", mode="w+", dtype=np.float16, shape=(int(off_tok[-1]), 2560))
    mm_fpool = np.lib.format.open_memmap(cache_dir / f"{prefix}_fpool.npy", mode="w+", dtype=np.float16, shape=(N, 4, 2560))
    mm_pos9 = np.lib.format.open_memmap(cache_dir / f"{prefix}_pos9.npy", mode="w+", dtype=np.float32, shape=(N, 9))
    mm_kh32 = np.lib.format.open_memmap(cache_dir / f"{prefix}_kac_fh32.npy", mode="w+", dtype=np.float16, shape=(N_kac, 61, 2560))
    mm_kmask = np.lib.format.open_memmap(cache_dir / f"{prefix}_kac_fmask.npy", mode="w+", dtype=bool, shape=(N_kac, 61))
    mm_kh32[:] = 0; mm_kmask[:] = False

    tok = AutoTokenizer.from_pretrained(str(esm3b_dir), local_files_only=True)

    mod = EsmModel.from_pretrained(str(esm3b_dir), add_pooling_layer=False, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    assert len(mod.encoder.layer) == 36
    print(f"[CacheBioClean-3B] {prefix}: Pass 1 Window (N={N})...", flush=True)


    order = np.argsort(lens)
    bs = 32
    for st in range(0, N, bs):
        b_idx = order[st:st + bs]
        enc = tok([seqs[i] for i in b_idx], return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
        inp = enc["input_ids"].to(dev); am = enc["attention_mask"].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = mod(input_ids=inp, attention_mask=am, output_hidden_states=True, output_attentions=False)
        hs32 = out.hidden_states[32].detach().cpu().numpy().astype(np.float16)
        hs36 = out.last_hidden_state.detach().cpu().numpy().astype(np.float32)
        for bi, gi in enumerate(b_idx):
            L = int(lens[gi]); c = int(centers[gi])
            mm_h32[off_tok[gi]:off_tok[gi + 1]] = hs32[bi, :L + 2]
            r36 = hs36[bi, 1:L + 1]
            mm_fpool[gi] = _pool4_full(r36, c).astype(np.float16)
            if int(gi) in kac_pos_map:
                ki = kac_pos_map[int(gi)]
                w3, m61 = _slice_win61_from_full(hs32[bi, 1:L + 1], c)
                mm_kh32[ki] = w3; mm_kmask[ki] = m61
        del out, hs32, hs36
        if (st // bs) % 150 == 0:
            print(f"  [3B-Win {prefix}] {min(st + bs, N)}/{N} ({(time.time()-t0)/60:.1f}m)", flush=True)


    has_full = df["Has_Full_Seq"].to_numpy(int) if "Has_Full_Seq" in df.columns else np.zeros(N, dtype=int)
    accs = df["UniProt_Acc"].fillna("").astype(str).tolist() if "UniProt_Acc" in df.columns else [""] * N
    full_lens = df["Full_Prot_Len"].to_numpy(int) if "Full_Prot_Len" in df.columns else lens.copy()
    full_ctrs = df["Full_Center_Idx"].to_numpy(int) if "Full_Center_Idx" in df.columns else centers.copy()
    rel_pos = df["Rel_Pos"].to_numpy(float) if "Rel_Pos" in df.columns else np.full(N, -1.0)
    for i in range(N):
        mm_pos9[i] = _extract_pos9(seqs[i], int(centers[i]), int(full_lens[i]), int(full_ctrs[i]), float(rel_pos[i]), 0)


    crop_groups = {}
    for i in range(N):
        if has_full[i] == 1 and accs[i] in uniprot_seqs:
            fseq = uniprot_seqs[accs[i]]
            cs, ce, c_loc = _compute_crop(fseq, int(full_ctrs[i]), max_len=max_crop)
            crop_groups.setdefault((accs[i], cs, ce), []).append((i, c_loc))

    crop_keys = sorted(crop_groups.keys(), key=lambda k: k[2] - k[1])
    print(f"[CacheBioClean-3B] {prefix}: Pass 2 Full-Protein ({sum(len(v) for v in crop_groups.values())}/{N} rows -> {len(crop_keys)} unique crops)...", flush=True)
    st = 0
    while st < len(crop_keys):
        Lc_max = crop_keys[min(st + 3, len(crop_keys) - 1)][2] - crop_keys[min(st + 3, len(crop_keys) - 1)][1]
        bs_f = 4 if Lc_max <= 300 else 2
        b_keys = crop_keys[st:st + bs_f]
        b_seqs = [uniprot_seqs[k[0]][k[1]:k[2]] for k in b_keys]
        enc = tok(b_seqs, return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
        inp = enc["input_ids"].to(dev); am = enc["attention_mask"].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = mod(input_ids=inp, attention_mask=am, output_hidden_states=True, output_attentions=False)
        hs32 = out.hidden_states[32].detach().cpu().numpy().astype(np.float16)
        hs36 = out.last_hidden_state.detach().cpu().numpy().astype(np.float32)
        for bi, ck in enumerate(b_keys):
            cseq = b_seqs[bi]; Lc = len(cseq)
            r32 = hs32[bi, 1:Lc + 1]; r36 = hs36[bi, 1:Lc + 1]
            for gi, c_loc in crop_groups[ck]:
                mm_fpool[gi] = _pool4_full(r36, c_loc).astype(np.float16)
                mm_pos9[gi] = _extract_pos9(cseq, c_loc, int(full_lens[gi]), int(full_ctrs[gi]), float(rel_pos[gi]), 1)
                if int(gi) in kac_pos_map:
                    ki = kac_pos_map[int(gi)]
                    w3, m61 = _slice_win61_from_full(r32, c_loc)
                    mm_kh32[ki] = w3; mm_kmask[ki] = m61
        del out, hs32, hs36
        st += bs_f
        if st % 400 < bs_f:
            print(f"  [3B-Full {prefix}] {min(st, len(crop_keys))}/{len(crop_keys)} crops ({(time.time()-t0)/60:.1f}m)", flush=True)

    for mm in (mm_h32, mm_fpool, mm_pos9, mm_kh32, mm_kmask):
        mm.flush()
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()
    marker.write_text("ok", encoding="utf-8")
    print(f"[CacheBioClean-3B] {prefix} COMPLETE in {(time.time()-t0)/60:.1f} min", flush=True)


def load_bioclean_cache(cache_dir: Path, prefix: str):
    return dict(
        off_tok=np.load(cache_dir / f"{prefix}_off_tok.npy"),
        kac_rows=np.load(cache_dir / f"{prefix}_kac_rows.npy"),
        h32=np.load(cache_dir / f"{prefix}_h32.npy", mmap_mode="r"),
        fpool=np.load(cache_dir / f"{prefix}_fpool.npy", mmap_mode="r"),
        pos9=np.load(cache_dir / f"{prefix}_pos9.npy", mmap_mode="r"),
        kac_fh32=np.load(cache_dir / f"{prefix}_kac_fh32.npy", mmap_mode="r"),
        kac_fmask=np.load(cache_dir / f"{prefix}_kac_fmask.npy", mmap_mode="r"),
    )


class BioCSRE(nn.Module):

    def __init__(self, d: int = 256):
        super().__init__()
        self.register_buffer("phys_table", build_phys_table())
        self.log_sigmas = nn.Parameter(torch.log(torch.tensor([2.0, 5.0, 12.0], dtype=torch.float32)))
        self.phys_mlp = nn.Sequential(nn.Linear(10, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.scale_mix = nn.Linear(3 * d, d)
        self.aa_emb = nn.Embedding(22, d, padding_idx=0)
        self.rel_pos = nn.Parameter(torch.randn(61, d) * 0.02)
        self.norm = nn.LayerNorm(d)

    def forward(self, aa61, mask61):
        h = self.phys_mlp(self.phys_table[aa61])
        rel = torch.arange(61, device=aa61.device, dtype=torch.float32) - 30.0
        sigmas = self.log_sigmas.exp().clamp(0.5, 30.0)
        weights = torch.exp(-(rel[None, :] ** 2) / (2.0 * (sigmas[:, None] ** 2)))
        multi = torch.cat([h * weights[i][None, :, None] for i in range(3)], dim=-1)
        out = self.scale_mix(multi) + self.aa_emb(aa61) + self.rel_pos[None, :, :]
        return self.norm(out) * mask61.unsqueeze(-1).float()


class MotifGradientBlock(nn.Module):

    def __init__(self, d: int = 256, heads: int = 8, dropout: float = 0.20):
        super().__init__()
        self.d = d; self.heads = heads; self.dh = d // heads
        self.norm1 = nn.LayerNorm(d)
        self.convs = nn.ModuleList([nn.Conv1d(d, d // 4, k, padding=k // 2) for k in (3, 5, 7, 11)])
        self.conv_mix = nn.Linear(d, d)
        self.bigru = nn.GRU(d, d // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.gru_norm = nn.LayerNorm(d)

        self.norm2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d)
        self.w_dist = nn.Parameter(torch.full((heads,), 0.4))

        self.norm3 = nn.LayerNorm(d)
        self.ff_gate = nn.Linear(d, 2 * d)
        self.ff_val = nn.Linear(d, 2 * d)
        self.ff_out = nn.Linear(2 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask61):
        m = mask61.unsqueeze(-1).float()
        n1 = self.norm1(x) * m
        a = n1.transpose(1, 2)
        c_out = torch.cat([F.gelu(conv(a)) for conv in self.convs], dim=1).transpose(1, 2)
        g_out, _ = self.bigru(n1.float())
        x = (x + self.drop(self.conv_mix(c_out)) + self.drop(self.gru_norm(g_out.to(x.dtype)))) * m

        B, L, D = x.shape
        h_in = self.norm2(x)
        q, k, v = self.qkv(h_in).chunk(3, dim=-1)
        q = q.view(B, L, self.heads, self.dh).transpose(1, 2).float()
        k = k.view(B, L, self.heads, self.dh).transpose(1, 2).float()
        v = v.view(B, L, self.heads, self.dh).transpose(1, 2).float()
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        idx = torch.arange(L, device=x.device, dtype=torch.float32)
        rel_dist = (idx[:, None] - idx[None, :]).abs() / 30.0
        scores = (scores - F.softplus(self.w_dist)[None, :, None, None] * rel_dist[None, None, :, :])
        scores = scores.masked_fill(~mask61[:, None, None, :], -1e9)
        attn = self.drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D).to(x.dtype)
        x = (x + self.drop(self.o_proj(ctx))) * m

        f = self.norm3(x)
        ff = self.ff_out(self.drop(F.silu(self.ff_gate(f)) * self.ff_val(f)))
        return (x + self.drop(ff)) * m


class CenterAttentionTaskHead(nn.Module):

    def __init__(self, d: int = 256, extra_ctx_dim: int = 0, dropout: float = 0.28, n_msd: int = 5):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(0.15), nn.Linear(d // 2, d),
        )
        self.anchor = nn.Parameter(torch.randn(d) * 0.02)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.seq_scale = nn.Parameter(torch.tensor(-0.4))
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        self.extra_ctx_dim = extra_ctx_dim
        if extra_ctx_dim > 0:
            self.ctx_proj = nn.Sequential(nn.LayerNorm(extra_ctx_dim), nn.Dropout(0.25), nn.Linear(extra_ctx_dim, d), nn.GELU())
            in_head = 6 * d
        else:
            in_head = 5 * d
        self.pre_head = nn.Sequential(nn.LayerNorm(in_head), nn.Linear(in_head, d), nn.GELU())
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(n_msd)])
        self.fc = nn.Linear(d, 1)

    def forward(self, x, mask61, extra_ctx=None, return_attn: bool = False):
        m = mask61.unsqueeze(-1).float()
        x = (x + self.adapter(x)) * m
        q_vec = x[:, 30] + self.anchor[None, :]
        q = self.q_proj(q_vec)
        rel = (torch.arange(61, device=x.device, dtype=torch.float32) - 30.0).abs() / 30.0
        s = (self.k_proj(x) * q[:, None, :]).sum(-1).float() / math.sqrt(x.shape[-1]) - F.softplus(self.seq_scale) * rel[None, :]
        w = s.masked_fill(~mask61, -1e9).softmax(-1)
        ctx = (w.to(x.dtype).unsqueeze(-1) * self.v_proj(x)).sum(1)
        g = self.gate(torch.cat([q_vec, ctx], dim=-1))
        fused = g * q_vec + (1.0 - g) * ctx

        r_abs = (torch.arange(61, device=x.device) - 30).abs()[None, :]
        m3 = mask61 & (r_abs <= 3)
        m7 = mask61 & (r_abs <= 7)
        p3 = (x * m3.unsqueeze(-1).float()).sum(1) / m3.sum(1, keepdim=True).clamp_min(1)
        p7 = (x * m7.unsqueeze(-1).float()).sum(1) / m7.sum(1, keepdim=True).clamp_min(1)
        p_mean = x.sum(1) / mask61.sum(1, keepdim=True).clamp_min(1)
        p_max = x.masked_fill(~mask61.unsqueeze(-1), -1e4).max(1).values

        parts = [fused, p3, p7, p_mean, p_max]
        if self.extra_ctx_dim > 0 and extra_ctx is not None:
            parts.append(self.ctx_proj(extra_ctx.float()))
        feat = self.pre_head(torch.cat(parts, dim=-1))
        logit = torch.stack([self.fc(dp(feat)) for dp in self.dropouts], dim=0).mean(0)
        if return_attn:
            return logit, w
        return logit


class KATNetBioCleanV10(nn.Module):

    def __init__(self, esm3b_dir: str, head_ctx_dims: list, d: int = 256,
                 lora_rank: int = 16, already_win61: bool = False,
                 token_mask_p: float = 0.0, dropout: float = 0.20):
        super().__init__()
        self.already_win61 = already_win61
        self.token_mask_p = token_mask_p
        self.lora_backbone = DeepESMLoRA(
            esm3b_dir, total_layers=36, start_layer=32, rank=lora_rank, alpha=2.0 * lora_rank, freeze_fp16=True
        )
        self.proj_esm = nn.Sequential(nn.LayerNorm(2560), nn.Dropout(0.12), nn.Linear(2560, d), nn.GELU())
        self.csre = BioCSRE(d)
        self.fuse_gate = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.Sigmoid())
        self.fuse_proj = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        self.blocks = nn.ModuleList([
            MotifGradientBlock(d, heads=8, dropout=dropout),
            MotifGradientBlock(d, heads=8, dropout=dropout),
        ])
        self.heads = nn.ModuleList([
            CenterAttentionTaskHead(d, extra_ctx_dim=cd, dropout=0.30 if len(head_ctx_dims) == 1 else 0.26)
            for cd in head_ctx_dims
        ])

    def forward(self, h_in, tok_mask, center, seq_lens, aa61, mask61, extra_ctx=None, return_attn: bool = False):
        main_61 = self.lora_backbone(h_in, tok_mask, center, seq_lens, already_win61=self.already_win61)
        if self.training and self.token_mask_p > 0.0:
            drop_tok = (torch.rand(mask61.shape, device=mask61.device) < self.token_mask_p) & mask61
            drop_tok[:, 30] = False
            main_61 = main_61 * (~drop_tok).unsqueeze(-1).to(main_61.dtype)

        x_esm = self.proj_esm(main_61.float())
        x_bio = self.csre(aa61, mask61)
        cat = torch.cat([x_esm, x_bio], dim=-1)
        x = self.fuse_proj(cat * self.fuse_gate(cat)) * mask61.unsqueeze(-1).float()
        for blk in self.blocks:
            x = blk(x, mask61)

        if return_attn:
            lgs, attns = [], []
            for h in self.heads:
                lg, w = h(x, mask61, extra_ctx=extra_ctx, return_attn=True)
                lgs.append(lg); attns.append(w)
            return torch.cat(lgs, dim=-1), attns
        logits = [h(x, mask61, extra_ctx=extra_ctx) for h in self.heads]
        return torch.cat(logits, dim=-1)

    def param_groups(self, lr_lora=4.5e-5, lr_head=2.0e-4, wd=0.02):
        lora_p, head_p = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("lora_backbone."):
                lora_p.append(p)
            else:
                head_p.append(p)
        return [
            {"params": lora_p, "lr": lr_lora, "weight_decay": wd * 0.5},
            {"params": head_p, "lr": lr_head, "weight_decay": wd},
        ]


class BioCleanDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache: dict, indices: np.ndarray, mode: str,
                 pos9_scaler: StandardScaler, with_labels: bool = True):
        self.df = df; self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mode = mode
        self.p_mean = pos9_scaler.mean_.astype(np.float32)
        self.p_scale = np.where(pos9_scaler.scale_ > 1e-6, pos9_scaler.scale_, 1.0).astype(np.float32)
        self.with_labels = with_labels
        self.seqs = df["Dynamic_Sequence"].astype(str).tolist()
        self.centers = df["Center_K_Index"].to_numpy(int)
        self.g2k = np.full(len(df), -1, dtype=np.int64)
        self.g2k[cache["kac_rows"]] = np.arange(len(cache["kac_rows"]), dtype=np.int64)
        if with_labels:
            if mode == "ks_mtl":
                self.y = np.stack([df["Kcr_Label"].to_numpy(int), df["Ksucc_Label"].to_numpy(int)], axis=1)
            else:
                self.y = df["Kac_Label"].to_numpy(int)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        gi = int(self.indices[pos])
        seq = self.seqs[gi]; L = len(seq); c = int(self.centers[gi])
        aa61 = np.zeros(61, dtype=np.int64)
        mask61 = np.zeros(61, dtype=bool)
        for off in range(-30, 31):
            p = c + off
            if 0 <= p < L:
                aa61[off + 30] = AA_TO_ID.get(seq[p], 21)
                mask61[off + 30] = True

        if self.mode == "kac":
            ki = int(self.g2k[gi])
            h_in = np.asarray(self.cache["kac_fh32"][ki], dtype=np.float16)
            tok_mask = np.asarray(self.cache["kac_fmask"][ki], dtype=np.float32)
        else:
            t0, t1 = int(self.cache["off_tok"][gi]), int(self.cache["off_tok"][gi + 1])
            h_in = np.asarray(self.cache["h32"][t0:t1], dtype=np.float16)
            tok_mask = np.ones(h_in.shape[0], dtype=np.float32)

        fp = np.asarray(self.cache["fpool"][gi], dtype=np.float32)
        p9_raw = np.asarray(self.cache["pos9"][gi], dtype=np.float32)
        p9 = np.clip((p9_raw - self.p_mean) / self.p_scale, -8.0, 8.0)
        extra_ctx = np.concatenate([_unit_vec(fp[2]), _unit_vec(fp[3]), p9]).astype(np.float32)

        item = dict(h_in=h_in, tok_mask=tok_mask, center=c, seq_len=L, aa61=aa61, mask61=mask61, extra_ctx=extra_ctx)
        if self.with_labels:
            if self.mode == "ks_mtl":
                yv = self.y[gi]
                item["y"] = (yv == 1).astype(np.float32)
                item["ymask"] = (yv != -1).astype(np.float32)
            else:
                item["y"] = np.float32(self.y[gi] == 1)
        return item


def collate_bioclean(batch):
    B = len(batch)
    T = max(b["h_in"].shape[0] for b in batch)
    h_in = torch.zeros((B, T, 2560), dtype=torch.float16)
    tok_mask = torch.zeros((B, T), dtype=torch.float32)
    for i, b in enumerate(batch):
        t = b["h_in"].shape[0]
        h_in[i, :t] = torch.from_numpy(b["h_in"])
        tok_mask[i, :t] = torch.from_numpy(b["tok_mask"])
    out = dict(
        h_in=h_in, tok_mask=tok_mask,
        center=torch.tensor([b["center"] for b in batch], dtype=torch.long),
        seq_lens=torch.tensor([b["seq_len"] for b in batch], dtype=torch.long),
        aa61=torch.from_numpy(np.stack([b["aa61"] for b in batch])),
        mask61=torch.from_numpy(np.stack([b["mask61"] for b in batch])),
        extra_ctx=torch.from_numpy(np.stack([b["extra_ctx"] for b in batch])),
    )
    if "y" in batch[0]:
        if isinstance(batch[0]["y"], np.ndarray):
            out["y"] = torch.from_numpy(np.stack([b["y"] for b in batch]))
            out["ymask"] = torch.from_numpy(np.stack([b["ymask"] for b in batch]))
        else:
            out["y"] = torch.tensor([b["y"] for b in batch], dtype=torch.float32)
    return out


def _fwd(model, b, dev, return_attn=False):
    return model(
        b["h_in"].to(dev, non_blocking=True),
        b["tok_mask"].to(dev, non_blocking=True),
        b["center"].to(dev, non_blocking=True),
        b["seq_lens"].to(dev, non_blocking=True),
        b["aa61"].to(dev, non_blocking=True),
        b["mask61"].to(dev, non_blocking=True),
        extra_ctx=b["extra_ctx"].to(dev, non_blocking=True),
        return_attn=return_attn,
    )


@torch.no_grad()
def predict_bioclean(model, loader, dev, task_head_idx=0, collect_attn=False):
    model.eval()
    preds, attns = [], []
    for b in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if collect_attn:
                lg, w_list = _fwd(model, b, dev, return_attn=True)
                attns.append(w_list[task_head_idx].float().cpu().numpy())
            else:
                lg = _fwd(model, b, dev, return_attn=False)
        preds.append(torch.sigmoid(lg.float()).cpu().numpy())
    p = np.concatenate(preds, axis=0)
    if collect_attn:
        return p, np.concatenate(attns, axis=0)
    return p


def _blend(st3, st4, w3, w4):
    return {k: (w3 * st3[k].float() + w4 * st4[k].float()).half() for k in st4}


def _load_st(model, st):
    for n, p in model.named_parameters():
        if n in st:
            p.data.copy_(st[n].to(p.device, dtype=p.dtype))


def train_fold_bioclean(fold: int, args):
    t0 = time.time()
    fdir = args.work / f"fold_{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "test_probs.npz").is_file() and (fdir / "oof_probs.npz").is_file():
        print(f"[V10 BioClean | Fold {fold}] Already done, skipping.", flush=True)
        return

    dev_df = pd.read_csv(args.data / "development_main.csv")
    te_df = pd.read_csv(args.data / "test_inputs.csv")
    d_cache = load_bioclean_cache(args.cache, "dev")
    t_cache = load_bioclean_cache(args.cache, "test")

    folds = dev_df["Fold"].to_numpy(int)
    m_kcr_d = (dev_df["Kcr_Label"].to_numpy(int) != -1)
    m_ksucc_d = (dev_df["Ksucc_Label"].to_numpy(int) != -1)
    m_ks_d = m_kcr_d | m_ksucc_d
    m_kac_d = (dev_df["Kac_Label"].to_numpy(int) != -1)

    m_kcr_t = np.nonzero(te_df["Task"].to_numpy() == "Kcr")[0]
    m_ksucc_t = np.nonzero(te_df["Task"].to_numpy() == "Ksucc")[0]
    m_kac_t = np.nonzero(te_df["Task"].to_numpy() == "Kac")[0]

    pos9_sc = StandardScaler().fit(np.asarray(d_cache["pos9"][folds != fold], dtype=np.float32))
    dev_gpu = torch.device("cuda")

    oof_out = {}
    te_out = {}
    attn_out = {}


    seed_all(42 + 10 * fold)
    tr_ks = np.nonzero(m_ks_d & (folds != fold))[0]
    va_kcr = np.nonzero(m_kcr_d & (folds == fold))[0]
    va_ksucc = np.nonzero(m_ksucc_d & (folds == fold))[0]

    tr_ld = DataLoader(BioCleanDataset(dev_df, d_cache, tr_ks, "ks_mtl", pos9_sc, True),
                       batch_size=48, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_bioclean, drop_last=True)
    model = KATNetBioCleanV10(str(args.esm3b), head_ctx_dims=[0, EXTRA_CTX_DIM], d=256, lora_rank=16,
                              already_win61=False, token_mask_p=0.0, dropout=0.18).to(dev_gpu)
    ema = ModelEMA(model, decay=0.990)
    lr_lora, lr_head = 4.5e-5, 2.0e-4
    opt = torch.optim.AdamW(model.param_groups(lr_lora=lr_lora, lr_head=lr_head, wd=0.02))
    scaler = torch.amp.GradScaler("cuda")
    epochs = 4
    st3, st4 = None, None
    for ep in range(1, epochs + 1):
        model.train()
        tot_l, ns = 0.0, 0
        for step, b in enumerate(tr_ld):
            prog = ((ep - 1) + (step + 1) / max(len(tr_ld), 1)) / epochs
            warm = min(1.0, ((ep - 1) * len(tr_ld) + step + 1) / max(len(tr_ld) * 0.5, 1.0))
            cos = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = lr_lora * warm * cos
            opt.param_groups[1]["lr"] = lr_head * warm * cos
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = _fwd(model, b, dev_gpu)
                loss = v9_multitask_loss(lg, b["y"].to(dev_gpu), b["ymask"].to(dev_gpu), [1.0, 1.0], [1.15, 1.0], smooth=0.02, rank_w=0.12)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update()
            ema.update(model)
            tot_l += float(loss.item()); ns += 1
        print(f"  [F{fold} KS-MTL] ep={ep} loss={tot_l/max(ns,1):.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)
        if ep == epochs - 1:
            st3 = ema.state_dict_cpu()
        elif ep == epochs:
            st4 = ema.state_dict_cpu()

    st_kcr = _blend(st3, st4, 0.35, 0.65)
    st_ksucc = _blend(st3, st4, 0.65, 0.35)
    for ti, tname, va_i, te_i, st in [(0, "Kcr", va_kcr, m_kcr_t, st_kcr), (1, "Ksucc", va_ksucc, m_ksucc_t, st_ksucc)]:
        _load_st(model, st)
        va_ld = DataLoader(BioCleanDataset(dev_df, d_cache, va_i, "ks_mtl", pos9_sc, False),
                           batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_bioclean)
        te_ld = DataLoader(BioCleanDataset(te_df, t_cache, te_i, "ks_mtl", pos9_sc, False),
                           batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_bioclean)
        oof_out[f"{tname}_idx"] = va_i
        oof_out[f"{tname}_p"] = predict_bioclean(model, va_ld, dev_gpu)[:, ti].astype(np.float32)
        p_t, a_t = predict_bioclean(model, te_ld, dev_gpu, task_head_idx=ti, collect_attn=True)
        te_out[tname] = p_t[:, ti].astype(np.float32)
        attn_out[tname] = a_t.astype(np.float16)
    del model, opt, scaler, ema, st3, st4, st_kcr, st_ksucc
    gc.collect(); torch.cuda.empty_cache()


    seed_all(242 + 10 * fold)
    tr_kac = np.nonzero(m_kac_d & (folds != fold))[0]
    va_kac = np.nonzero(m_kac_d & (folds == fold))[0]
    y_tr_k = dev_df.iloc[tr_kac]["Kac_Label"].to_numpy(int)
    pos_w_k = math.sqrt(max(1.0, float((y_tr_k == 0).sum()) / max(1.0, float((y_tr_k == 1).sum()))))

    tr_ld = DataLoader(BioCleanDataset(dev_df, d_cache, tr_kac, "kac", pos9_sc, True),
                       batch_size=40, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_bioclean, drop_last=True)
    model = KATNetBioCleanV10(str(args.esm3b), head_ctx_dims=[EXTRA_CTX_DIM], d=256, lora_rank=16,
                              already_win61=True, token_mask_p=0.08, dropout=0.25).to(dev_gpu)
    ema = ModelEMA(model, decay=0.985)
    lr_lora, lr_head = 2.8e-5, 1.4e-4
    opt = torch.optim.AdamW(model.param_groups(lr_lora=lr_lora, lr_head=lr_head, wd=0.03))
    scaler = torch.amp.GradScaler("cuda")
    epochs = 4
    st3, st4 = None, None
    for ep in range(1, epochs + 1):
        model.train()
        tot_l, ns = 0.0, 0
        for step, b in enumerate(tr_ld):
            prog = ((ep - 1) + (step + 1) / max(len(tr_ld), 1)) / epochs
            warm = min(1.0, ((ep - 1) * len(tr_ld) + step + 1) / max(len(tr_ld) * 0.8, 1.0))
            cos = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = lr_lora * warm * cos
            opt.param_groups[1]["lr"] = lr_head * warm * cos
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = _fwd(model, b, dev_gpu)
                loss = v9_kac_loss(lg, b["y"].to(dev_gpu), pos_weight=pos_w_k, smooth=0.02, rank_w=0.20)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update()
            ema.update(model)
            tot_l += float(loss.item()); ns += 1
        print(f"  [F{fold} Kac-FullCtx] ep={ep} loss={tot_l/max(ns,1):.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)
        if ep == epochs - 1:
            st3 = ema.state_dict_cpu()
        elif ep == epochs:
            st4 = ema.state_dict_cpu()

    st_kac = _blend(st3, st4, 0.45, 0.55)
    _load_st(model, st_kac)
    va_ld = DataLoader(BioCleanDataset(dev_df, d_cache, va_kac, "kac", pos9_sc, False),
                       batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_bioclean)
    te_ld = DataLoader(BioCleanDataset(te_df, t_cache, m_kac_t, "kac", pos9_sc, False),
                       batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_bioclean)
    oof_out["Kac_idx"] = va_kac
    oof_out["Kac_p"] = predict_bioclean(model, va_ld, dev_gpu).ravel().astype(np.float32)
    p_t, a_t = predict_bioclean(model, te_ld, dev_gpu, task_head_idx=0, collect_attn=True)
    te_out["Kac"] = p_t.ravel().astype(np.float32)
    attn_out["Kac"] = a_t.astype(np.float16)
    del model, opt, scaler, ema, st3, st4, st_kac
    gc.collect(); torch.cuda.empty_cache()

    np.savez_compressed(fdir / "oof_probs.npz", **oof_out)
    np.savez_compressed(fdir / "test_probs.npz", **te_out)
    np.savez_compressed(fdir / "test_attns.npz", **attn_out)
    print(f"[V10 BioClean | Fold {fold}] COMPLETE in {(time.time()-t0)/60:.1f} min", flush=True)


def run_preflight(args):
    print("=== V10 BIOCLEAN PREFLIGHT (Single ESM-2 3B + 4 Modules) ===", flush=True)
    dev = torch.device("cuda")
    B, T = 4, 35
    m = KATNetBioCleanV10(str(args.esm3b), head_ctx_dims=[0, EXTRA_CTX_DIM], d=256, lora_rank=16).to(dev)
    h = torch.randn((B, T, 2560), dtype=torch.float16, device=dev)
    tm = torch.ones((B, T), dtype=torch.float32, device=dev)
    ctr = torch.full((B,), 15, dtype=torch.long, device=dev)
    ln = torch.full((B,), 31, dtype=torch.long, device=dev)
    aa = torch.randint(1, 21, (B, 61), device=dev)
    mk = torch.ones((B, 61), dtype=torch.bool, device=dev)
    ex = torch.randn((B, EXTRA_CTX_DIM), dtype=torch.float32, device=dev)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg, attns = m(h, tm, ctr, ln, aa, mk, extra_ctx=ex, return_attn=True)
        lg.pow(2).mean().backward()
    assert torch.isfinite(lg).all() and len(attns) == 2 and attns[0].shape == (B, 61)
    print(f"  [OK] BioCleanV10 KS-MTL: logits={tuple(lg.shape)}, attn={tuple(attns[0].shape)}, max_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    del m, h, tm, ctr, ln, aa, mk, ex, lg, attns
    gc.collect(); torch.cuda.empty_cache()
    print("=== PREFLIGHT PASSED 100% ===", flush=True)


def aggregate_and_report(args, t0):
    dev_df = pd.read_csv(args.data / "development_main.csv")
    te_in = pd.read_csv(args.data / "test_inputs.csv")
    te_lb = pd.read_csv(args.data / "test_labels.csv")
    assert (te_in["Core_Key"].values == te_lb["Core_Key"].values).all()

    oof_p = {t: np.zeros(len(dev_df), dtype=np.float64) for t in TASKS}
    te_p = {}
    attn_acc = {}
    for fold in range(1, 6):
        zo = np.load(args.work / f"fold_{fold}" / "oof_probs.npz")
        zt = np.load(args.work / f"fold_{fold}" / "test_probs.npz")
        za = np.load(args.work / f"fold_{fold}" / "test_attns.npz")
        for t in TASKS:
            oof_p[t][zo[f"{t}_idx"]] = zo[f"{t}_p"]
            if t not in te_p:
                te_p[t] = np.zeros_like(zt[t], dtype=np.float64)
                attn_acc[t] = np.zeros_like(za[t], dtype=np.float64)
            te_p[t] += zt[t] / 5.0
            attn_acc[t] += za[t].astype(np.float64) / 5.0

    rows = []
    attn_profiles = {}
    t3_summary = None
    for t in TASKS:
        m_d = (dev_df[f"{t}_Label"].to_numpy(int) != -1)
        y_d = dev_df.loc[m_d, f"{t}_Label"].to_numpy(int)
        p_d = oof_p[t][m_d]
        pol = select_task_threshold(y_d, p_d, task_name=t)
        thr = float(pol["threshold"])

        m_t = (te_in["Task"] == t).to_numpy()
        y_t = te_lb.loc[m_t, f"{t}_Label"].to_numpy(int)
        p_t = te_p[t]

        om = eval_binary(y_d, p_d, thr)
        tm = eval_binary(y_t, p_t, thr)
        rows.append({
            "Model": "KAT-Net++ BioClean (V10)", "Task": t, "Threshold": round(thr, 4),
            "ACC": tm["ACC"], "MCC": tm["MCC"], "AUROC": tm["AUROC"], "AUPRC": tm["AUPRC"],
            "F1": tm["F1"], "Precision": tm["Precision"], "Recall": tm["Recall"], "Specificity": tm["Specificity"],
            "TP": tm["TP"], "FP": tm["FP"], "TN": tm["TN"], "FN": tm["FN"],
            "OOF_MCC": om["MCC"], "OOF_AUROC": om["AUROC"], "OOF_AUPRC": om["AUPRC"],
        })
        print(f"  [V10 BioClean | {t}] TEST ACC={tm['ACC']:.4f} MCC={tm['MCC']:.4f} AUROC={tm['AUROC']:.4f} AUPRC={tm['AUPRC']:.4f} (OOF AUROC={om['AUROC']:.4f})", flush=True)

        attn_profiles[t] = {
            "pos_mean_61": [round(float(x), 6) for x in attn_acc[t][y_t == 1].mean(axis=0)],
            "neg_mean_61": [round(float(x), 6) for x in attn_acc[t][y_t == 0].mean(axis=0)],
        }

        if t == "Ksucc":
            _, t3 = run_table3_ksucc_repeats(y_t, p_t, thr, n_repeats=100, seed=42)
            t3_summary = {
                "Model": "KAT-Net++ BioClean (V10)", "Threshold": round(thr, 4),
                "ACC_mean": t3["ACC_mean"], "ACC_sd": t3["ACC_sd"],
                "MCC_mean": t3["MCC_mean"], "MCC_sd": t3["MCC_sd"],
                "AUROC_mean": t3["AUROC_mean"], "AUROC_sd": t3["AUROC_sd"],
                "AUPRC_mean": t3["AUPRC_mean"], "AUPRC_sd": t3["AUPRC_sd"],
            }
            print(f"  [V10 BioClean | Table3] ACC={t3['ACC_mean']:.4f}+/-{t3['ACC_sd']:.4f} MCC={t3['MCC_mean']:.4f}+/-{t3['MCC_sd']:.4f} AUROC={t3['AUROC_mean']:.4f}+/-{t3['AUROC_sd']:.4f} AUPRC={t3['AUPRC_mean']:.4f}+/-{t3['AUPRC_sd']:.4f}", flush=True)

    df_t2 = pd.DataFrame(rows)
    df_t3 = pd.DataFrame([t3_summary])
    macro = {
        "Model": "KAT-Net++ BioClean (V10)",
        "Macro_ACC": float(df_t2["ACC"].mean()),
        "Macro_MCC": float(df_t2["MCC"].mean()),
        "Macro_AUROC": float(df_t2["AUROC"].mean()),
        "Macro_AUPRC": float(df_t2["AUPRC"].mean()),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }

    for base in (args.work, args.work.parent):
        df_t2.to_csv(base / "v10_table2_test_metrics.csv", index=False)
        df_t3.to_csv(base / "v10_table3_ksucc_balanced.csv", index=False)
        (base / "v10_report.json").write_text(json.dumps({"macro": macro, "table2": rows, "table3": t3_summary}, indent=2), encoding="utf-8")
        (base / "v10_attention_profiles.json").write_text(json.dumps(attn_profiles, indent=2), encoding="utf-8")
        np.savez_compressed(base / "v10_test_probs.npz", **te_p)

    print(f"\n=== KAT-Net++ BioClean (V10) COMPLETE in {macro['elapsed_min']} min ===", flush=True)
    print(f"Macro-Average: ACC={macro['Macro_ACC']:.4f} MCC={macro['Macro_MCC']:.4f} AUROC={macro['Macro_AUROC']:.4f} AUPRC={macro['Macro_AUPRC']:.4f}", flush=True)


def run_all(args):
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    script_path = str(Path(__file__).resolve())
    base_cmd = [
        sys.executable, script_path,
        "--work", str(args.work), "--data", str(args.data),
        "--cache", str(args.cache), "--esm3b", str(args.esm3b),
    ]

    def run_pair(cmd0, cmd1):
        if n_gpus >= 2:
            e0 = os.environ.copy(); e0["CUDA_VISIBLE_DEVICES"] = "0"; e0["PYTHONUNBUFFERED"] = "1"
            e1 = os.environ.copy(); e1["CUDA_VISIBLE_DEVICES"] = "1"; e1["PYTHONUNBUFFERED"] = "1"
            p0 = subprocess.Popen(cmd0, env=e0, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            p1 = subprocess.Popen(cmd1, env=e1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            def pump(proc):
                for line in proc.stdout:
                    print(line, end="", flush=True)
            ta = threading.Thread(target=pump, args=(p0,), daemon=True)
            tb = threading.Thread(target=pump, args=(p1,), daemon=True)
            ta.start(); tb.start()
            rc0 = p0.wait(); rc1 = p1.wait()
            ta.join(); tb.join()
            if rc0 != 0 or rc1 != 0:
                raise RuntimeError(f"Dual-GPU failure: gpu0={rc0}, gpu1={rc1}")
        else:
            subprocess.run(cmd0, check=True)
            subprocess.run(cmd1, check=True)

    run_preflight(args)
    print("\n=== PHASE 1: Dual-GPU ESM-2 3B Dual-Scale Caching (NO contact_head, NO 650M, NO ProtT5!) ===", flush=True)
    run_pair(base_cmd + ["--stage", "cache", "--split", "dev"],
             base_cmd + ["--stage", "cache", "--split", "test"])

    print("\n=== PHASE 2: Dual-GPU 5-Fold BioClean V10 Training (GPU0: F1,F3,F5 ; GPU1: F2,F4) ===", flush=True)
    run_pair(base_cmd + ["--stage", "folds", "--fold-list", "1,3,5"],
             base_cmd + ["--stage", "folds", "--fold-list", "2,4"])

    aggregate_and_report(args, t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "cache", "folds"), default="all")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--fold-list", type=str, default="")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--esm3b", type=Path, required=True)
    args = ap.parse_args()

    if args.stage == "cache":
        is_test = (args.split == "test")
        df = pd.read_csv(args.data / ("test_inputs.csv" if is_test else "development_main.csv"))
        uni = json.loads((args.data / "uniprot_full_seqs.json").read_text(encoding="utf-8"))
        kac_m = (df["Task"] == "Kac").to_numpy() if is_test else (df["Kac_Label"] != -1).to_numpy()
        build_esm3b_bioclean_cache(df, uni, str(args.esm3b), args.cache, args.split, kac_m)
    elif args.stage == "folds":
        for fk in [int(x.strip()) for x in args.fold_list.split(",") if x.strip()]:
            train_fold_bioclean(fk, args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
