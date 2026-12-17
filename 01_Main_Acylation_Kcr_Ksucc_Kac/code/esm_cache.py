import argparse
import gc
import json
import math
import os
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
    DeepESMLoRA, ModelEMA, v9_multitask_loss, symmetric_kl_loss,
)
from protein_context import _compute_crop, _pool4_full, _slice_win61_from_full
from metrics import eval_binary
from balanced_eval import run_table3_ksucc_repeats
from becanet_modules import (
    AA_TO_ID, seed_all, _unit_vec, _extract_pos9,
    BioCSRE, CenterAttentionTaskHead,
)

TASKS = ["Kcr", "Ksucc", "Kac"]

EXTRA_CTX_DIM = 4 * 2560 + 9
FIXED_THRESHOLD = 0.50


@torch.no_grad()
def build_all3_3b_cache(df: pd.DataFrame, uniprot_seqs: dict, esm3b_dir: str,
                        cache_dir: Path, prefix: str, max_crop: int = 510):
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / f"{prefix}_v11_all3_3b.done"
    if marker.is_file():
        print(f"[CacheV11-3B] Reusing {prefix} cache", flush=True)
        return

    t0 = time.time()
    dev = torch.device("cuda")
    N = len(df)
    seqs = df["Dynamic_Sequence"].astype(str).tolist()
    centers = df["Center_K_Index"].to_numpy(int)
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    has_full = df["Has_Full_Seq"].to_numpy(int) if "Has_Full_Seq" in df.columns else np.zeros(N, dtype=int)
    accs = df["UniProt_Acc"].fillna("").astype(str).tolist() if "UniProt_Acc" in df.columns else [""] * N
    full_lens = df["Full_Prot_Len"].to_numpy(int) if "Full_Prot_Len" in df.columns else lens.copy()
    full_ctrs = df["Full_Center_Idx"].to_numpy(int) if "Full_Center_Idx" in df.columns else centers.copy()
    rel_pos = df["Rel_Pos"].to_numpy(float) if "Rel_Pos" in df.columns else np.full(N, -1.0)

    mm_h32 = np.lib.format.open_memmap(cache_dir / f"{prefix}_h32_61.npy", mode="w+", dtype=np.float16, shape=(N, 61, 2560))
    mm_mask = np.lib.format.open_memmap(cache_dir / f"{prefix}_mask_61.npy", mode="w+", dtype=bool, shape=(N, 61))
    mm_fpool = np.lib.format.open_memmap(cache_dir / f"{prefix}_fpool.npy", mode="w+", dtype=np.float16, shape=(N, 4, 2560))
    mm_pos9 = np.lib.format.open_memmap(cache_dir / f"{prefix}_pos9.npy", mode="w+", dtype=np.float32, shape=(N, 9))
    mm_h32[:] = 0; mm_mask[:] = False

    tok = AutoTokenizer.from_pretrained(str(esm3b_dir), local_files_only=True)
    mod = EsmModel.from_pretrained(str(esm3b_dir), add_pooling_layer=False, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    assert len(mod.encoder.layer) == 36

    crop_groups = {}
    unmatched = []
    for i in range(N):
        if has_full[i] == 1 and accs[i] in uniprot_seqs:
            fseq = uniprot_seqs[accs[i]]
            cs, ce, c_loc = _compute_crop(fseq, int(full_ctrs[i]), max_len=max_crop)
            crop_groups.setdefault((accs[i], cs, ce), []).append((i, c_loc))
        else:
            unmatched.append(i)

    print(f"[CacheV11-3B] {prefix}: N={N} -> {N-len(unmatched)} full-protein matched ({len(crop_groups)} unique crops), {len(unmatched)} window-only", flush=True)


    if unmatched:
        un_arr = np.array(unmatched, dtype=np.int64)
        un_order = un_arr[np.argsort(lens[un_arr])]
        bs = 32
        for st in range(0, len(un_order), bs):
            b_idx = un_order[st:st + bs]
            enc = tok([seqs[i] for i in b_idx], return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
            inp = enc["input_ids"].to(dev); am = enc["attention_mask"].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = mod(input_ids=inp, attention_mask=am, output_hidden_states=True, output_attentions=False)
            hs32 = out.hidden_states[32].detach().cpu().numpy().astype(np.float16)
            hs36 = out.last_hidden_state.detach().cpu().numpy().astype(np.float32)
            for bi, gi in enumerate(b_idx):
                L = int(lens[gi]); c = int(centers[gi])
                w3, m61 = _slice_win61_from_full(hs32[bi, 1:L + 1], c)
                mm_h32[gi] = w3; mm_mask[gi] = m61
                mm_fpool[gi] = _pool4_full(hs36[bi, 1:L + 1], c).astype(np.float16)
                mm_pos9[gi] = _extract_pos9(seqs[gi], c, int(full_lens[gi]), int(full_ctrs[gi]), float(rel_pos[gi]), 0)
            del out, hs32, hs36
            if st % 6400 == 0 and st > 0:
                print(f"  [3B-Win {prefix}] {st}/{len(un_order)} ({(time.time()-t0)/60:.1f}m)", flush=True)


    crop_keys = sorted(crop_groups.keys(), key=lambda k: k[2] - k[1])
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
                w3, m61 = _slice_win61_from_full(r32, c_loc)
                mm_h32[gi] = w3; mm_mask[gi] = m61
                mm_fpool[gi] = _pool4_full(r36, c_loc).astype(np.float16)
                mm_pos9[gi] = _extract_pos9(cseq, c_loc, int(full_lens[gi]), int(full_ctrs[gi]), float(rel_pos[gi]), 1)
        del out, hs32, hs36
        st += bs_f
        if st % 500 < bs_f:
            print(f"  [3B-Full {prefix}] {min(st, len(crop_keys))}/{len(crop_keys)} crops ({(time.time()-t0)/60:.1f}m)", flush=True)

    for mm in (mm_h32, mm_mask, mm_fpool, mm_pos9):
        mm.flush()
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()
    marker.write_text("ok", encoding="utf-8")
    print(f"[CacheV11-3B] {prefix} COMPLETE in {(time.time()-t0)/60:.1f} min", flush=True)


def load_all3_cache(cache_dir: Path, prefix: str):
    return dict(
        h32_61=np.load(cache_dir / f"{prefix}_h32_61.npy", mmap_mode="r"),
        mask_61=np.load(cache_dir / f"{prefix}_mask_61.npy", mmap_mode="r"),
        fpool=np.load(cache_dir / f"{prefix}_fpool.npy", mmap_mode="r"),
        pos9=np.load(cache_dir / f"{prefix}_pos9.npy", mmap_mode="r"),
    )


class PureMultiScaleCNNBlock(nn.Module):

    def __init__(self, d: int = 256, dropout: float = 0.20):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.convs = nn.ModuleList([nn.Conv1d(d, d // 4, k, padding=k // 2) for k in (3, 5, 7, 11)])
        self.mix = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x, mask61):
        m = mask61.unsqueeze(-1).float()
        a = (self.norm(x) * m).transpose(1, 2)
        c_out = torch.cat([F.gelu(conv(a)) for conv in self.convs], dim=1).transpose(1, 2)
        return (x + self.mix(c_out)) * m


class KATNetBioCleanV11Lean(nn.Module):

    def __init__(self, esm3b_dir: str, d: int = 256, lora_rank: int = 16,
                 token_mask_p: float = 0.05, dropout: float = 0.20):
        super().__init__()
        self.token_mask_p = token_mask_p

        self.lora_backbone = DeepESMLoRA(
            esm3b_dir, total_layers=36, start_layer=32, rank=lora_rank, alpha=2.0 * lora_rank, freeze_fp16=True
        )
        self.proj_esm = nn.Sequential(nn.LayerNorm(2560), nn.Dropout(0.15), nn.Linear(2560, d), nn.GELU())
        self.csre = BioCSRE(d)

        self.fuse_gate = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.Sigmoid())
        self.fuse_proj = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())

        self.cnn_blocks = nn.ModuleList([
            PureMultiScaleCNNBlock(d, dropout=dropout),
            PureMultiScaleCNNBlock(d, dropout=dropout),
        ])

        self.heads = nn.ModuleList([
            CenterAttentionTaskHead(d, extra_ctx_dim=EXTRA_CTX_DIM, dropout=0.25),
            CenterAttentionTaskHead(d, extra_ctx_dim=EXTRA_CTX_DIM, dropout=0.28),
            CenterAttentionTaskHead(d, extra_ctx_dim=EXTRA_CTX_DIM, dropout=0.30),
        ])

    def forward(self, h_in, tok_mask, aa61, mask61, extra_ctx, return_attn: bool = False):
        main_61 = self.lora_backbone(h_in, tok_mask, None, None, already_win61=True)
        if self.training and self.token_mask_p > 0.0:
            drop_tok = (torch.rand(mask61.shape, device=mask61.device) < self.token_mask_p) & mask61
            drop_tok[:, 30] = False
            main_61 = main_61 * (~drop_tok).unsqueeze(-1).to(main_61.dtype)

        x_esm = self.proj_esm(main_61.float())
        x_bio = self.csre(aa61, mask61)
        cat = torch.cat([x_esm, x_bio], dim=-1)
        x = self.fuse_proj(cat * self.fuse_gate(cat)) * mask61.unsqueeze(-1).float()
        for blk in self.cnn_blocks:
            x = blk(x, mask61)

        if return_attn:
            lgs, attns = [], []
            for h in self.heads:
                lg, w = h(x, mask61, extra_ctx=extra_ctx, return_attn=True)
                lgs.append(lg); attns.append(w)
            return torch.cat(lgs, dim=-1), attns
        logits = [h(x, mask61, extra_ctx=extra_ctx) for h in self.heads]
        return torch.cat(logits, dim=-1)

    def param_groups(self, lr_lora=4.0e-5, lr_head=1.8e-4, wd=0.025):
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


class TriAcylDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache: dict, indices: np.ndarray,
                 pos9_scaler: StandardScaler, with_labels: bool = True):
        self.df = df; self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)
        self.p_mean = pos9_scaler.mean_.astype(np.float32)
        self.p_scale = np.where(pos9_scaler.scale_ > 1e-6, pos9_scaler.scale_, 1.0).astype(np.float32)
        self.with_labels = with_labels
        self.seqs = df["Dynamic_Sequence"].astype(str).tolist()
        self.centers = df["Center_K_Index"].to_numpy(int)
        if with_labels:
            self.y_kcr = df["Kcr_Label"].to_numpy(int)
            self.y_ks = df["Ksucc_Label"].to_numpy(int)
            self.y_ka = df["Kac_Label"].to_numpy(int)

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

        h_in = np.asarray(self.cache["h32_61"][gi], dtype=np.float16)
        tok_mask = np.asarray(self.cache["mask_61"][gi], dtype=np.float32)
        fp = np.asarray(self.cache["fpool"][gi], dtype=np.float32)
        p9 = np.clip((np.asarray(self.cache["pos9"][gi], dtype=np.float32) - self.p_mean) / self.p_scale, -8.0, 8.0)


        extra_ctx = np.concatenate([
            _unit_vec(fp[0]), _unit_vec(fp[0] - fp[3]), _unit_vec(fp[2]), _unit_vec(fp[3]), p9
        ]).astype(np.float32)

        item = dict(h_in=h_in, tok_mask=tok_mask, aa61=aa61, mask61=mask61, extra_ctx=extra_ctx)
        if self.with_labels:
            yv = np.array([self.y_kcr[gi], self.y_ks[gi], self.y_ka[gi]], dtype=np.int64)
            item["y"] = (yv == 1).astype(np.float32)
            item["ymask"] = (yv != -1).astype(np.float32)
        return item


def collate_tri(batch):
    out = dict(
        h_in=torch.from_numpy(np.stack([b["h_in"] for b in batch])),
        tok_mask=torch.from_numpy(np.stack([b["tok_mask"] for b in batch])),
        aa61=torch.from_numpy(np.stack([b["aa61"] for b in batch])),
        mask61=torch.from_numpy(np.stack([b["mask61"] for b in batch])),
        extra_ctx=torch.from_numpy(np.stack([b["extra_ctx"] for b in batch])),
    )
    if "y" in batch[0]:
        out["y"] = torch.from_numpy(np.stack([b["y"] for b in batch]))
        out["ymask"] = torch.from_numpy(np.stack([b["ymask"] for b in batch]))
    return out


def _fwd(model, b, dev, return_attn=False):
    return model(
        b["h_in"].to(dev, non_blocking=True),
        b["tok_mask"].to(dev, non_blocking=True),
        b["aa61"].to(dev, non_blocking=True),
        b["mask61"].to(dev, non_blocking=True),
        b["extra_ctx"].to(dev, non_blocking=True),
        return_attn=return_attn,
    )


@torch.no_grad()
def predict_tri(model, loader, dev, head_idx=0, collect_attn=False):
    model.eval()
    preds, attns = [], []
    for b in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if collect_attn:
                lg, w_list = _fwd(model, b, dev, return_attn=True)
                attns.append(w_list[head_idx].float().cpu().numpy())
            else:
                lg = _fwd(model, b, dev, return_attn=False)
        preds.append(torch.sigmoid(lg.float()).cpu().numpy())
    p = np.concatenate(preds, axis=0)
    if collect_attn:
        return p, np.concatenate(attns, axis=0)
    return p


def _blend(st_a, st_b, wa, wb):
    return {k: (wa * st_a[k].float() + wb * st_b[k].float()).half() for k in st_b}


def _load_st(model, st):
    for n, p in model.named_parameters():
        if n in st:
            p.data.copy_(st[n].to(p.device, dtype=p.dtype))


def _load_all3_dfs(data_dir: Path):
    dev_df = pd.read_csv(data_dir / "development_main.csv")
    te_in = pd.read_csv(data_dir / "test_inputs.csv")
    te_lb = pd.read_csv(data_dir / "test_labels.csv")
    te_df = te_in.merge(te_lb, on="Core_Key", how="inner")
    return dev_df, te_df


def train_fold_v11(fold: int, args):
    t0 = time.time()
    fdir = args.work / f"fold_{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "test_probs.npz").is_file():
        print(f"[V11-Lean | Fold {fold}] Already done, skipping.", flush=True)
        return

    dev_df, te_df = _load_all3_dfs(args.data)
    d_cache = load_all3_cache(args.cache, "dev")
    t_cache = load_all3_cache(args.cache, "test")

    folds = dev_df["Fold"].to_numpy(int)
    tr_all = np.nonzero(folds != fold)[0]
    pos9_sc = StandardScaler().fit(np.asarray(d_cache["pos9"][tr_all], dtype=np.float32))
    dev_gpu = torch.device("cuda")

    seed_all(42 + 10 * fold)
    tr_ld = DataLoader(TriAcylDataset(dev_df, d_cache, tr_all, pos9_sc, with_labels=True),
                       batch_size=48, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_tri, drop_last=True)
    model = KATNetBioCleanV11Lean(str(args.esm3b), d=256, lora_rank=16, token_mask_p=0.05, dropout=0.20).to(dev_gpu)
    ema = ModelEMA(model, decay=0.990)
    lr_lora, lr_head = 4.0e-5, 1.8e-4
    opt = torch.optim.AdamW(model.param_groups(lr_lora=lr_lora, lr_head=lr_head, wd=0.025))
    scaler = torch.amp.GradScaler("cuda")
    epochs = 4
    st3, st4 = None, None


    pos_weights = [1.0, 1.0, 1.80]
    task_weights = [1.0, 1.05, 1.20]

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
            yb = b["y"].to(dev_gpu); ym = b["ymask"].to(dev_gpu)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg1 = _fwd(model, b, dev_gpu)
                lg2 = _fwd(model, b, dev_gpu)
                l1 = v9_multitask_loss(lg1, yb, ym, pos_weights, task_weights, smooth=0.02, rank_w=0.15)
                l2 = v9_multitask_loss(lg2, yb, ym, pos_weights, task_weights, smooth=0.02, rank_w=0.15)
                loss = 0.5 * (l1 + l2) + 0.10 * symmetric_kl_loss(lg1, lg2, mask=ym)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update()
            ema.update(model)
            tot_l += float(loss.item()); ns += 1
        print(f"  [F{fold} Unified-3Acyl(Kcr+Ksucc+Kac)] ep={ep} loss={tot_l/max(ns,1):.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)
        if ep == epochs - 1:
            st3 = ema.state_dict_cpu()
        elif ep == epochs:
            st4 = ema.state_dict_cpu()

    st_final = _blend(st3, st4, 0.50, 0.50)
    _load_st(model, st_final)

    te_out, attn_out = {}, {}
    for hi, tname in enumerate(TASKS):
        te_idx = np.nonzero(te_df["Task"].to_numpy() == tname)[0]
        te_ld = DataLoader(TriAcylDataset(te_df, t_cache, te_idx, pos9_sc, with_labels=False),
                           batch_size=64, shuffle=False, collate_fn=collate_tri)
        pt, at = predict_tri(model, te_ld, dev_gpu, head_idx=hi, collect_attn=True)
        te_out[tname] = pt[:, hi].astype(np.float32)
        attn_out[tname] = at.astype(np.float16)

    del model, opt, scaler, ema, st3, st4, st_final
    gc.collect(); torch.cuda.empty_cache()

    np.savez_compressed(fdir / "test_probs.npz", **te_out)
    np.savez_compressed(fdir / "test_attns.npz", **attn_out)
    print(f"[V11-Lean | Fold {fold}] COMPLETE in {(time.time()-t0)/60:.1f} min", flush=True)


def run_preflight(args):
    print("=== V11 ULTRA-LEAN (No D BiGRU, No E MHSA/SwiGLU, No G OOF) PREFLIGHT ===", flush=True)
    dev = torch.device("cuda")
    B = 4
    m = KATNetBioCleanV11Lean(str(args.esm3b), d=256, lora_rank=16).to(dev)
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    h = torch.randn((B, 61, 2560), dtype=torch.float16, device=dev)
    tm = torch.ones((B, 61), dtype=torch.float32, device=dev)
    aa = torch.randint(1, 21, (B, 61), device=dev)
    mk = torch.ones((B, 61), dtype=torch.bool, device=dev)
    ex = torch.randn((B, EXTRA_CTX_DIM), dtype=torch.float32, device=dev)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg, attns = m(h, tm, aa, mk, ex, return_attn=True)
        lg.pow(2).mean().backward()
    assert torch.isfinite(lg).all() and lg.shape == (B, 3) and len(attns) == 3
    print(f"  [OK] V11-Lean: trainable_params={n_train:,}, logits={tuple(lg.shape)}, max_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    del m, h, tm, aa, mk, ex, lg, attns
    gc.collect(); torch.cuda.empty_cache()
    print("=== PREFLIGHT PASSED 100% ===", flush=True)


def aggregate_and_report(args, t0):
    _, te_df = _load_all3_dfs(args.data)

    te_probs = {t: None for t in TASKS}
    te_per_fold = {t: [] for t in TASKS}
    attn_acc = {t: None for t in TASKS}

    for fold in range(1, 6):
        zt = np.load(args.work / f"fold_{fold}" / "test_probs.npz")
        za = np.load(args.work / f"fold_{fold}" / "test_attns.npz")
        for t in TASKS:
            pt = zt[t].astype(np.float64)
            at = za[t].astype(np.float64)
            te_per_fold[t].append(pt)
            te_probs[t] = pt / 5.0 if te_probs[t] is None else te_probs[t] + pt / 5.0
            attn_acc[t] = at / 5.0 if attn_acc[t] is None else attn_acc[t] + at / 5.0

    rows = []
    fold_summary_rows = []
    t3_summary = None
    attn_profiles = {}

    for tname in TASKS:
        m_t = (te_df["Task"].to_numpy() == tname)
        y_t = te_df.loc[m_t, f"{tname}_Label"].to_numpy(int)
        p_t = te_probs[tname]

        tm = eval_binary(y_t, p_t, FIXED_THRESHOLD)
        rows.append({
            "Model": "KAT-Net++ BioClean V11 (No D/E/OOF)", "Task": tname, "Threshold": FIXED_THRESHOLD,
            "ACC": tm["ACC"], "MCC": tm["MCC"], "AUROC": tm["AUROC"], "AUPRC": tm["AUPRC"],
            "F1": tm["F1"], "Precision": tm["Precision"], "Recall": tm["Recall"], "Specificity": tm["Specificity"],
            "TP": tm["TP"], "FP": tm["FP"], "TN": tm["TN"], "FN": tm["FN"],
        })
        print(f"  [V11-Lean | {tname} @0.50 (5-Fold Avg)] ACC={tm['ACC']:.4f} MCC={tm['MCC']:.4f} AUROC={tm['AUROC']:.4f} AUPRC={tm['AUPRC']:.4f} F1={tm['F1']:.4f} (TP={tm['TP']} FP={tm['FP']} TN={tm['TN']} FN={tm['FN']})", flush=True)


        f_ms = [eval_binary(y_t, pf, FIXED_THRESHOLD) for pf in te_per_fold[tname]]
        fold_summary_rows.append({
            "Model": "V11-Lean (Single-Fold Mean±SD @0.50)", "Task": tname,
            "ACC_mean": float(np.mean([m["ACC"] for m in f_ms])), "ACC_sd": float(np.std([m["ACC"] for m in f_ms], ddof=1)),
            "MCC_mean": float(np.mean([m["MCC"] for m in f_ms])), "MCC_sd": float(np.std([m["MCC"] for m in f_ms], ddof=1)),
            "AUROC_mean": float(np.mean([m["AUROC"] for m in f_ms])), "AUROC_sd": float(np.std([m["AUROC"] for m in f_ms], ddof=1)),
            "AUPRC_mean": float(np.mean([m["AUPRC"] for m in f_ms])), "AUPRC_sd": float(np.std([m["AUPRC"] for m in f_ms], ddof=1)),
        })

        attn_profiles[tname] = {
            "pos_mean_61": [round(float(x), 6) for x in attn_acc[tname][y_t == 1].mean(axis=0)],
            "neg_mean_61": [round(float(x), 6) for x in attn_acc[tname][y_t == 0].mean(axis=0)],
        }

        if tname == "Ksucc":
            _, t3 = run_table3_ksucc_repeats(y_t, p_t, FIXED_THRESHOLD, n_repeats=100, seed=42)
            t3_summary = {
                "Model": "KAT-Net++ BioClean V11 (No D/E/OOF)", "Threshold": FIXED_THRESHOLD,
                "ACC_mean": t3["ACC_mean"], "ACC_sd": t3["ACC_sd"],
                "MCC_mean": t3["MCC_mean"], "MCC_sd": t3["MCC_sd"],
                "AUROC_mean": t3["AUROC_mean"], "AUROC_sd": t3["AUROC_sd"],
                "AUPRC_mean": t3["AUPRC_mean"], "AUPRC_sd": t3["AUPRC_sd"],
            }
            print(f"  [V11-Lean | Table3 @0.50] ACC={t3['ACC_mean']:.4f}+/-{t3['ACC_sd']:.4f} MCC={t3['MCC_mean']:.4f}+/-{t3['MCC_sd']:.4f} AUROC={t3['AUROC_mean']:.4f}+/-{t3['AUROC_sd']:.4f} AUPRC={t3['AUPRC_mean']:.4f}+/-{t3['AUPRC_sd']:.4f}", flush=True)

    df_t2 = pd.DataFrame(rows)
    df_t3 = pd.DataFrame([t3_summary])
    df_fs = pd.DataFrame(fold_summary_rows)
    macro = {
        "Model": "KAT-Net++ BioClean V11 (No D BiGRU / No E MHSA-SwiGLU / No G OOF, thr=0.50)",
        "Threshold": FIXED_THRESHOLD,
        "Macro_ACC": float(df_t2["ACC"].mean()),
        "Macro_MCC": float(df_t2["MCC"].mean()),
        "Macro_AUROC": float(df_t2["AUROC"].mean()),
        "Macro_AUPRC": float(df_t2["AUPRC"].mean()),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }

    for base in (args.work, args.work.parent):
        df_t2.to_csv(base / "v11_table2_test_metrics.csv", index=False)
        df_t3.to_csv(base / "v11_table3_ksucc_balanced.csv", index=False)
        df_fs.to_csv(base / "v11_single_fold_summary.csv", index=False)
        (base / "v11_report.json").write_text(json.dumps({"macro": macro, "table2": rows, "single_fold": fold_summary_rows, "table3": t3_summary}, indent=2), encoding="utf-8")
        (base / "v11_attention_profiles.json").write_text(json.dumps(attn_profiles, indent=2), encoding="utf-8")
        np.savez_compressed(base / "v11_test_probs.npz", **te_probs)

    print(f"\n=== KAT-Net++ BioClean V11 (No D/E/OOF) COMPLETE in {macro['elapsed_min']} min ===", flush=True)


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
    print("\n=== PHASE 1: Parallel Dual-GPU ESM-2 3B Caching (ALL 3 Datasets: Kcr + Ksucc + Kac) ===", flush=True)
    run_pair(base_cmd + ["--stage", "cache", "--split", "dev"],
             base_cmd + ["--stage", "cache", "--split", "test"])

    print("\n=== PHASE 2: Parallel Dual-GPU 5-Fold Unified V11 Training (GPU0: F1,F3,F5 ; GPU1: F2,F4) ===", flush=True)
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
        dev_df, te_df = _load_all3_dfs(args.data)
        df = te_df if args.split == "test" else dev_df
        uni = json.loads((args.data / "uniprot_full_seqs.json").read_text(encoding="utf-8"))
        build_all3_3b_cache(df, uni, str(args.esm3b), args.cache, args.split)
    elif args.stage == "folds":
        for fk in [int(x.strip()) for x in args.fold_list.split(",") if x.strip()]:
            train_fold_v11(fk, args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
