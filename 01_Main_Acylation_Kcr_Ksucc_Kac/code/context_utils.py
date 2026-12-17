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
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from transformers import AutoTokenizer, EsmModel

from losses_and_ema import (
    AA_ORDER, DeepESMLoRA, ModelEMA,
    v9_multitask_loss, v9_kac_loss, symmetric_kl_loss,
)
from protein_context import _compute_crop, _pool4_full, _slice_win61_from_full
from metrics import select_task_threshold, eval_binary
from balanced_eval import run_table3_ksucc_repeats
from becanet_modules import (
    AA_TO_ID, seed_all, _unit_vec, _extract_pos9,
    BioCSRE, MotifGradientBlock, CenterAttentionTaskHead,
)

TASKS = ["Ksucc", "Kac"]

EXTRA_CTX_DIM = 2560 + 2560 + 2560 + 9


@torch.no_grad()
def build_ks_kac_3b_cache(df: pd.DataFrame, uniprot_seqs: dict, esm3b_dir: str,
                          cache_dir: Path, prefix: str, max_crop: int = 510):

    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / f"{prefix}_ks_kac_3b.done"
    if marker.is_file():
        print(f"[CacheV10.1-3B] Reusing {prefix} cache", flush=True)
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


    print(f"[CacheV10.1-3B] {prefix}: N={N} -> {N-len(unmatched)} full-protein matched ({len(crop_groups)} unique crops), {len(unmatched)} window-only", flush=True)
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
        if st % 400 < bs_f:
            print(f"  [3B-Full {prefix}] {min(st, len(crop_keys))}/{len(crop_keys)} crops ({(time.time()-t0)/60:.1f}m)", flush=True)

    for mm in (mm_h32, mm_mask, mm_fpool, mm_pos9):
        mm.flush()
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()
    marker.write_text("ok", encoding="utf-8")
    print(f"[CacheV10.1-3B] {prefix} COMPLETE in {(time.time()-t0)/60:.1f} min", flush=True)


def load_ks_kac_cache(cache_dir: Path, prefix: str):
    return dict(
        h32_61=np.load(cache_dir / f"{prefix}_h32_61.npy", mmap_mode="r"),
        mask_61=np.load(cache_dir / f"{prefix}_mask_61.npy", mmap_mode="r"),
        fpool=np.load(cache_dir / f"{prefix}_fpool.npy", mmap_mode="r"),
        pos9=np.load(cache_dir / f"{prefix}_pos9.npy", mmap_mode="r"),
    )


class KATNetBioCleanV10_1(nn.Module):
    def __init__(self, esm3b_dir: str, d: int = 256, lora_rank: int = 16,
                 token_mask_p: float = 0.06, dropout: float = 0.22):
        super().__init__()
        self.token_mask_p = token_mask_p
        self.lora_backbone = DeepESMLoRA(
            esm3b_dir, total_layers=36, start_layer=32, rank=lora_rank, alpha=2.0 * lora_rank, freeze_fp16=True
        )
        self.proj_esm = nn.Sequential(nn.LayerNorm(2560), nn.Dropout(0.15), nn.Linear(2560, d), nn.GELU())
        self.csre = BioCSRE(d)
        self.fuse_gate = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.Sigmoid())
        self.fuse_proj = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        self.blocks = nn.ModuleList([
            MotifGradientBlock(d, heads=8, dropout=dropout),
            MotifGradientBlock(d, heads=8, dropout=dropout),
        ])

        self.heads = nn.ModuleList([
            CenterAttentionTaskHead(d, extra_ctx_dim=EXTRA_CTX_DIM, dropout=0.28),
            CenterAttentionTaskHead(d, extra_ctx_dim=EXTRA_CTX_DIM, dropout=0.32),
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


class DualAcylDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache: dict, indices: np.ndarray,
                 pos9_scaler: StandardScaler, with_labels: bool = True, task_only: str = None):
        self.df = df; self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)
        self.p_mean = pos9_scaler.mean_.astype(np.float32)
        self.p_scale = np.where(pos9_scaler.scale_ > 1e-6, pos9_scaler.scale_, 1.0).astype(np.float32)
        self.with_labels = with_labels
        self.task_only = task_only
        self.seqs = df["Dynamic_Sequence"].astype(str).tolist()
        self.centers = df["Center_K_Index"].to_numpy(int)
        if with_labels:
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


        rel_contrast = _unit_vec(fp[0] - fp[3])
        extra_ctx = np.concatenate([rel_contrast, _unit_vec(fp[2]), _unit_vec(fp[3]), p9]).astype(np.float32)

        item = dict(h_in=h_in, tok_mask=tok_mask, aa61=aa61, mask61=mask61, extra_ctx=extra_ctx)
        if self.with_labels:
            if self.task_only == "Kac":
                item["y"] = np.float32(self.y_ka[gi] == 1)
            else:
                yv = np.array([self.y_ks[gi], self.y_ka[gi]], dtype=np.int64)
                item["y"] = (yv == 1).astype(np.float32)
                item["ymask"] = (yv != -1).astype(np.float32)
        return item


def collate_dual(batch):
    out = dict(
        h_in=torch.from_numpy(np.stack([b["h_in"] for b in batch])),
        tok_mask=torch.from_numpy(np.stack([b["tok_mask"] for b in batch])),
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
        b["aa61"].to(dev, non_blocking=True),
        b["mask61"].to(dev, non_blocking=True),
        b["extra_ctx"].to(dev, non_blocking=True),
        return_attn=return_attn,
    )


@torch.no_grad()
def predict_dual(model, loader, dev, head_idx=0, collect_attn=False):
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


def _fit_platt_1d(p, y):
    z = logit(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6))
    y = np.asarray(y, dtype=np.float64)
    def obj(ab):
        a, b = ab[0], ab[1]
        s = a * z + b
        loss = np.mean(np.logaddexp(0.0, s) - y * s) + 1e-3 * ((a - 1.0) ** 2)
        d = (expit(s) - y) / len(y)
        return float(loss), np.array([float(np.dot(d, z) + 2e-3 * (a - 1.0)), float(np.sum(d))])
    res = minimize(obj, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B", bounds=[(0.1, 5.0), (-6.0, 6.0)])
    return float(res.x[0]), float(res.x[1])


def nested_platt_calibrate(y_oof, folds_oof, p_oof, p_te):

    p_oof_cal = np.zeros_like(p_oof, dtype=np.float64)
    for fk in sorted(set(folds_oof)):
        m_va = (folds_oof == fk)
        a, b = _fit_platt_1d(p_oof[~m_va], y_oof[~m_va])
        z_va = logit(np.clip(p_oof[m_va], 1e-6, 1.0 - 1e-6))
        p_oof_cal[m_va] = expit(np.clip(a * z_va + b, -30.0, 30.0))
    a_all, b_all = _fit_platt_1d(p_oof, y_oof)
    z_te = logit(np.clip(p_te, 1e-6, 1.0 - 1e-6))
    p_te_cal = expit(np.clip(a_all * z_te + b_all, -30.0, 30.0))
    return p_oof_cal, p_te_cal, (a_all, b_all)


def _blend(st_a, st_b, wa, wb):
    return {k: (wa * st_a[k].float() + wb * st_b[k].float()).half() for k in st_b}


def _load_st(model, st):
    for n, p in model.named_parameters():
        if n in st:
            p.data.copy_(st[n].to(p.device, dtype=p.dtype))


def _load_filtered_dfs(data_dir: Path):
    dev_full = pd.read_csv(data_dir / "development_main.csv")
    dev_df = dev_full[(dev_full["Ksucc_Label"] != -1) | (dev_full["Kac_Label"] != -1)].reset_index(drop=True)
    te_in = pd.read_csv(data_dir / "test_inputs.csv")
    te_lb = pd.read_csv(data_dir / "test_labels.csv")
    te_all = te_in.merge(te_lb, on="Core_Key", how="inner")
    te_df = te_all[te_all["Task"].isin(["Ksucc", "Kac"])].reset_index(drop=True)
    return dev_df, te_df


def train_fold_v10_1(fold: int, args):
    t0 = time.time()
    fdir = args.work / f"fold_{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "test_probs.npz").is_file() and (fdir / "oof_probs.npz").is_file():
        print(f"[V10.1 | Fold {fold}] Already done, skipping.", flush=True)
        return

    dev_df, te_df = _load_filtered_dfs(args.data)
    d_cache = load_ks_kac_cache(args.cache, "dev")
    t_cache = load_ks_kac_cache(args.cache, "test")

    folds = dev_df["Fold"].to_numpy(int)
    m_ks_d = (dev_df["Ksucc_Label"].to_numpy(int) != -1)
    m_ka_d = (dev_df["Kac_Label"].to_numpy(int) != -1)
    tr_all = np.nonzero(folds != fold)[0]
    va_ks = np.nonzero(m_ks_d & (folds == fold))[0]
    va_ka = np.nonzero(m_ka_d & (folds == fold))[0]
    tr_ka = np.nonzero(m_ka_d & (folds != fold))[0]

    te_ks = np.nonzero(te_df["Task"].to_numpy() == "Ksucc")[0]
    te_ka = np.nonzero(te_df["Task"].to_numpy() == "Kac")[0]

    pos9_sc = StandardScaler().fit(np.asarray(d_cache["pos9"][folds != fold], dtype=np.float32))
    dev_gpu = torch.device("cuda")


    y_ka_tr = dev_df.iloc[tr_ka]["Kac_Label"].to_numpy(int)
    ka_pw = math.sqrt(max(1.0, float((y_ka_tr == 0).sum()) / max(1.0, float((y_ka_tr == 1).sum()))))


    seed_all(42 + 10 * fold)
    tr_ld = DataLoader(DualAcylDataset(dev_df, d_cache, tr_all, pos9_sc, with_labels=True),
                       batch_size=40, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_dual, drop_last=True)
    model = KATNetBioCleanV10_1(str(args.esm3b), d=256, lora_rank=16, token_mask_p=0.06, dropout=0.22).to(dev_gpu)
    ema = ModelEMA(model, decay=0.988)
    lr_lora, lr_head = 3.8e-5, 1.7e-4
    opt = torch.optim.AdamW(model.param_groups(lr_lora=lr_lora, lr_head=lr_head, wd=0.025))
    scaler = torch.amp.GradScaler("cuda")
    epochs = 4
    st3, st4 = None, None
    for ep in range(1, epochs + 1):
        model.train()
        tot_l, ns = 0.0, 0
        for step, b in enumerate(tr_ld):
            prog = ((ep - 1) + (step + 1) / max(len(tr_ld), 1)) / epochs
            warm = min(1.0, ((ep - 1) * len(tr_ld) + step + 1) / max(len(tr_ld) * 0.6, 1.0))
            cos = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = lr_lora * warm * cos
            opt.param_groups[1]["lr"] = lr_head * warm * cos
            opt.zero_grad(set_to_none=True)
            yb = b["y"].to(dev_gpu); ym = b["ymask"].to(dev_gpu)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg1 = _fwd(model, b, dev_gpu)
                lg2 = _fwd(model, b, dev_gpu)
                l1 = v9_multitask_loss(lg1, yb, ym, [1.0, ka_pw], [1.0, 1.25], smooth=0.02, rank_w=0.18)
                l2 = v9_multitask_loss(lg2, yb, ym, [1.0, ka_pw], [1.0, 1.25], smooth=0.02, rank_w=0.18)
                loss = 0.5 * (l1 + l2) + 0.12 * symmetric_kl_loss(lg1, lg2, mask=ym)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update()
            ema.update(model)
            tot_l += float(loss.item()); ns += 1
        print(f"  [F{fold} Stage1-Joint(Ksucc+Kac)] ep={ep} loss={tot_l/max(ns,1):.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)
        if ep == epochs - 1:
            st3 = ema.state_dict_cpu()
        elif ep == epochs:
            st4 = ema.state_dict_cpu()

    st_ks = _blend(st3, st4, 0.55, 0.45)
    st_ka_s1 = _blend(st3, st4, 0.45, 0.55)


    oof_out, te_out, attn_out = {}, {}, {}

    _load_st(model, st_ks)
    va_ks_ld = DataLoader(DualAcylDataset(dev_df, d_cache, va_ks, pos9_sc, False), batch_size=64, shuffle=False, collate_fn=collate_dual)
    te_ks_ld = DataLoader(DualAcylDataset(te_df, t_cache, te_ks, pos9_sc, False), batch_size=64, shuffle=False, collate_fn=collate_dual)
    oof_out["Ksucc_idx"] = va_ks
    oof_out["Ksucc_p"] = predict_dual(model, va_ks_ld, dev_gpu)[:, 0].astype(np.float32)
    p_ks_t, a_ks_t = predict_dual(model, te_ks_ld, dev_gpu, head_idx=0, collect_attn=True)
    te_out["Ksucc"] = p_ks_t[:, 0].astype(np.float32)
    attn_out["Ksucc"] = a_ks_t.astype(np.float16)

    _load_st(model, st_ka_s1)
    va_ka_ld = DataLoader(DualAcylDataset(dev_df, d_cache, va_ka, pos9_sc, False), batch_size=64, shuffle=False, collate_fn=collate_dual)
    te_ka_ld = DataLoader(DualAcylDataset(te_df, t_cache, te_ka, pos9_sc, False), batch_size=64, shuffle=False, collate_fn=collate_dual)
    oof_out["Kac_idx"] = va_ka
    oof_out["Kac_s1_p"] = predict_dual(model, va_ka_ld, dev_gpu)[:, 1].astype(np.float32)
    p_ka_s1_t, a_ka_s1_t = predict_dual(model, te_ka_ld, dev_gpu, head_idx=1, collect_attn=True)
    te_out["Kac_s1"] = p_ka_s1_t[:, 1].astype(np.float32)


    seed_all(242 + 10 * fold)
    _load_st(model, st_ka_s1)
    model.token_mask_p = 0.08
    tr_ka_ld = DataLoader(DualAcylDataset(dev_df, d_cache, tr_ka, pos9_sc, with_labels=True, task_only="Kac"),
                          batch_size=36, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_dual, drop_last=True)
    ema2 = ModelEMA(model, decay=0.982)
    lr_l2, lr_h2 = 1.4e-5, 8.0e-5
    opt2 = torch.optim.AdamW(model.param_groups(lr_lora=lr_l2, lr_head=lr_h2, wd=0.035))
    scaler2 = torch.amp.GradScaler("cuda")
    ep2_n = 2
    st_f1, st_f2 = None, None
    for ep in range(1, ep2_n + 1):
        model.train()
        tot_l, ns = 0.0, 0
        for step, b in enumerate(tr_ka_ld):
            prog = ((ep - 1) + (step + 1) / max(len(tr_ka_ld), 1)) / ep2_n
            cos = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt2.param_groups[0]["lr"] = lr_l2 * cos
            opt2.param_groups[1]["lr"] = lr_h2 * cos
            opt2.zero_grad(set_to_none=True)
            yb = b["y"].to(dev_gpu)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg1 = _fwd(model, b, dev_gpu)[:, 1:2]
                lg2 = _fwd(model, b, dev_gpu)[:, 1:2]
                l1 = v9_kac_loss(lg1, yb, pos_weight=ka_pw, smooth=0.02, rank_w=0.25)
                l2 = v9_kac_loss(lg2, yb, pos_weight=ka_pw, smooth=0.02, rank_w=0.25)
                loss = 0.5 * (l1 + l2) + 0.15 * symmetric_kl_loss(lg1, lg2)
            scaler2.scale(loss).backward()
            scaler2.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler2.step(opt2); scaler2.update()
            ema2.update(model)
            tot_l += float(loss.item()); ns += 1
        print(f"  [F{fold} Stage2-KacTransfer] ep={ep} loss={tot_l/max(ns,1):.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)
        if ep == 1:
            st_f1 = ema2.state_dict_cpu()
        else:
            st_f2 = ema2.state_dict_cpu()

    st_ka_s2 = _blend(st_f1, st_f2, 0.40, 0.60)
    _load_st(model, st_ka_s2)
    oof_out["Kac_s2_p"] = predict_dual(model, va_ka_ld, dev_gpu)[:, 1].astype(np.float32)
    p_ka_s2_t, a_ka_s2_t = predict_dual(model, te_ka_ld, dev_gpu, head_idx=1, collect_attn=True)
    te_out["Kac_s2"] = p_ka_s2_t[:, 1].astype(np.float32)
    attn_out["Kac"] = (0.5 * a_ka_s1_t + 0.5 * a_ka_s2_t).astype(np.float16)

    del model, opt, opt2, scaler, scaler2, ema, ema2, st3, st4, st_ks, st_ka_s1, st_ka_s2, st_f1, st_f2
    gc.collect(); torch.cuda.empty_cache()

    np.savez_compressed(fdir / "oof_probs.npz", **oof_out)
    np.savez_compressed(fdir / "test_probs.npz", **te_out)
    np.savez_compressed(fdir / "test_attns.npz", **attn_out)
    print(f"[V10.1 | Fold {fold}] COMPLETE in {(time.time()-t0)/60:.1f} min", flush=True)


def run_preflight(args):
    print("=== V10.1 BIOCLEAN (Ksucc+Kac) PREFLIGHT ===", flush=True)
    dev = torch.device("cuda")
    B = 4
    m = KATNetBioCleanV10_1(str(args.esm3b), d=256, lora_rank=16).to(dev)
    h = torch.randn((B, 61, 2560), dtype=torch.float16, device=dev)
    tm = torch.ones((B, 61), dtype=torch.float32, device=dev)
    aa = torch.randint(1, 21, (B, 61), device=dev)
    mk = torch.ones((B, 61), dtype=torch.bool, device=dev)
    ex = torch.randn((B, EXTRA_CTX_DIM), dtype=torch.float32, device=dev)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg, attns = m(h, tm, aa, mk, ex, return_attn=True)
        lg.pow(2).mean().backward()
    assert torch.isfinite(lg).all() and lg.shape == (B, 2) and len(attns) == 2
    print(f"  [OK] V10.1 Dual-Acyl: logits={tuple(lg.shape)}, max_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    del m, h, tm, aa, mk, ex, lg, attns
    gc.collect(); torch.cuda.empty_cache()
    print("=== PREFLIGHT PASSED 100% ===", flush=True)


def aggregate_and_report(args, t0):
    dev_df, te_df = _load_filtered_dfs(args.data)
    folds = dev_df["Fold"].to_numpy(int)
    m_ks_d = (dev_df["Ksucc_Label"].to_numpy(int) != -1)
    m_ka_d = (dev_df["Kac_Label"].to_numpy(int) != -1)

    oof_ks = np.zeros(len(dev_df), dtype=np.float64)
    oof_ka_s1 = np.zeros(len(dev_df), dtype=np.float64)
    oof_ka_s2 = np.zeros(len(dev_df), dtype=np.float64)
    te_ks, te_ka_s1, te_ka_s2 = None, None, None
    attn_acc = {}

    for fold in range(1, 6):
        zo = np.load(args.work / f"fold_{fold}" / "oof_probs.npz")
        zt = np.load(args.work / f"fold_{fold}" / "test_probs.npz")
        za = np.load(args.work / f"fold_{fold}" / "test_attns.npz")
        oof_ks[zo["Ksucc_idx"]] = zo["Ksucc_p"]
        oof_ka_s1[zo["Kac_idx"]] = zo["Kac_s1_p"]
        oof_ka_s2[zo["Kac_idx"]] = zo["Kac_s2_p"]
        if te_ks is None:
            te_ks = np.zeros_like(zt["Ksucc"], dtype=np.float64)
            te_ka_s1 = np.zeros_like(zt["Kac_s1"], dtype=np.float64)
            te_ka_s2 = np.zeros_like(zt["Kac_s2"], dtype=np.float64)
            attn_acc["Ksucc"] = np.zeros_like(za["Ksucc"], dtype=np.float64)
            attn_acc["Kac"] = np.zeros_like(za["Kac"], dtype=np.float64)
        te_ks += zt["Ksucc"] / 5.0
        te_ka_s1 += zt["Kac_s1"] / 5.0
        te_ka_s2 += zt["Kac_s2"] / 5.0
        attn_acc["Ksucc"] += za["Ksucc"].astype(np.float64) / 5.0
        attn_acc["Kac"] += za["Kac"].astype(np.float64) / 5.0


    y_ka_d = dev_df.loc[m_ka_d, "Kac_Label"].to_numpy(int)
    best_w, best_j = 1.0, -1.0
    for w2 in (0.0, 0.25, 0.50, 0.75, 1.0):
        cand = (1.0 - w2) * oof_ka_s1[m_ka_d] + w2 * oof_ka_s2[m_ka_d]
        j = 0.5 * roc_auc_score(y_ka_d, cand) + 0.5 * average_precision_score(y_ka_d, cand)
        if j > best_j:
            best_j, best_w = j, w2
    print(f"  [OOF Kac Stage Select] Stage1 AUROC={roc_auc_score(y_ka_d, oof_ka_s1[m_ka_d]):.4f} | Stage2 AUROC={roc_auc_score(y_ka_d, oof_ka_s2[m_ka_d]):.4f} -> selected w_stage2={best_w:.2f}", flush=True)

    oof_ka_raw = (1.0 - best_w) * oof_ka_s1[m_ka_d] + best_w * oof_ka_s2[m_ka_d]
    te_ka_raw = (1.0 - best_w) * te_ka_s1 + best_w * te_ka_s2

    y_ks_d = dev_df.loc[m_ks_d, "Ksucc_Label"].to_numpy(int)
    oof_ks_cal, te_ks_cal, ab_ks = nested_platt_calibrate(y_ks_d, folds[m_ks_d], oof_ks[m_ks_d], te_ks)
    oof_ka_cal, te_ka_cal, ab_ka = nested_platt_calibrate(y_ka_d, folds[m_ka_d], oof_ka_raw, te_ka_raw)

    rows = []
    t3_summary = None
    attn_profiles = {}
    te_probs_save = {}

    for tname, y_d, p_d_raw, p_d_cal, p_t_raw, p_t_cal, ab in [
        ("Ksucc", y_ks_d, oof_ks[m_ks_d], oof_ks_cal, te_ks, te_ks_cal, ab_ks),
        ("Kac", y_ka_d, oof_ka_raw, oof_ka_cal, te_ka_raw, te_ka_cal, ab_ka),
    ]:

        pol_cal = select_task_threshold(y_d, p_d_cal, task_name=tname)
        pol_raw = select_task_threshold(y_d, p_d_raw, task_name=tname)
        om_cal = eval_binary(y_d, p_d_cal, pol_cal["threshold"])
        om_raw = eval_binary(y_d, p_d_raw, pol_raw["threshold"])
        use_cal = (om_cal["MCC"] >= om_raw["MCC"])
        p_d, p_t, thr, mode_str = (p_d_cal, p_t_cal, float(pol_cal["threshold"]), f"platt({ab[0]:.2f},{ab[1]:.2f})") if use_cal else (p_d_raw, p_t_raw, float(pol_raw["threshold"]), "raw")

        m_t = (te_df["Task"].to_numpy() == tname)
        y_t = te_df.loc[m_t, f"{tname}_Label"].to_numpy(int)
        om = eval_binary(y_d, p_d, thr)
        tm = eval_binary(y_t, p_t, thr)
        te_probs_save[tname] = p_t.astype(np.float64)
        te_probs_save[f"{tname}_raw"] = p_t_raw.astype(np.float64)
        te_probs_save[f"{tname}_cal"] = p_t_cal.astype(np.float64)

        rows.append({
            "Model": "KAT-Net++ BioClean V10.1", "Task": tname, "Calib": mode_str, "Threshold": round(thr, 4),
            "ACC": tm["ACC"], "MCC": tm["MCC"], "AUROC": tm["AUROC"], "AUPRC": tm["AUPRC"],
            "F1": tm["F1"], "Precision": tm["Precision"], "Recall": tm["Recall"], "Specificity": tm["Specificity"],
            "TP": tm["TP"], "FP": tm["FP"], "TN": tm["TN"], "FN": tm["FN"],
            "OOF_MCC": om["MCC"], "OOF_AUROC": om["AUROC"], "OOF_AUPRC": om["AUPRC"],
        })
        print(f"  [V10.1 | {tname} ({mode_str})] TEST ACC={tm['ACC']:.4f} MCC={tm['MCC']:.4f} AUROC={tm['AUROC']:.4f} AUPRC={tm['AUPRC']:.4f} F1={tm['F1']:.4f} (OOF MCC={om['MCC']:.4f} AUROC={om['AUROC']:.4f})", flush=True)

        attn_profiles[tname] = {
            "pos_mean_61": [round(float(x), 6) for x in attn_acc[tname][y_t == 1].mean(axis=0)],
            "neg_mean_61": [round(float(x), 6) for x in attn_acc[tname][y_t == 0].mean(axis=0)],
        }

        if tname == "Ksucc":
            _, t3 = run_table3_ksucc_repeats(y_t, p_t, thr, n_repeats=100, seed=42)
            t3_summary = {
                "Model": "KAT-Net++ BioClean V10.1", "Threshold": round(thr, 4),
                "ACC_mean": t3["ACC_mean"], "ACC_sd": t3["ACC_sd"],
                "MCC_mean": t3["MCC_mean"], "MCC_sd": t3["MCC_sd"],
                "AUROC_mean": t3["AUROC_mean"], "AUROC_sd": t3["AUROC_sd"],
                "AUPRC_mean": t3["AUPRC_mean"], "AUPRC_sd": t3["AUPRC_sd"],
            }
            print(f"  [V10.1 | Table3] ACC={t3['ACC_mean']:.4f}+/-{t3['ACC_sd']:.4f} MCC={t3['MCC_mean']:.4f}+/-{t3['MCC_sd']:.4f} AUROC={t3['AUROC_mean']:.4f}+/-{t3['AUROC_sd']:.4f} AUPRC={t3['AUPRC_mean']:.4f}+/-{t3['AUPRC_sd']:.4f}", flush=True)

    df_t2 = pd.DataFrame(rows)
    df_t3 = pd.DataFrame([t3_summary])
    macro = {
        "Model": "KAT-Net++ BioClean V10.1 (Ksucc+Kac)",
        "Kac_stage2_weight": best_w,
        "Macro_ACC": float(df_t2["ACC"].mean()),
        "Macro_MCC": float(df_t2["MCC"].mean()),
        "Macro_AUROC": float(df_t2["AUROC"].mean()),
        "Macro_AUPRC": float(df_t2["AUPRC"].mean()),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }

    for base in (args.work, args.work.parent):
        df_t2.to_csv(base / "v10_1_table2_test_metrics.csv", index=False)
        df_t3.to_csv(base / "v10_1_table3_ksucc_balanced.csv", index=False)
        (base / "v10_1_report.json").write_text(json.dumps({"macro": macro, "table2": rows, "table3": t3_summary}, indent=2), encoding="utf-8")
        (base / "v10_1_attention_profiles.json").write_text(json.dumps(attn_profiles, indent=2), encoding="utf-8")
        np.savez_compressed(base / "v10_1_test_probs.npz", **te_probs_save)

    print(f"\n=== KAT-Net++ BioClean V10.1 (Ksucc+Kac) COMPLETE in {macro['elapsed_min']} min ===", flush=True)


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
    print("\n=== PHASE 1: Parallel Dual-GPU ESM-2 3B Full-Protein Caching (Ksucc + Kac ONLY!) ===", flush=True)
    run_pair(base_cmd + ["--stage", "cache", "--split", "dev"],
             base_cmd + ["--stage", "cache", "--split", "test"])

    print("\n=== PHASE 2: Parallel Dual-GPU 5-Fold V10.1 Training (GPU0: F1,F3,F5 ; GPU1: F2,F4) ===", flush=True)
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
        dev_df, te_df = _load_filtered_dfs(args.data)
        df = te_df if args.split == "test" else dev_df
        uni = json.loads((args.data / "uniprot_full_seqs.json").read_text(encoding="utf-8"))
        build_ks_kac_3b_cache(df, uni, str(args.esm3b), args.cache, args.split)
    elif args.stage == "folds":
        for fk in [int(x.strip()) for x in args.fold_list.split(",") if x.strip()]:
            train_fold_v10_1(fk, args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
