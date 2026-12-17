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
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

from losses_and_ema import (
    DeepESMLoRA, ModelEMA, v9_multitask_loss, symmetric_kl_loss,
)
from metrics import select_task_threshold, eval_binary
from balanced_eval import run_table3_ksucc_repeats
from becanet_modules import (
    seed_all, BioCSRE, MotifGradientBlock, CenterAttentionTaskHead,
)
from context_utils import (
    EXTRA_CTX_DIM as REL_CTX_DIM,
    nested_platt_calibrate, _blend, _load_st,
)
from esm_cache import (
    TASKS, FIXED_THRESHOLD, PureMultiScaleCNNBlock,
    build_all3_3b_cache, load_all3_cache, _load_all3_dfs,
)
from acylation_dataset import (
    TriAcylV10_1Dataset, collate_v10_1_all3, _fwd, predict_v10_1,
)
from ablation_modules import (
    build_window_only_3b_cache, NoCNNMotifBlock,
)

A6_LABELS = {
    "Full": "BECA-Net (Full)",
    "F-A1": "F-A1: w/o Full-Protein & Relative Contrast",
    "F-A2": "F-A2: w/o BioCSRE (10-D PhysChem)",
    "F-A3": "F-A3: w/o Multi-Scale CNN (Panel C)",
    "F-A4": "F-A4: w/o BiGRU & MHSA (Panel D+E)",
    "F-A5": "F-A5: w/o Cross-Acylation Joint MTL",
}


@torch.no_grad()
def preapply_frozen_top4(cache_dir: Path, prefix: str, esm3b_dir: str, bs: int = 128):
    marker = cache_dir / f"{prefix}_top4_frozen.done"
    if marker.is_file():
        print(f"[FrozenTop4] Already applied for {cache_dir.name}/{prefix}", flush=True)
        return
    t0 = time.time()
    dev = torch.device("cuda")
    h_path = cache_dir / f"{prefix}_h32_61.npy"
    m_path = cache_dir / f"{prefix}_mask_61.npy"
    mm_h = np.load(h_path, mmap_mode="r+")
    mm_m = np.load(m_path, mmap_mode="r")
    N = mm_h.shape[0]


    top4 = DeepESMLoRA(esm3b_dir, total_layers=36, start_layer=32, rank=16, alpha=32.0, freeze_fp16=True).to(dev)
    for n, p in top4.named_parameters():
        p.requires_grad = False
        if "lora_" in n:
            p.data.zero_()
    top4.eval()

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        hb = torch.from_numpy(np.array(mm_h[st:ed], dtype=np.float16)).to(dev)
        mb = torch.from_numpy(np.array(mm_m[st:ed], dtype=np.float32)).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = top4(hb, mb, None, None, already_win61=True)
        mm_h[st:ed] = out.detach().cpu().numpy().astype(np.float16)
    mm_h.flush()
    del top4, mm_h, mm_m
    gc.collect(); torch.cuda.empty_cache()
    marker.write_text("ok", encoding="utf-8")
    print(f"[FrozenTop4] {cache_dir.name}/{prefix} (N={N}) pre-applied in {(time.time()-t0)/60:.2f} min", flush=True)


class BECANetModel(nn.Module):
    def __init__(self, variant: str, d: int = 256, token_mask_p: float = 0.06, dropout: float = 0.22):
        super().__init__()
        self.variant = variant
        self.token_mask_p = token_mask_p
        self.use_biocsre = (variant != "F-A2")
        self.use_prot_ctx = (variant != "F-A1")

        self.proj_esm = nn.Sequential(nn.LayerNorm(2560), nn.Dropout(0.15), nn.Linear(2560, d), nn.GELU())
        if self.use_biocsre:
            self.csre = BioCSRE(d)
            self.fuse_gate = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.Sigmoid())
            self.fuse_proj = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        else:
            self.esm_only_norm = nn.LayerNorm(d)

        if variant == "F-A3":
            self.blocks = nn.ModuleList([NoCNNMotifBlock(d, heads=8, dropout=dropout) for _ in range(2)])
        elif variant == "F-A4":
            self.blocks = nn.ModuleList([PureMultiScaleCNNBlock(d, dropout=dropout) for _ in range(2)])
        else:
            self.blocks = nn.ModuleList([MotifGradientBlock(d, heads=8, dropout=dropout) for _ in range(2)])

        ctx_dim = REL_CTX_DIM if self.use_prot_ctx else 0
        self.heads = nn.ModuleList([
            CenterAttentionTaskHead(d, extra_ctx_dim=0, dropout=0.25),
            CenterAttentionTaskHead(d, extra_ctx_dim=ctx_dim, dropout=0.28),
            CenterAttentionTaskHead(d, extra_ctx_dim=ctx_dim, dropout=0.32),
        ])

    def forward(self, h_in, tok_mask, aa61, mask61, extra_ctx, return_attn: bool = False):
        main_61 = h_in
        if self.training and self.token_mask_p > 0.0:
            drop_tok = (torch.rand(mask61.shape, device=mask61.device) < self.token_mask_p) & mask61
            drop_tok[:, 30] = False
            main_61 = main_61 * (~drop_tok).unsqueeze(-1).to(main_61.dtype)

        x_esm = self.proj_esm(main_61.float())
        if self.use_biocsre:
            x_bio = self.csre(aa61, mask61)
            cat = torch.cat([x_esm, x_bio], dim=-1)
            x = self.fuse_proj(cat * self.fuse_gate(cat)) * mask61.unsqueeze(-1).float()
        else:
            x = self.esm_only_norm(x_esm) * mask61.unsqueeze(-1).float()

        for blk in self.blocks:
            x = blk(x, mask61)

        if return_attn:
            lgs, attns = [], []
            for hi, h in enumerate(self.heads):
                ctx = None if (hi == 0 or not self.use_prot_ctx) else extra_ctx
                lg, w = h(x, mask61, extra_ctx=ctx, return_attn=True)
                lgs.append(lg); attns.append(w)
            return torch.cat(lgs, dim=-1), attns
        logits = [
            h(x, mask61, extra_ctx=(None if (hi == 0 or not self.use_prot_ctx) else extra_ctx))
            for hi, h in enumerate(self.heads)
        ]
        return torch.cat(logits, dim=-1)


def _train_frozen_mtl_fold(variant: str, fold: int, args, cache_dir: Path):
    t0 = time.time()
    vdir = args.work / f"var_{variant}"
    fdir = vdir / f"fold_{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "test_probs.npz").is_file() and (fdir / "oof_probs.npz").is_file():
        return

    dev_df, te_df = _load_all3_dfs(args.data)
    d_cache = load_all3_cache(cache_dir, "dev")
    t_cache = load_all3_cache(cache_dir, "test")

    folds = dev_df["Fold"].to_numpy(int)
    tr_all = np.nonzero(folds != fold)[0]
    m_ka_d = (dev_df["Kac_Label"].to_numpy(int) != -1)
    tr_ka = np.nonzero(m_ka_d & (folds != fold))[0]
    y_ka_tr = dev_df.iloc[tr_ka]["Kac_Label"].to_numpy(int)
    ka_pw = math.sqrt(max(1.0, float((y_ka_tr == 0).sum()) / max(1.0, float((y_ka_tr == 1).sum()))))

    pos9_sc = StandardScaler().fit(np.asarray(d_cache["pos9"][tr_all], dtype=np.float32))
    dev_gpu = torch.device("cuda")

    seed_all(42 + 10 * fold)
    tr_ld = DataLoader(TriAcylV10_1Dataset(dev_df, d_cache, tr_all, pos9_sc, with_labels=True),
                       batch_size=40, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_v10_1_all3, drop_last=True)
    model = BECANetModel(variant=variant, d=256, token_mask_p=0.06, dropout=0.22).to(dev_gpu)
    ema = ModelEMA(model, decay=0.988)
    lr_head = 1.7e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=0.025)
    scaler = torch.amp.GradScaler("cuda")
    epochs = 4
    st3 = st4 = None

    for ep in range(1, epochs + 1):
        model.train()
        tot_l, ns = 0.0, 0
        for step, b in enumerate(tr_ld):
            prog = ((ep - 1) + (step + 1) / max(len(tr_ld), 1)) / epochs
            warm = min(1.0, ((ep - 1) * len(tr_ld) + step + 1) / max(len(tr_ld) * 0.6, 1.0))
            cos = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = lr_head * warm * cos
            opt.zero_grad(set_to_none=True)
            yb = b["y"].to(dev_gpu); ym = b["ymask"].to(dev_gpu)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg1 = _fwd(model, b, dev_gpu)
                lg2 = _fwd(model, b, dev_gpu)
                l1 = v9_multitask_loss(lg1, yb, ym, [1.0, 1.0, ka_pw], [1.0, 1.0, 1.25], smooth=0.02, rank_w=0.18)
                l2 = v9_multitask_loss(lg2, yb, ym, [1.0, 1.0, ka_pw], [1.0, 1.0, 1.25], smooth=0.02, rank_w=0.18)
                loss = 0.5 * (l1 + l2) + 0.12 * symmetric_kl_loss(lg1, lg2, mask=ym)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            ema.update(model)
            tot_l += float(loss.item()); ns += 1
        if ep == epochs - 1:
            st3 = ema.state_dict_cpu()
        elif ep == epochs:
            st4 = ema.state_dict_cpu()

    st_kcr_ks = _blend(st3, st4, 0.55, 0.45)
    st_ka = _blend(st3, st4, 0.45, 0.55)

    oof_out, te_out, attn_out = {}, {}, {}
    for hi, tname, st_use in [(0, "Kcr", st_kcr_ks), (1, "Ksucc", st_kcr_ks), (2, "Kac", st_ka)]:
        _load_st(model, st_use)
        va_idx = np.nonzero((dev_df[f"{tname}_Label"].to_numpy(int) != -1) & (folds == fold))[0]
        te_idx = np.nonzero(te_df["Task"].to_numpy() == tname)[0]
        va_ld = DataLoader(TriAcylV10_1Dataset(dev_df, d_cache, va_idx, pos9_sc, False), batch_size=96, shuffle=False, collate_fn=collate_v10_1_all3)
        te_ld = DataLoader(TriAcylV10_1Dataset(te_df, t_cache, te_idx, pos9_sc, False), batch_size=96, shuffle=False, collate_fn=collate_v10_1_all3)
        oof_out[f"{tname}_idx"] = va_idx
        oof_out[f"{tname}_p"] = predict_v10_1(model, va_ld, dev_gpu)[:, hi].astype(np.float32)
        if variant == "Full":
            pt, at = predict_v10_1(model, te_ld, dev_gpu, head_idx=hi, collect_attn=True)
            te_out[tname] = pt[:, hi].astype(np.float32)
            attn_out[tname] = at.astype(np.float16)
        else:
            te_out[tname] = predict_v10_1(model, te_ld, dev_gpu)[:, hi].astype(np.float32)

    del model, opt, scaler, ema, st3, st4, st_kcr_ks, st_ka
    gc.collect(); torch.cuda.empty_cache()
    np.savez_compressed(fdir / "oof_probs.npz", **oof_out)
    np.savez_compressed(fdir / "test_probs.npz", **te_out)
    if attn_out:
        np.savez_compressed(fdir / "test_attns.npz", **attn_out)
    print(f"[{variant} | Fold {fold}] COMPLETE in {(time.time()-t0)/60:.2f} min", flush=True)


def _train_frozen_a5_single_fold(fold: int, args, cache_dir: Path):
    t0 = time.time()
    vdir = args.work / "var_F-A5"
    fdir = vdir / f"fold_{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "test_probs.npz").is_file() and (fdir / "oof_probs.npz").is_file():
        return

    dev_df, te_df = _load_all3_dfs(args.data)
    d_cache = load_all3_cache(cache_dir, "dev")
    t_cache = load_all3_cache(cache_dir, "test")
    folds = dev_df["Fold"].to_numpy(int)
    dev_gpu = torch.device("cuda")

    oof_out, te_out = {}, {}
    for hi, tname in enumerate(TASKS):
        m_t_d = (dev_df[f"{tname}_Label"].to_numpy(int) != -1)
        tr_idx = np.nonzero(m_t_d & (folds != fold))[0]
        va_idx = np.nonzero(m_t_d & (folds == fold))[0]
        te_idx = np.nonzero(te_df["Task"].to_numpy() == tname)[0]
        pos9_sc = StandardScaler().fit(np.asarray(d_cache["pos9"][tr_idx], dtype=np.float32))

        pw = 1.0
        if tname == "Kac":
            yt = dev_df.iloc[tr_idx]["Kac_Label"].to_numpy(int)
            pw = math.sqrt(max(1.0, float((yt == 0).sum()) / max(1.0, float((yt == 1).sum()))))
        pws = [1.0, 1.0, 1.0]; pws[hi] = pw
        tws = [0.0, 0.0, 0.0]; tws[hi] = 1.0

        seed_all(42 + 10 * fold + 100 * hi)
        tr_ld = DataLoader(TriAcylV10_1Dataset(dev_df, d_cache, tr_idx, pos9_sc, with_labels=True),
                           batch_size=40, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_v10_1_all3, drop_last=True)
        model = BECANetModel(variant="F-A5", d=256, token_mask_p=0.06, dropout=0.22).to(dev_gpu)
        ema = ModelEMA(model, decay=0.988)
        lr_head = 1.7e-4
        opt = torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=0.025)
        scaler = torch.amp.GradScaler("cuda")
        epochs = 4
        st3 = st4 = None

        for ep in range(1, epochs + 1):
            model.train()
            for step, b in enumerate(tr_ld):
                prog = ((ep - 1) + (step + 1) / max(len(tr_ld), 1)) / epochs
                warm = min(1.0, ((ep - 1) * len(tr_ld) + step + 1) / max(len(tr_ld) * 0.6, 1.0))
                cos = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
                opt.param_groups[0]["lr"] = lr_head * warm * cos
                opt.zero_grad(set_to_none=True)
                yb = b["y"].to(dev_gpu)
                ym = torch.zeros_like(b["ymask"].to(dev_gpu))
                ym[:, hi] = b["ymask"][:, hi].to(dev_gpu)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg1 = _fwd(model, b, dev_gpu)
                    lg2 = _fwd(model, b, dev_gpu)
                    l1 = v9_multitask_loss(lg1, yb, ym, pws, tws, smooth=0.02, rank_w=0.18)
                    l2 = v9_multitask_loss(lg2, yb, ym, pws, tws, smooth=0.02, rank_w=0.18)
                    loss = 0.5 * (l1 + l2) + 0.12 * symmetric_kl_loss(lg1, lg2, mask=ym)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
                ema.update(model)
            if ep == epochs - 1:
                st3 = ema.state_dict_cpu()
            elif ep == epochs:
                st4 = ema.state_dict_cpu()

        st_use = _blend(st3, st4, 0.45, 0.55) if tname == "Kac" else _blend(st3, st4, 0.55, 0.45)
        _load_st(model, st_use)
        va_ld = DataLoader(TriAcylV10_1Dataset(dev_df, d_cache, va_idx, pos9_sc, False), batch_size=96, shuffle=False, collate_fn=collate_v10_1_all3)
        te_ld = DataLoader(TriAcylV10_1Dataset(te_df, t_cache, te_idx, pos9_sc, False), batch_size=96, shuffle=False, collate_fn=collate_v10_1_all3)
        oof_out[f"{tname}_idx"] = va_idx
        oof_out[f"{tname}_p"] = predict_v10_1(model, va_ld, dev_gpu)[:, hi].astype(np.float32)
        te_out[tname] = predict_v10_1(model, te_ld, dev_gpu)[:, hi].astype(np.float32)

        del model, opt, scaler, ema, st3, st4, st_use
        gc.collect(); torch.cuda.empty_cache()

    np.savez_compressed(fdir / "oof_probs.npz", **oof_out)
    np.savez_compressed(fdir / "test_probs.npz", **te_out)
    print(f"[F-A5 | Fold {fold}] COMPLETE in {(time.time()-t0)/60:.2f} min", flush=True)


def run_preflight():
    print("=== A6 FROZEN-3B COMPLETE ABLATION PREFLIGHT ===", flush=True)
    dev = torch.device("cuda")
    B = 4
    h = torch.randn((B, 61, 2560), dtype=torch.float16, device=dev)
    tm = torch.ones((B, 61), dtype=torch.float32, device=dev)
    aa = torch.randint(1, 21, (B, 61), device=dev)
    mk = torch.ones((B, 61), dtype=torch.bool, device=dev)
    ex = torch.randn((B, REL_CTX_DIM), dtype=torch.float32, device=dev)
    for var in ("Full", "F-A1", "F-A2", "F-A3", "F-A4", "F-A5"):
        m = BECANetModel(variant=var, d=256).to(dev)
        n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = m(h, tm, aa, mk, ex)
            lg.pow(2).mean().backward()
        assert torch.isfinite(lg).all() and lg.shape == (B, 3)
        print(f"  [OK] {var:4s} ({A6_LABELS[var]}): trainable_params={n_train:,}", flush=True)
        del m, lg
        gc.collect(); torch.cuda.empty_cache()
    print("=== PREFLIGHT PASSED 100% ===", flush=True)


def evaluate_variant(variant: str, args):
    dev_df, te_df = _load_all3_dfs(args.data)
    folds = dev_df["Fold"].to_numpy(int)
    vdir = args.work / f"var_{variant}"

    oof_p = {t: np.zeros(len(dev_df), dtype=np.float64) for t in TASKS}
    te_p = {t: None for t in TASKS}
    attn_acc = {t: None for t in TASKS} if variant == "Full" else None

    for fold in range(1, 6):
        zo = np.load(vdir / f"fold_{fold}" / "oof_probs.npz")
        zt = np.load(vdir / f"fold_{fold}" / "test_probs.npz")
        za = np.load(vdir / f"fold_{fold}" / "test_attns.npz") if variant == "Full" else None
        for t in TASKS:
            oof_p[t][zo[f"{t}_idx"]] = zo[f"{t}_p"]
            pt = zt[t].astype(np.float64)
            te_p[t] = pt / 5.0 if te_p[t] is None else te_p[t] + pt / 5.0
            if za is not None:
                at = za[t].astype(np.float64)
                attn_acc[t] = at / 5.0 if attn_acc[t] is None else attn_acc[t] + at / 5.0

    rows_oof, rows_fixed = [], []
    t3_oof = t3_fixed = None
    save_probs = {}
    attn_profiles = {}

    for tname in TASKS:
        m_d = (dev_df[f"{tname}_Label"].to_numpy(int) != -1)
        y_d = dev_df.loc[m_d, f"{tname}_Label"].to_numpy(int)
        p_d_raw = oof_p[tname][m_d]
        p_t_raw = te_p[tname]

        p_d_cal, p_t_cal, ab = nested_platt_calibrate(y_d, folds[m_d], p_d_raw, p_t_raw)
        pol_cal = select_task_threshold(y_d, p_d_cal, task_name=tname)
        pol_raw = select_task_threshold(y_d, p_d_raw, task_name=tname)
        om_cal = eval_binary(y_d, p_d_cal, pol_cal["threshold"])
        om_raw = eval_binary(y_d, p_d_raw, pol_raw["threshold"])
        use_cal = (om_cal["MCC"] >= om_raw["MCC"])
        p_d, p_t, thr, mode_str = (
            (p_d_cal, p_t_cal, float(pol_cal["threshold"]), f"platt({ab[0]:.2f},{ab[1]:.2f})")
            if use_cal else
            (p_d_raw, p_t_raw, float(pol_raw["threshold"]), "raw")
        )

        m_t = (te_df["Task"].to_numpy() == tname)
        y_t = te_df.loc[m_t, f"{tname}_Label"].to_numpy(int)
        om = eval_binary(y_d, p_d, thr)
        tm = eval_binary(y_t, p_t, thr)
        tm_f = eval_binary(y_t, p_t_raw, FIXED_THRESHOLD)

        save_probs[f"{tname}_oof_sel"] = p_t.astype(np.float64)
        save_probs[f"{tname}_raw"] = p_t_raw.astype(np.float64)

        rows_oof.append({
            "Variant": variant, "Model": A6_LABELS[variant], "Task": tname, "Calib": mode_str, "Threshold": round(thr, 4),
            "ACC": tm["ACC"], "MCC": tm["MCC"], "AUROC": tm["AUROC"], "AUPRC": tm["AUPRC"],
            "F1": tm["F1"], "TP": tm["TP"], "FP": tm["FP"], "TN": tm["TN"], "FN": tm["FN"],
            "OOF_MCC": om["MCC"], "OOF_AUROC": om["AUROC"],
        })
        rows_fixed.append({
            "Variant": variant, "Model": A6_LABELS[variant], "Task": tname, "Threshold": FIXED_THRESHOLD,
            "ACC": tm_f["ACC"], "MCC": tm_f["MCC"], "AUROC": tm_f["AUROC"], "AUPRC": tm_f["AUPRC"],
            "F1": tm_f["F1"], "TP": tm_f["TP"], "FP": tm_f["FP"], "TN": tm_f["TN"], "FN": tm_f["FN"],
        })
        print(f"  [{variant:4s} | {tname:5s} @OOF={thr:.4f} ({mode_str})] ACC={tm['ACC']:.4f} MCC={tm['MCC']:.4f} AUROC={tm['AUROC']:.4f} AUPRC={tm['AUPRC']:.4f} | @0.50 MCC={tm_f['MCC']:.4f}", flush=True)

        if attn_acc is not None:
            attn_profiles[tname] = {
                "pos_mean_61": [round(float(x), 6) for x in attn_acc[tname][y_t == 1].mean(axis=0)],
                "neg_mean_61": [round(float(x), 6) for x in attn_acc[tname][y_t == 0].mean(axis=0)],
            }

        if tname == "Ksucc":
            _, t3o = run_table3_ksucc_repeats(y_t, p_t, thr, n_repeats=100, seed=42)
            t3_oof = {
                "Variant": variant, "Model": A6_LABELS[variant], "Mode": "OOF", "Threshold": round(thr, 4),
                "ACC_mean": t3o["ACC_mean"], "ACC_sd": t3o["ACC_sd"],
                "MCC_mean": t3o["MCC_mean"], "MCC_sd": t3o["MCC_sd"],
                "AUROC_mean": t3o["AUROC_mean"], "AUROC_sd": t3o["AUROC_sd"],
                "AUPRC_mean": t3o["AUPRC_mean"], "AUPRC_sd": t3o["AUPRC_sd"],
            }
            _, t3f = run_table3_ksucc_repeats(y_t, p_t_raw, FIXED_THRESHOLD, n_repeats=100, seed=42)
            t3_fixed = {
                "Variant": variant, "Model": A6_LABELS[variant], "Mode": "Fixed050", "Threshold": FIXED_THRESHOLD,
                "ACC_mean": t3f["ACC_mean"], "ACC_sd": t3f["ACC_sd"],
                "MCC_mean": t3f["MCC_mean"], "MCC_sd": t3f["MCC_sd"],
                "AUROC_mean": t3f["AUROC_mean"], "AUROC_sd": t3f["AUROC_sd"],
                "AUPRC_mean": t3f["AUPRC_mean"], "AUPRC_sd": t3f["AUPRC_sd"],
            }

    df_o = pd.DataFrame(rows_oof)
    df_f = pd.DataFrame(rows_fixed)
    summary = {
        "Variant": variant, "Model": A6_LABELS[variant],
        "OOF_Macro_ACC": float(df_o["ACC"].mean()), "OOF_Macro_MCC": float(df_o["MCC"].mean()),
        "OOF_Macro_AUROC": float(df_o["AUROC"].mean()), "OOF_Macro_AUPRC": float(df_o["AUPRC"].mean()),
        "Fixed050_Macro_ACC": float(df_f["ACC"].mean()), "Fixed050_Macro_MCC": float(df_f["MCC"].mean()),
        "table2_oof": rows_oof, "table2_fixed050": rows_fixed,
        "table3_oof": t3_oof, "table3_fixed050": t3_fixed,
    }
    for base in (vdir, args.work.parent):
        (base / f"a6_abl_{variant}_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(base / f"a6_abl_{variant}_test_probs.npz", **save_probs)
        if attn_profiles:
            (base / "a6_full_attention_profiles.json").write_text(json.dumps(attn_profiles, indent=2), encoding="utf-8")
    return summary


def run_all(args):
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    script_path = str(Path(__file__).resolve())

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

    run_preflight()

    full_cache = args.cache / "full_3b"
    win_cache = args.cache / "winonly_3b"

    print("\n=== PHASE 1A: Window-Only Frozen ESM-2 3B Cache (for F-A1) ===", flush=True)
    bc_w = [sys.executable, script_path, "--work", str(args.work), "--data", str(args.data), "--cache", str(win_cache), "--esm3b", str(args.esm3b)]
    run_pair(bc_w + ["--stage", "cache_win", "--split", "dev"], bc_w + ["--stage", "cache_win", "--split", "test"])

    print("\n=== PHASE 1B: Full-Protein Frozen ESM-2 3B Cache (Shared by Full + F-A2..F-A5) ===", flush=True)
    bc_f = [sys.executable, script_path, "--work", str(args.work), "--data", str(args.data), "--cache", str(full_cache), "--esm3b", str(args.esm3b)]
    run_pair(bc_f + ["--stage", "cache_full", "--split", "dev"], bc_f + ["--stage", "cache_full", "--split", "test"])

    print("\n=== PHASE 2: ALL 6 FROZEN-3B VARIANTS (Full + F-A1..F-A5, ~5 min each!) ===", flush=True)
    all_oof, all_fix, all_t3, all_macro = [], [], [], []
    for var in ("Full", "F-A1", "F-A2", "F-A3", "F-A4", "F-A5"):
        print(f"\n--- Running {var}: {A6_LABELS[var]} ---", flush=True)
        cdir = win_cache if var == "F-A1" else full_cache
        bc = [sys.executable, script_path, "--work", str(args.work), "--data", str(args.data), "--cache", str(cdir), "--esm3b", str(args.esm3b)]
        run_pair(bc + ["--stage", "folds", "--variant", var, "--fold-list", "1,3,5"],
                 bc + ["--stage", "folds", "--variant", var, "--fold-list", "2,4"])
        summ = evaluate_variant(var, args)
        all_oof.extend(summ["table2_oof"])
        all_fix.extend(summ["table2_fixed050"])
        all_t3.extend([summ["table3_oof"], summ["table3_fixed050"]])
        all_macro.append({k: summ[k] for k in ("Variant", "Model", "OOF_Macro_ACC", "OOF_Macro_MCC", "OOF_Macro_AUROC", "OOF_Macro_AUPRC", "Fixed050_Macro_ACC", "Fixed050_Macro_MCC")})

        for base in (args.work, args.work.parent):
            pd.DataFrame(all_oof).to_csv(base / "a6_ablation_table2_oof.csv", index=False)
            pd.DataFrame(all_fix).to_csv(base / "a6_ablation_table2_fixed050.csv", index=False)
            pd.DataFrame(all_t3).to_csv(base / "a6_ablation_table3.csv", index=False)
            pd.DataFrame(all_macro).to_csv(base / "a6_ablation_macro.csv", index=False)

    print(f"\n=== COMPLETE A6 FROZEN-3B FULL + F-A1..F-A5 ABLATION SUITE DONE in {(time.time()-t0)/60:.2f} min ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "cache_full", "cache_win", "folds"), default="all")
    ap.add_argument("--variant", type=str, default="Full")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--fold-list", type=str, default="")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--esm3b", type=Path, required=True)
    args = ap.parse_args()

    if args.stage == "cache_full":
        dev_df, te_df = _load_all3_dfs(args.data)
        df = te_df if args.split == "test" else dev_df
        uni = json.loads((args.data / "uniprot_full_seqs.json").read_text(encoding="utf-8"))
        build_all3_3b_cache(df, uni, str(args.esm3b), args.cache, args.split)
        preapply_frozen_top4(args.cache, args.split, str(args.esm3b))
    elif args.stage == "cache_win":
        dev_df, te_df = _load_all3_dfs(args.data)
        df = te_df if args.split == "test" else dev_df
        build_window_only_3b_cache(df, str(args.esm3b), args.cache, args.split)
        preapply_frozen_top4(args.cache, args.split, str(args.esm3b))
    elif args.stage == "folds":
        for fk in [int(x.strip()) for x in args.fold_list.split(",") if x.strip()]:
            if args.variant == "F-A5":
                _train_frozen_a5_single_fold(fk, args, args.cache)
            else:
                _train_frozen_mtl_fold(args.variant, fk, args, args.cache)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
