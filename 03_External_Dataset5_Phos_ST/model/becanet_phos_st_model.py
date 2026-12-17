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
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, EsmModel

from losses_and_ema import ModelEMA, v9_multitask_loss, symmetric_kl_loss
from becanet_modules import (
    AA_TO_ID, seed_all, BioCSRE, MotifGradientBlock, CenterAttentionTaskHead,
)

WIN = 33
HALF = WIN // 2
FIXED_THR = 0.50


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.50) -> dict:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    sn = tp / max(1, tp + fn)
    sp = tn / max(1, tn + fp)
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = 0.0 if denom == 0 else (tp * tn - fp * fn) / denom
    prec = 0.0 if (tp + fp) == 0 else tp / (tp + fp)
    f1 = 0.0 if (prec + sn) == 0 else 2.0 * prec * sn / (prec + sn)
    auc = float(roc_auc_score(y_true, y_prob))
    ap = float(average_precision_score(y_true, y_prob))
    return {
        "SN": float(sn), "SP": float(sp), "ACC": float(acc), "MCC": float(mcc),
        "AUROC": auc, "AUPRC": ap, "F1": float(f1),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


@torch.no_grad()
def encode_split(raw_json: Path, split: str, esm3b_dir: str, cache_dir: Path, bs: int = 64):
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_p = cache_dir / f"{split}_h33.npy"
    if out_p.is_file():
        return
    t0 = time.time()
    raw = json.loads(raw_json.read_text(encoding="utf-8"))
    seqs = [r[0] for r in raw[split]]
    N = len(seqs)
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(esm3b_dir), local_files_only=True)
    mod = EsmModel.from_pretrained(
        str(esm3b_dir), add_pooling_layer=False, torch_dtype=torch.float16, local_files_only=True,
    ).to(dev).eval()

    mm = np.lib.format.open_memmap(out_p, mode="w+", dtype=np.float16, shape=(N, WIN, 2560))
    for st in range(0, N, bs):
        batch = seqs[st:st + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
        inp = enc["input_ids"].to(dev); am = enc["attention_mask"].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = mod(input_ids=inp, attention_mask=am, output_hidden_states=False, output_attentions=False)
        mm[st:st + len(batch)] = out.last_hidden_state[:, 1:WIN + 1, :].detach().cpu().numpy().astype(np.float16)
        del out, inp, am
    mm.flush()
    del mod, tok, mm
    gc.collect(); torch.cuda.empty_cache()
    print(f"[ESM-2 3B | {split}] Encoded N={N} 33-aa windows in {(time.time()-t0):.1f}s", flush=True)


class BECANetPhosST(nn.Module):

    def __init__(self, d: int = 256, token_mask_p: float = 0.06, dropout: float = 0.22):
        super().__init__()
        self.token_mask_p = token_mask_p
        self.proj_esm = nn.Sequential(nn.LayerNorm(2560), nn.Dropout(0.15), nn.Linear(2560, d), nn.GELU())
        self.csre = BioCSRE(d)
        self.fuse_gate = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.Sigmoid())
        self.fuse_proj = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        self.blocks = nn.ModuleList([MotifGradientBlock(d, heads=8, dropout=dropout) for _ in range(2)])
        self.head = CenterAttentionTaskHead(d, extra_ctx_dim=0, dropout=0.25)

    def forward(self, h61, aa61, mask61, return_attn: bool = False):
        main_61 = h61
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
            lg, w = self.head(x, mask61, extra_ctx=None, return_attn=True)
            return lg, w
        return self.head(x, mask61, extra_ctx=None)


class PhosWin33Dataset(Dataset):
    def __init__(self, seqs, labels, h33_mm, indices):
        self.seqs = seqs
        self.labels = labels
        self.h33 = h33_mm
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        gi = int(self.indices[pos])
        seq = self.seqs[gi]
        h61 = np.zeros((61, 2560), dtype=np.float16)
        aa61 = np.zeros(61, dtype=np.int64)
        mask61 = np.zeros(61, dtype=bool)
        off0 = 30 - HALF
        h61[off0:off0 + WIN] = np.asarray(self.h33[gi], dtype=np.float16)
        mask61[off0:off0 + WIN] = True
        for i, ch in enumerate(seq):
            aa61[off0 + i] = AA_TO_ID.get(ch.upper(), 21)
        return {
            "h61": torch.from_numpy(h61),
            "aa61": torch.from_numpy(aa61),
            "mask61": torch.from_numpy(mask61),
            "y": torch.tensor([float(self.labels[gi])], dtype=torch.float32),
            "ymask": torch.tensor([1.0], dtype=torch.float32),
        }


@torch.no_grad()
def predict_phos(model, loader, dev, collect_attn: bool = False):
    model.eval()
    ps, ats = [], []
    for b in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if collect_attn:
                lg, w = model(b["h61"].to(dev), b["aa61"].to(dev), b["mask61"].to(dev), return_attn=True)
                ats.append(w.float().cpu().numpy())
            else:
                lg = model(b["h61"].to(dev), b["aa61"].to(dev), b["mask61"].to(dev))
        ps.append(torch.sigmoid(lg.float()).squeeze(-1).cpu().numpy())
    p_all = np.concatenate(ps, axis=0)
    if collect_attn:
        return p_all, np.concatenate(ats, axis=0)
    return p_all


def train_fold(fold: int, args):
    t0 = time.time()
    fdir = args.work / f"fold_{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "test_probs.npz").is_file() and (fdir / "oof_probs.npz").is_file():
        return

    raw = json.loads(args.raw_json.read_text(encoding="utf-8"))
    tr_seqs = [r[0] for r in raw["train"]]
    tr_y = np.array([int(r[1]) for r in raw["train"]], dtype=int)
    te_seqs = [r[0] for r in raw["test"]]
    te_y = np.array([int(r[1]) for r in raw["test"]], dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(tr_seqs, tr_y))
    tr_idx, va_idx = splits[fold - 1]

    tr_mm = np.load(args.cache / "train_h33.npy", mmap_mode="r")
    te_mm = np.load(args.cache / "test_h33.npy", mmap_mode="r")

    tr_ld = DataLoader(PhosWin33Dataset(tr_seqs, tr_y, tr_mm, tr_idx),
                       batch_size=32, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(PhosWin33Dataset(tr_seqs, tr_y, tr_mm, va_idx),
                       batch_size=96, shuffle=False, num_workers=0, pin_memory=True)
    te_ld = DataLoader(PhosWin33Dataset(te_seqs, te_y, te_mm, np.arange(len(te_seqs))),
                       batch_size=96, shuffle=False, num_workers=0, pin_memory=True)

    dev = torch.device("cuda")
    seed_all(42 + 10 * fold)
    model = BECANetPhosST(d=256, token_mask_p=0.06, dropout=0.22).to(dev)
    ema = ModelEMA(model, decay=0.988)
    lr_head = 1.7e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=0.025)
    scaler = torch.amp.GradScaler("cuda")
    epochs = 8

    best_score = -1e9
    best_st = None
    best_va_p = None
    best_ep = 1

    for ep in range(1, epochs + 1):
        model.train()
        for step, b in enumerate(tr_ld):
            prog = ((ep - 1) + (step + 1) / max(len(tr_ld), 1)) / epochs
            warm = min(1.0, ((ep - 1) * len(tr_ld) + step + 1) / max(len(tr_ld) * 0.6, 1.0))
            cos = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = lr_head * warm * cos
            opt.zero_grad(set_to_none=True)
            yb = b["y"].to(dev); ym = b["ymask"].to(dev)
            h61 = b["h61"].to(dev); aa61 = b["aa61"].to(dev); m61 = b["mask61"].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg1 = model(h61, aa61, m61)
                lg2 = model(h61, aa61, m61)
                l1 = v9_multitask_loss(lg1, yb, ym, [1.0], [1.0], smooth=0.02, rank_w=0.18)
                l2 = v9_multitask_loss(lg2, yb, ym, [1.0], [1.0], smooth=0.02, rank_w=0.18)
                loss = 0.5 * (l1 + l2) + 0.12 * symmetric_kl_loss(lg1, lg2, mask=ym)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            ema.update(model)

        if ep >= 2:
            cur_st = ema.state_dict_cpu()
            tmp_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(cur_st, strict=False)
            va_p = predict_phos(model, va_ld, dev)
            vm = compute_metrics(tr_y[va_idx], va_p, thr=FIXED_THR)
            score = vm["MCC"] + 0.5 * vm["AUROC"]
            if score > best_score:
                best_score = score
                best_st = cur_st
                best_va_p = va_p
                best_ep = ep
            model.load_state_dict(tmp_st, strict=True)

    model.load_state_dict(best_st, strict=False)
    te_p, te_attn = predict_phos(model, te_ld, dev, collect_attn=True)
    np.savez_compressed(fdir / "oof_probs.npz", idx=va_idx, p=best_va_p.astype(np.float32), best_ep=best_ep)
    np.savez_compressed(fdir / "test_probs.npz", p=te_p.astype(np.float32), attn33=te_attn[:, 14:47].astype(np.float16))
    vm_b = compute_metrics(tr_y[va_idx], best_va_p, thr=FIXED_THR)
    print(f"[Phos S/T | Fold {fold} | ep={best_ep}] Val ACC={vm_b['ACC']:.4f} MCC={vm_b['MCC']:.4f} "
          f"AUROC={vm_b['AUROC']:.4f} AUPRC={vm_b['AUPRC']:.4f} ({(time.time()-t0)/60:.2f}m)", flush=True)
    del model, opt, scaler, ema, best_st
    gc.collect(); torch.cuda.empty_cache()


def evaluate_all(args):
    raw = json.loads(args.raw_json.read_text(encoding="utf-8"))
    tr_seqs = [r[0] for r in raw["train"]]
    tr_y = np.array([int(r[1]) for r in raw["train"]], dtype=int)
    te_seqs = [r[0] for r in raw["test"]]
    te_y = np.array([int(r[1]) for r in raw["test"]], dtype=int)
    te_ctr = np.array([s[HALF] for s in te_seqs])

    oof_p = np.zeros(len(tr_y), dtype=np.float64)
    te_p_sum = np.zeros(len(te_y), dtype=np.float64)
    attn_sum = None
    fold_rows = []
    for fk in range(1, 6):
        zo = np.load(args.work / f"fold_{fk}" / "oof_probs.npz")
        zt = np.load(args.work / f"fold_{fk}" / "test_probs.npz")
        oof_p[zo["idx"]] = zo["p"]
        te_p_sum += zt["p"].astype(np.float64) / 5.0
        a33 = zt["attn33"].astype(np.float64)
        attn_sum = a33 / 5.0 if attn_sum is None else attn_sum + a33 / 5.0
        fm = compute_metrics(tr_y[zo["idx"]], zo["p"], thr=FIXED_THR)
        fold_rows.append({"Fold": fk, **fm})

    m_oof = compute_metrics(tr_y, oof_p, thr=FIXED_THR)
    m_te = compute_metrics(te_y, te_p_sum, thr=FIXED_THR)
    m_s = compute_metrics(te_y[te_ctr == "S"], te_p_sum[te_ctr == "S"], thr=FIXED_THR)
    m_t = compute_metrics(te_y[te_ctr == "T"], te_p_sum[te_ctr == "T"], thr=FIXED_THR)

    summary = {
        "5Fold_OOF_CV": m_oof,
        "Independent_Test_ST_All (N=2158)": m_te,
        "Independent_Test_Serine_Only (N=1948)": m_s,
        "Independent_Test_Threonine_Only (N=210)": m_t,
    }
    attn_prof = {
        "pos_mean_33": [round(float(x), 6) for x in attn_sum[te_y == 1].mean(axis=0)],
        "neg_mean_33": [round(float(x), 6) for x in attn_sum[te_y == 0].mean(axis=0)],
    }
    print("\n=== FINAL S/T PHOSPHORYLATION SUMMARY (Fixed tau=0.50) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    df_out = pd.DataFrame([
        {"Split": "5Fold_OOF_CV (8,616)", **m_oof},
        {"Split": "Independent_Test_ST (2,158)", **m_te},
        {"Split": "Independent_Test_S (1,948)", **m_s},
        {"Split": "Independent_Test_T (210)", **m_t},
    ])
    for base in (args.work, args.work.parent):
        df_out.to_csv(base / "phos_st_results.csv", index=False)
        pd.DataFrame(fold_rows).to_csv(base / "phos_st_folds.csv", index=False)
        (base / "phos_st_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (base / "phos_st_attention_33.json").write_text(json.dumps(attn_prof, indent=2), encoding="utf-8")
        np.savez_compressed(base / "phos_st_probs.npz", y_tr=tr_y, oof_p=oof_p.astype(np.float32),
                            y_te=te_y, te_p=te_p_sum.astype(np.float32))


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

    bc = [sys.executable, script_path, "--raw-json", str(args.raw_json),
          "--esm3b", str(args.esm3b), "--work", str(args.work), "--cache", str(args.cache)]
    print("=== PHASE 1: Dual-GPU Frozen ESM-2 3B Encoding (Train 8,616 + Test 2,158) ===", flush=True)
    run_pair(bc + ["--stage", "cache", "--split", "train"], bc + ["--stage", "cache", "--split", "test"])

    print("\n=== PHASE 2: Dual-GPU 5-Fold Stratified CV Training (Fixed tau=0.50) ===", flush=True)
    run_pair(bc + ["--stage", "folds", "--fold-list", "1,3,5"], bc + ["--stage", "folds", "--fold-list", "2,4"])

    print("\n=== PHASE 3: Final Independent Test Evaluation ===", flush=True)
    evaluate_all(args)
    print(f"\n=== S/T PHOSPHORYLATION BENCHMARK COMPLETE in {(time.time()-t0)/60:.2f} min ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "cache", "folds", "eval"), default="all")
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--fold-list", type=str, default="")
    ap.add_argument("--raw-json", type=Path, required=True)
    ap.add_argument("--esm3b", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()

    if args.stage == "cache":
        encode_split(args.raw_json, args.split, str(args.esm3b), args.cache)
    elif args.stage == "folds":
        for fk in [int(x.strip()) for x in args.fold_list.split(",") if x.strip()]:
            train_fold(fk, args)
    elif args.stage == "eval":
        evaluate_all(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
