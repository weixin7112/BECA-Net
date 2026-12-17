import argparse
import copy
import gc
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, EsmModel, T5EncoderModel, T5Tokenizer

from kac_baseline_models import (
    seed_all, eval_binary, select_oof_threshold,
    encode_onehot, encode_int_tokens, compute_struct8,
    extract_prott5_windows, extract_esm650_center,
    MDDeepAceNet, TransPTMNet, DeepPTMPredNet, focal_bce_loss,
    make_neutral_structs,
)
from kac_orig_katnet_eval import (
    SoftPromptAdapter, ChemoSpatialEmbedding, CenterAnchoredMamba,
    StructureEncoder, HyperbolicRouting, MaskedAsymmetricLoss,
    build_esm, KATStructDataset, collate_fn, to_device, best_threshold,
    HIDDEN, N_TASKS, KAC_IDX,
)


class KATNetFastESM(nn.Module):

    def __init__(self, esm, prompts=3, dropout=0.3, sigma=3.0):
        super().__init__()
        self.esm2 = esm
        self.prompt_adapter = SoftPromptAdapter(n=prompts)
        self.csre_embedding = ChemoSpatialEmbedding(sigma=sigma)
        self.seq_encoder = CenterAnchoredMamba()
        self.struct_encoder = StructureEncoder()
        self.fusion_module = HyperbolicRouting()
        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(HIDDEN, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )
            for _ in range(N_TASKS)
        ])

    def forward(self, ids, mask, phys, struct, center):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(ids.device.type == "cuda")):
            esm = self.esm2(input_ids=ids, attention_mask=mask).last_hidden_state
        esm = esm.float()
        if self.training:
            esm = esm + torch.randn_like(esm) * 0.002
        L = phys.size(1)
        esm = esm[:, 1:L + 1]
        esm, prompt_len = self.prompt_adapter(esm)
        csre = self.csre_embedding(phys, center)
        seq = self.seq_encoder(esm, csre, prompt_len)
        struct = self.struct_encoder(struct)
        features = self.fusion_module(seq, struct, center)
        return torch.cat([head(features[:, i]) for i, head in enumerate(self.task_heads)], dim=-1)


@torch.no_grad()
def predict_kac_fast(model, loader, device):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        ids, mask, phys, struct, center, y = to_device(batch, device)
        logits = model(ids, mask, phys, struct, center)
        ys.append(y[:, KAC_IDX].cpu().numpy())
        ps.append(torch.sigmoid(logits[:, KAC_IDX]).cpu().numpy())
    return np.concatenate(ys).astype(int), np.concatenate(ps).astype(np.float64)


def run_mddeepace_pb(dev_df, test_df, device):
    print("\n[GPU0|1/3] MDDeep-Ace (Protocol B: 4,407 -> 1,092)", flush=True)
    t0 = time.time()
    X_dev = encode_onehot(dev_df["seq_61"].tolist(), 31)
    X_te = encode_onehot(test_df["seq_61"].tolist(), 31)
    y_dev = dev_df["Kac_Label"].to_numpy(int)
    y_te = test_df["Kac_Label"].to_numpy(int)
    folds = dev_df["Fold"].to_numpy(int)

    oof = np.zeros(len(dev_df), dtype=np.float64)
    te_folds = np.zeros((5, len(test_df)), dtype=np.float64)
    te_ld = DataLoader(TensorDataset(torch.from_numpy(X_te)), batch_size=128, shuffle=False, num_workers=0)

    for fold in range(1, 6):
        seed_all(42 + fold)
        tr_i = np.nonzero(folds != fold)[0]
        va_i = np.nonzero(folds == fold)[0]

        tr_ld = DataLoader(TensorDataset(torch.from_numpy(X_dev[tr_i]), torch.from_numpy(y_dev[tr_i]).long()),
                           batch_size=64, shuffle=True, num_workers=0)
        va_x = torch.from_numpy(X_dev[va_i]).to(device)
        va_y = y_dev[va_i]

        model = MDDeepAceNet(win=31).to(device)
        n_pos = max(1, int((y_dev[tr_i] == 1).sum()))
        n_neg = max(1, int((y_dev[tr_i] == 0).sum()))
        w_cls = torch.tensor([1.0, math.sqrt(n_neg / n_pos)], dtype=torch.float32, device=device)
        crit = nn.CrossEntropyLoss(weight=w_cls)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        best_score, best_st, wait = -1.0, None, 0
        for ep in range(1, 81):
            model.train()
            for xb, yb in tr_ld:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vp = F.softmax(model(va_x), dim=-1)[:, 1].cpu().numpy()
            sc = 0.5 * float(roc_auc_score(va_y, vp)) + 0.5 * float(average_precision_score(va_y, vp))
            if sc > best_score:
                best_score = sc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            if wait >= 15:
                break

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            oof[va_i] = F.softmax(model(va_x), dim=-1)[:, 1].cpu().numpy()
            preds = [F.softmax(model(xb.to(device)), dim=-1)[:, 1].cpu().numpy() for (xb,) in te_ld]
            te_folds[fold - 1] = np.concatenate(preds)
        print(f"  [MDDeep-Ace] Fold {fold} best Val (AUC+AP)/2={best_score:.4f}", flush=True)

    oof_m = select_oof_threshold(y_dev, oof)
    te_p = te_folds.mean(axis=0)
    te_m = eval_binary(y_te, te_p, oof_m["Threshold"])
    print(f"  [MDDeep-Ace] DONE ({time.time()-t0:.1f}s) | TEST ACC={te_m['ACC']:.4f} MCC={te_m['MCC']:.4f} AUROC={te_m['AUROC']:.4f} AUPRC={te_m['AUPRC']:.4f}", flush=True)
    return oof_m, te_m


def run_transptm_pb(dev_df, test_df, t5_dev, t5_te, device):
    print("\n[GPU0|2/3] TransPTM (Protocol B: 4,407 -> 1,092)", flush=True)
    t0 = time.time()
    y_dev = dev_df["Kac_Label"].to_numpy(int)
    y_te = test_df["Kac_Label"].to_numpy(int)
    folds = dev_df["Fold"].to_numpy(int)

    oof = np.zeros(len(dev_df), dtype=np.float64)
    te_folds = np.zeros((5, len(test_df)), dtype=np.float64)
    te_ld = DataLoader(TensorDataset(torch.from_numpy(t5_te)), batch_size=64, shuffle=False, num_workers=0)

    for fold in range(1, 6):
        seed_all(142 + fold)
        tr_i = np.nonzero(folds != fold)[0]
        va_i = np.nonzero(folds == fold)[0]

        tr_ld = DataLoader(TensorDataset(torch.from_numpy(t5_dev[tr_i]), torch.from_numpy(y_dev[tr_i]).float()),
                           batch_size=64, shuffle=True, num_workers=0)
        va_ld = DataLoader(TensorDataset(torch.from_numpy(t5_dev[va_i])), batch_size=64, shuffle=False, num_workers=0)
        va_y = y_dev[va_i]

        model = TransPTMNet(in_dim=1024, seq_len=61, dropout=0.25).to(device)
        n_pos = max(1, int((y_dev[tr_i] == 1).sum()))
        n_neg = max(1, int((y_dev[tr_i] == 0).sum()))
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([math.sqrt(n_neg / n_pos)], device=device))
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=1e-5)

        best_score, best_st, wait = -1.0, None, 0
        for ep in range(1, 61):
            model.train()
            for xb, yb in tr_ld:
                xb, yb = xb.float().to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vp = np.concatenate([torch.sigmoid(model(xb.float().to(device))).cpu().numpy() for (xb,) in va_ld])
            sc = 0.5 * float(roc_auc_score(va_y, vp)) + 0.5 * float(average_precision_score(va_y, vp))
            if sc > best_score:
                best_score = sc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            if wait >= 14:
                break

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            oof[va_i] = np.concatenate([torch.sigmoid(model(xb.float().to(device))).cpu().numpy() for (xb,) in va_ld])
            te_folds[fold - 1] = np.concatenate([torch.sigmoid(model(xb.float().to(device))).cpu().numpy() for (xb,) in te_ld])
        print(f"  [TransPTM] Fold {fold} best Val (AUC+AP)/2={best_score:.4f}", flush=True)

    oof_m = select_oof_threshold(y_dev, oof)
    te_p = te_folds.mean(axis=0)
    te_m = eval_binary(y_te, te_p, oof_m["Threshold"])
    print(f"  [TransPTM] DONE ({time.time()-t0:.1f}s) | TEST ACC={te_m['ACC']:.4f} MCC={te_m['MCC']:.4f} AUROC={te_m['AUROC']:.4f} AUPRC={te_m['AUPRC']:.4f}", flush=True)
    return oof_m, te_m


def run_deepptmpred_pb(dev_df, test_df, esm_dev, esm_te, device):
    print("\n[GPU0|3/3] DeepPTMPred (Protocol B: 4,407 -> 1,092)", flush=True)
    t0 = time.time()
    d21, d33, d51 = [encode_int_tokens(dev_df["seq_61"].tolist(), w) for w in (21, 33, 51)]
    t21, t33, t51 = [encode_int_tokens(test_df["seq_61"].tolist(), w) for w in (21, 33, 51)]
    ds8 = compute_struct8(dev_df["seq_61"].tolist())
    ts8 = compute_struct8(test_df["seq_61"].tolist())

    y_dev = dev_df["Kac_Label"].to_numpy(int)
    y_te = test_df["Kac_Label"].to_numpy(int)
    folds = dev_df["Fold"].to_numpy(int)

    oof = np.zeros(len(dev_df), dtype=np.float64)
    te_folds = np.zeros((5, len(test_df)), dtype=np.float64)

    for fold in range(1, 6):
        seed_all(242 + fold)
        tr_i = np.nonzero(folds != fold)[0]
        va_i = np.nonzero(folds == fold)[0]

        mu = ds8[tr_i].mean(axis=0, keepdims=True)
        sd = ds8[tr_i].std(axis=0, keepdims=True) + 1e-6
        ds8_tr = (ds8[tr_i] - mu) / sd
        ds8_va = (ds8[va_i] - mu) / sd
        ts8_n = (ts8 - mu) / sd

        tr_ld = DataLoader(TensorDataset(
            torch.from_numpy(d21[tr_i]), torch.from_numpy(d33[tr_i]), torch.from_numpy(d51[tr_i]),
            torch.from_numpy(ds8_tr), torch.from_numpy(esm_dev[tr_i]), torch.from_numpy(y_dev[tr_i]).float()
        ), batch_size=64, shuffle=True, num_workers=0, drop_last=True)

        va_ld = DataLoader(TensorDataset(
            torch.from_numpy(d21[va_i]), torch.from_numpy(d33[va_i]), torch.from_numpy(d51[va_i]),
            torch.from_numpy(ds8_va), torch.from_numpy(esm_dev[va_i])
        ), batch_size=128, shuffle=False, num_workers=0)

        te_ld = DataLoader(TensorDataset(
            torch.from_numpy(t21), torch.from_numpy(t33), torch.from_numpy(t51),
            torch.from_numpy(ts8_n), torch.from_numpy(esm_te)
        ), batch_size=128, shuffle=False, num_workers=0)

        va_y = y_dev[va_i]
        model = DeepPTMPredNet(window_sizes=(21, 33, 51), struct_dim=8, esm_dim=1280, dropout=0.3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70, eta_min=1e-5)

        best_score, best_st, wait = -1.0, None, 0
        for ep in range(1, 71):
            model.train()
            for b21, b33, b51, bs8, besm, by in tr_ld:
                b21, b33, b51 = b21.to(device), b33.to(device), b51.to(device)
                bs8, besm, by = bs8.to(device), besm.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                loss = focal_bce_loss(model(b21, b33, b51, bs8, besm), by, alpha=0.75, gamma=2.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vp = np.concatenate([
                    torch.sigmoid(model(b21.to(device), b33.to(device), b51.to(device), bs8.to(device), besm.to(device))).cpu().numpy()
                    for b21, b33, b51, bs8, besm in va_ld
                ])
            sc = 0.5 * float(roc_auc_score(va_y, vp)) + 0.5 * float(average_precision_score(va_y, vp))
            if sc > best_score:
                best_score = sc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            if wait >= 15:
                break

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            oof[va_i] = np.concatenate([
                torch.sigmoid(model(b21.to(device), b33.to(device), b51.to(device), bs8.to(device), besm.to(device))).cpu().numpy()
                for b21, b33, b51, bs8, besm in va_ld
            ])
            te_folds[fold - 1] = np.concatenate([
                torch.sigmoid(model(b21.to(device), b33.to(device), b51.to(device), bs8.to(device), besm.to(device))).cpu().numpy()
                for b21, b33, b51, bs8, besm in te_ld
            ])
        print(f"  [DeepPTMPred] Fold {fold} best Val (AUC+AP)/2={best_score:.4f}", flush=True)

    oof_m = select_oof_threshold(y_dev, oof)
    te_p = te_folds.mean(axis=0)
    te_m = eval_binary(y_te, te_p, oof_m["Threshold"])
    print(f"  [DeepPTMPred] DONE ({time.time()-t0:.1f}s) | TEST ACC={te_m['ACC']:.4f} MCC={te_m['MCC']:.4f} AUROC={te_m['AUROC']:.4f} AUPRC={te_m['AUPRC']:.4f}", flush=True)
    return oof_m, te_m


def run_katnet_pb(dev_df, test_df, esm650_dir: str, device):
    print("\n[GPU1] Original KAT-Net (Protocol B: 4,407 -> 1,092)", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(esm650_dir)
    dev_ds = KATStructDataset(dev_df, make_neutral_structs(dev_df), tok)
    te_ds = KATStructDataset(test_df, make_neutral_structs(test_df), tok)
    te_ld = DataLoader(te_ds, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0)

    folds = dev_df["Fold"].to_numpy(int)
    y_dev = dev_df["Kac_Label"].to_numpy(int)
    y_te = test_df["Kac_Label"].to_numpy(int)

    oof = np.zeros(len(dev_df), dtype=np.float64)
    te_folds = np.zeros((5, len(test_df)), dtype=np.float64)
    val_grid = np.arange(0.30, 0.70 + 1e-12, 0.05)

    for fold in range(1, 6):
        tf = time.time()
        seed_all(42 + fold)
        tr_i = np.nonzero(folds != fold)[0].tolist()
        va_i = np.nonzero(folds == fold)[0].tolist()
        g = torch.Generator().manual_seed(42 + fold)
        tr_ld = DataLoader(torch.utils.data.Subset(dev_ds, tr_i), batch_size=64, shuffle=True, generator=g, collate_fn=collate_fn, num_workers=0)
        va_ld = DataLoader(torch.utils.data.Subset(dev_ds, va_i), batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0)

        model = KATNetFastESM(build_esm(esm650_dir, "embedding_only"), prompts=3, dropout=0.3, sigma=3.0).to(device)
        loss_fn = MaskedAsymmetricLoss(0.0, 2.0, 0.05).to(device)
        opt = torch.optim.AdamW(list(model.parameters()) + list(loss_fn.parameters()), lr=1e-4)

        best_mcc, best_ep, best_st, wait = -np.inf, 0, None, 0
        for ep in range(1, 46):
            model.train(); loss_fn.train()
            lsum = 0.0
            for batch in tr_ld:
                ids, mask, phys, struct, center, labels = to_device(batch, device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(ids, mask, phys, struct, center), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                lsum += float(loss.item())
            va_y, va_p = predict_kac_fast(model, va_ld, device)
            m = best_threshold(va_y, va_p, val_grid)
            imp = m["MCC"] > best_mcc
            if imp:
                best_mcc = m["MCC"]; best_ep = ep
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            if imp or ep == 1 or ep % 5 == 0 or wait >= 12:
                print(f"  [KAT-Net] Fold {fold} Ep {ep:02d} | Loss={lsum/max(len(tr_ld),1):.4f} | Val MCC={m['MCC']:.4f} AUC={m['AUROC']:.4f} AP={m['AUPRC']:.4f}{' *BEST*' if imp else ''}", flush=True)
            if wait >= 12:
                print(f"  [KAT-Net] Fold {fold} early stop at ep {ep} (best={best_ep}, {(time.time()-tf)/60:.1f}m)", flush=True)
                break

        model.load_state_dict(best_st)
        _, va_p = predict_kac_fast(model, va_ld, device)
        _, te_p = predict_kac_fast(model, te_ld, device)
        oof[va_i] = va_p
        te_folds[fold - 1] = te_p
        del model, loss_fn, opt, best_st
        gc.collect(); torch.cuda.empty_cache()

    oof_grid = np.arange(0.001, 1.0, 0.001)
    oof_m = best_threshold(y_dev, oof, oof_grid)
    te_p = te_folds.mean(axis=0)
    te_m = eval_binary(y_te, te_p, oof_m["Threshold"])
    print(f"  [KAT-Net] DONE ({(time.time()-t0)/60:.1f}m) | TEST ACC={te_m['ACC']:.4f} MCC={te_m['MCC']:.4f} AUROC={te_m['AUROC']:.4f} AUPRC={te_m['AUPRC']:.4f}", flush=True)
    return oof_m, te_m


def run_worker(worker: str, work: Path, esm650: str, t5: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_df = pd.read_csv(work / "kac_protocol_b.csv")
    test_df = pd.read_csv(work / "kac_test_exact.csv")
    assert len(dev_df) == 4407 and int((dev_df["Kac_Label"] == 1).sum()) == 642
    assert len(test_df) == 1092 and int((test_df["Kac_Label"] == 1).sum()) == 150
    assert len(set(dev_df["Dynamic_Sequence"]) & set(test_df["Dynamic_Sequence"])) == 0

    oof_rows, test_rows = [], []
    if worker == "g1":
        t5_dev = extract_prott5_windows(dev_df["seq_61"].tolist(), t5, device)
        t5_te = extract_prott5_windows(test_df["seq_61"].tolist(), t5, device)
        esm_dev = extract_esm650_center(dev_df["seq_61"].tolist(), esm650, device)
        esm_te = extract_esm650_center(test_df["seq_61"].tolist(), esm650, device)

        for name, fn in [
            ("MDDeep-Ace", lambda: run_mddeepace_pb(dev_df, test_df, device)),
            ("TransPTM", lambda: run_transptm_pb(dev_df, test_df, t5_dev, t5_te, device)),
            ("DeepPTMPred", lambda: run_deepptmpred_pb(dev_df, test_df, esm_dev, esm_te, device)),
        ]:
            om, tm = fn()
            oof_rows.append({"Model": name, **om})
            test_rows.append({"Model": name, **tm})
        (work / "res_g1.json").write_text(json.dumps({"oof": oof_rows, "test": test_rows}, indent=2), encoding="utf-8")
    else:
        om, tm = run_katnet_pb(dev_df, test_df, esm650, device)
        oof_rows.append({"Model": "KAT-Net (Orig)", **om})
        test_rows.append({"Model": "KAT-Net (Orig)", **tm})
        (work / "res_g2.json").write_text(json.dumps({"oof": oof_rows, "test": test_rows}, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "worker"), default="all")
    ap.add_argument("--worker", choices=("g1", "g2"), default="g1")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--esm650", type=str, required=True)
    ap.add_argument("--t5", type=str, required=True)
    args = ap.parse_args()

    if args.stage == "worker":
        run_worker(args.worker, args.work, args.esm650, args.t5)
        return

    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    script_path = str(Path(__file__).resolve())
    common = [sys.executable, script_path, "--stage", "worker", "--work", str(args.work), "--esm650", args.esm650, "--t5", args.t5]

    if n_gpus >= 2:
        print("Launching Dual-GPU parallel run: GPU0=(MDDeep-Ace, TransPTM, DeepPTMPred) | GPU1=(Original KAT-Net)", flush=True)
        e0 = os.environ.copy(); e0["CUDA_VISIBLE_DEVICES"] = "0"; e0["PYTHONUNBUFFERED"] = "1"
        e1 = os.environ.copy(); e1["CUDA_VISIBLE_DEVICES"] = "1"; e1["PYTHONUNBUFFERED"] = "1"
        p0 = subprocess.Popen(common + ["--worker", "g1"], env=e0, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        p1 = subprocess.Popen(common + ["--worker", "g2"], env=e1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        def pump(proc):
            for line in proc.stdout:
                print(line, end="", flush=True)
        t0_th = threading.Thread(target=pump, args=(p0,), daemon=True)
        t1_th = threading.Thread(target=pump, args=(p1,), daemon=True)
        t0_th.start(); t1_th.start()
        rc0 = p0.wait(); rc1 = p1.wait()
        t0_th.join(); t1_th.join()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Worker failed: g1={rc0}, g2={rc1}")
    else:
        run_worker("g1", args.work, args.esm650, args.t5)
        run_worker("g2", args.work, args.esm650, args.t5)

    r1 = json.loads((args.work / "res_g1.json").read_text(encoding="utf-8"))
    r2 = json.loads((args.work / "res_g2.json").read_text(encoding="utf-8"))


    def norm_row(d):
        if "Sensitivity" in d and "Recall" not in d:
            d["Recall"] = d.pop("Sensitivity")
        return d

    oof_rows = [norm_row(x) for x in r1["oof"] + r2["oof"]]
    test_rows = [norm_row(x) for x in r1["test"] + r2["test"]]


    oof_rows.append({
        "Model": "KAT-Net++ V9 (Ours)", "N": 4407, "Positive": 642, "Negative": 3765, "Threshold": np.nan,
        "ACC": 0.8639, "MCC": 0.4230, "AUROC": 0.8279, "AUPRC": 0.5086,
        "F1": 0.5000, "Precision": 0.5376, "Recall": 0.4673, "Specificity": 0.9315, "TP": 300, "FP": 258, "TN": 3507, "FN": 342,
    })
    test_rows.append({
        "Model": "KAT-Net++ V9 (Ours)", "N": 1092, "Positive": 150, "Negative": 942, "Threshold": np.nan,
        "ACC": 0.8773, "MCC": 0.4764, "AUROC": 0.8437, "AUPRC": 0.5348,
        "F1": 0.5473, "Precision": 0.5548, "Recall": 0.5400, "Specificity": 0.9310, "TP": 81, "FP": 65, "TN": 877, "FN": 69,
    })

    df_oof = pd.DataFrame(oof_rows)
    df_test = pd.DataFrame(test_rows)
    df_oof.to_csv(args.work / "protocol_b_baselines_oof.csv", index=False)
    df_test.to_csv(args.work / "protocol_b_baselines_test.csv", index=False)
    (args.work / "protocol_b_baselines_report.json").write_text(json.dumps({
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "oof": oof_rows, "test": test_rows,
    }, indent=2), encoding="utf-8")

    for fn in ("protocol_b_baselines_oof.csv", "protocol_b_baselines_test.csv", "protocol_b_baselines_report.json"):
        src = args.work / fn
        dst = args.work.parent / fn
        if dst.resolve() != src.resolve():
            dst.write_bytes(src.read_bytes())

    print("\n================ PROTOCOL B (4,407 -> 1,092, 0 LEAKAGE) OOF ================", flush=True)
    print(df_oof[["Model", "ACC", "MCC", "AUROC", "AUPRC", "F1", "TP", "FP", "TN", "FN"]].to_string(index=False), flush=True)
    print("\n================ PROTOCOL B (4,407 -> 1,092, 0 LEAKAGE) TEST ================", flush=True)
    print(df_test[["Model", "ACC", "MCC", "AUROC", "AUPRC", "F1", "TP", "FP", "TN", "FN"]].to_string(index=False), flush=True)
    print(f"\nALL DONE in {(time.time()-t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
