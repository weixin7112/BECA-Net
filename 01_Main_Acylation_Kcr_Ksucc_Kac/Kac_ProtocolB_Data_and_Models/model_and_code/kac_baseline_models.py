import argparse
import copy
import gc
import json
import math
import random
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


AA_VOCAB = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_VOCAB)}


STRUCT8_TABLE = {
    "A": [ 1.8,  0.0,  8.1, 0.0, 1.42, 0.83, 0.66, 0.49],
    "R": [-4.5,  1.0, 10.5, 0.0, 0.98, 0.93, 0.95, 0.95],
    "N": [-3.5,  0.0, 11.6, 0.0, 0.67, 0.89, 1.56, 0.85],
    "D": [-3.5, -1.0, 13.0, 0.0, 1.01, 0.54, 1.46, 0.86],
    "C": [ 2.5,  0.0,  5.5, 0.0, 0.70, 1.19, 1.19, 0.25],
    "Q": [-3.5,  0.0, 10.5, 0.0, 1.11, 1.10, 0.98, 0.82],
    "E": [-3.5, -1.0, 12.3, 0.0, 1.51, 0.37, 0.74, 0.88],
    "G": [-0.4,  0.0,  9.0, 0.0, 0.57, 0.75, 1.56, 0.65],
    "H": [-3.2,  0.5, 10.4, 1.0, 1.00, 0.87, 0.95, 0.66],
    "I": [ 4.5,  0.0,  5.2, 0.0, 1.08, 1.60, 0.47, 0.27],
    "L": [ 3.8,  0.0,  4.9, 0.0, 1.21, 1.30, 0.59, 0.32],
    "K": [-3.9,  1.0, 11.3, 0.0, 1.16, 0.74, 1.01, 0.97],
    "M": [ 1.9,  0.0,  5.7, 0.0, 1.45, 1.05, 0.60, 0.42],
    "F": [ 2.8,  0.0,  5.2, 1.0, 1.13, 1.38, 0.60, 0.29],
    "P": [-1.6,  0.0,  8.0, 0.0, 0.57, 0.55, 1.52, 0.76],
    "S": [-0.8,  0.0,  9.2, 0.0, 0.77, 0.75, 1.43, 0.73],
    "T": [-0.7,  0.0,  8.6, 0.0, 0.83, 1.19, 0.96, 0.69],
    "W": [-0.9,  0.0,  5.4, 1.0, 1.08, 1.37, 0.96, 0.36],
    "Y": [-1.3,  0.0,  6.2, 1.0, 0.69, 1.47, 1.14, 0.51],
    "V": [ 4.2,  0.0,  5.9, 0.0, 1.06, 1.70, 0.50, 0.30],
}

AA_PHYS_KAT = {
    "A": [1.8, 0, 0, 0], "R": [-4.5, 1, 1, 0], "N": [-3.5, 0, 0.2, 0],
    "D": [-3.5, -1, 0.2, 0], "C": [2.5, 0, 0.1, 0], "Q": [-3.5, 0, 0.5, 0],
    "E": [-3.5, -1, 0.5, 0], "G": [-0.4, 0, -1, 0], "H": [-3.2, 0.5, 0.5, 1],
    "I": [4.5, 0, 0.6, 0], "L": [3.8, 0, 0.6, 0], "K": [-3.9, 1, 0.8, 0],
    "M": [1.9, 0, 0.6, 0], "F": [2.8, 0, 0.8, 1], "P": [-1.6, 0, 0.1, 0],
    "S": [-0.8, 0, -0.5, 0], "T": [-0.7, 0, 0.1, 0], "W": [-0.9, 0, 1.5, 1],
    "Y": [-1.3, 0, 1, 1], "V": [4.2, 0, 0.4, 0], "X": [0, 0, 0, 0],
}


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def eval_binary(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "N": int(len(y)),
        "Positive": int((y == 1).sum()),
        "Negative": int((y == 0).sum()),
        "Threshold": float(threshold),
        "ACC": float(accuracy_score(y, pred)),
        "MCC": float(matthews_corrcoef(y, pred)),
        "AUROC": float(roc_auc_score(y, p)),
        "AUPRC": float(average_precision_score(y, p)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "Specificity": float(tn / max(tn + fp, 1)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def select_oof_threshold(y: np.ndarray, p: np.ndarray) -> dict:

    grid = np.unique(np.concatenate([
        np.linspace(0.05, 0.95, 181),
        np.quantile(p, np.linspace(0.05, 0.95, 91)),
    ]))
    best = None
    for th in grid:
        pred = (p >= th).astype(int)
        pos_rate = pred.mean()
        if pos_rate < 0.02 or pos_rate > 0.85:
            continue
        m = eval_binary(y, p, float(th))
        key = (m["MCC"], m["F1"], m["Specificity"])
        if best is None or key > best[0]:
            best = (key, m)
    if best is None:
        return eval_binary(y, p, float(np.median(p)))
    return best[1]


def slice_window(seq61: str, win: int) -> str:
    s = str(seq61).upper()
    assert len(s) == 61, f"Expected 61-aa window, got {len(s)}"
    half = win // 2
    return s[30 - half: 30 + half + 1]


def encode_onehot(seqs: list, win: int) -> np.ndarray:

    arr = np.zeros((len(seqs), 21, win), dtype=np.float32)
    for i, s in enumerate(seqs):
        w = slice_window(s, win)
        for j, ch in enumerate(w):
            arr[i, AA_TO_IDX.get(ch, 20), j] = 1.0
    return arr


def encode_int_tokens(seqs: list, win: int) -> np.ndarray:

    arr = np.full((len(seqs), win), 20, dtype=np.int64)
    for i, s in enumerate(seqs):
        w = slice_window(s, win)
        for j, ch in enumerate(w):
            arr[i, j] = AA_TO_IDX.get(ch, 20)
    return arr


def compute_struct8(seqs61: list) -> np.ndarray:

    w_gauss = np.exp(-0.5 * ((np.arange(11) - 5.0) / 2.5) ** 2)
    w_gauss /= w_gauss.sum()
    out = np.zeros((len(seqs61), 8), dtype=np.float32)
    for i, s in enumerate(seqs61):
        w11 = slice_window(s, 11)
        mat = np.array([STRUCT8_TABLE.get(ch, [0.0] * 8) for ch in w11], dtype=np.float32)
        out[i] = (mat * w_gauss[:, None]).sum(axis=0)
    return out


@torch.no_grad()
def extract_prott5_windows(seqs61: list, t5_dir: str, device: torch.device, batch_size: int = 32) -> np.ndarray:

    print(f"[ProtT5-XL] Extracting per-residue embeddings for {len(seqs61)} sequences...", flush=True)
    tok = T5Tokenizer.from_pretrained(t5_dir, do_lower_case=False)
    mod = T5EncoderModel.from_pretrained(t5_dir).to(device).half().eval()

    N = len(seqs61)
    out = np.zeros((N, 61, 1024), dtype=np.float16)
    for s0 in range(0, N, batch_size):
        s1 = min(N, s0 + batch_size)
        batch_clean = []
        offsets = []
        lengths = []
        for raw in seqs61[s0:s1]:
            raw = str(raw).upper()
            left = len(raw) - len(raw.lstrip("-"))
            clean = raw.strip("-").replace("U", "X").replace("Z", "X").replace("O", "X").replace("B", "X")
            offsets.append(left)
            lengths.append(len(clean))
            batch_clean.append(" ".join(list(clean)))
        enc = tok(batch_clean, add_special_tokens=True, padding=True, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            h = mod(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        h_np = h.float().cpu().numpy()
        for k in range(s1 - s0):
            L = lengths[k]
            off = offsets[k]
            out[s0 + k, off:off + L, :] = h_np[k, :L, :].astype(np.float16)

    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[ProtT5-XL] Done: shape={out.shape}", flush=True)
    return out


@torch.no_grad()
def extract_esm650_center(seqs61: list, esm_dir: str, device: torch.device, batch_size: int = 32) -> np.ndarray:

    print(f"[ESM-2 650M] Extracting center-K 1280-dim embeddings for {len(seqs61)} sequences...", flush=True)
    tok = AutoTokenizer.from_pretrained(esm_dir)
    mod = EsmModel.from_pretrained(esm_dir).to(device).half().eval()

    N = len(seqs61)
    out = np.zeros((N, 1280), dtype=np.float32)
    for s0 in range(0, N, batch_size):
        s1 = min(N, s0 + batch_size)
        cleans = []
        centers = []
        for raw in seqs61[s0:s1]:
            raw = str(raw).upper()
            left = len(raw) - len(raw.lstrip("-"))
            clean = raw.strip("-")
            cleans.append(clean)
            centers.append(30 - left)
        enc = tok(cleans, return_tensors="pt", padding=True, truncation=False).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            h = mod(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        h_np = h.float().cpu().numpy()
        for k in range(s1 - s0):

            out[s0 + k] = h_np[k, centers[k] + 1, :]

    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[ESM-2 650M] Done: shape={out.shape}", flush=True)
    return out


class MDDeepAceNet(nn.Module):
    def __init__(self, win: int = 31):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=21, out_channels=128, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(input_size=128, hidden_size=128, batch_first=True, bidirectional=False)
        self.fc1 = nn.Linear(win * 128, 64)
        self.drop = nn.Dropout(p=0.2)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):

        out = self.conv1(x).transpose(2, 1)
        out, _ = self.lstm(out)
        out = out.contiguous().view(out.size(0), -1)
        out = F.relu(self.drop(self.fc1(out)))
        return self.fc2(out)


def run_mddeepace(dev_df, test_df, device):
    print("\n================ [1/4] MDDeep-Ace (Protocol A, 300 -> 1,092) ================", flush=True)
    t0 = time.time()
    X_dev = encode_onehot(dev_df["seq_61"].tolist(), 31)
    X_te = encode_onehot(test_df["seq_61"].tolist(), 31)
    y_dev = dev_df["label"].to_numpy(int)
    y_te = test_df["Kac_Label"].to_numpy(int)
    folds = dev_df["Fold"].to_numpy(int)

    oof = np.zeros(len(dev_df), dtype=np.float64)
    te_folds = np.zeros((5, len(test_df)), dtype=np.float64)
    te_x = torch.from_numpy(X_te).to(device)

    for fold in range(1, 6):
        seed_all(42 + fold)
        tr_i = np.nonzero(folds != fold)[0]
        va_i = np.nonzero(folds == fold)[0]

        tr_ld = DataLoader(TensorDataset(torch.from_numpy(X_dev[tr_i]), torch.from_numpy(y_dev[tr_i]).long()),
                           batch_size=32, shuffle=True, num_workers=0)
        va_x = torch.from_numpy(X_dev[va_i]).to(device)
        va_y = y_dev[va_i]

        model = MDDeepAceNet(win=31).to(device)
        n_pos = max(1, int((y_dev[tr_i] == 1).sum()))
        n_neg = max(1, int((y_dev[tr_i] == 0).sum()))
        w_cls = torch.tensor([1.0, math.sqrt(n_neg / n_pos)], dtype=torch.float32, device=device)
        crit = nn.CrossEntropyLoss(weight=w_cls)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        best_auc, best_st, wait = -1.0, None, 0
        for ep in range(1, 101):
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
            auc = float(roc_auc_score(va_y, vp))
            if auc > best_auc:
                best_auc = auc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            if wait >= 18:
                break

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            oof[va_i] = F.softmax(model(va_x), dim=-1)[:, 1].cpu().numpy()
            te_folds[fold - 1] = F.softmax(model(te_x), dim=-1)[:, 1].cpu().numpy()
        print(f"  [MDDeep-Ace] Fold {fold} best Val AUROC={best_auc:.4f}", flush=True)

    oof_m = select_oof_threshold(y_dev, oof)
    te_p = te_folds.mean(axis=0)
    te_m = eval_binary(y_te, te_p, oof_m["Threshold"])
    print(f"  [MDDeep-Ace] DONE ({time.time()-t0:.1f}s) | TEST ACC={te_m['ACC']:.4f} MCC={te_m['MCC']:.4f} AUROC={te_m['AUROC']:.4f} AUPRC={te_m['AUPRC']:.4f}", flush=True)
    return oof_m, te_m, oof, te_p


class GraphTransformerConvLayer(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.2):
        super().__init__()
        assert out_dim % heads == 0
        self.heads = heads
        self.d_head = out_dim // heads
        self.Wq = nn.Linear(in_dim, out_dim)
        self.Wk = nn.Linear(in_dim, out_dim)
        self.Wv = nn.Linear(in_dim, out_dim)
        self.Wskip = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj_mask):

        B, L, _ = x.shape
        q = self.Wq(x).view(B, L, self.heads, self.d_head).transpose(1, 2)
        k = self.Wk(x).view(B, L, self.heads, self.d_head).transpose(1, 2)
        v = self.Wv(x).view(B, L, self.heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~adj_mask, -1e4)
        attn = self.drop(F.softmax(scores, dim=-1))
        agg = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, -1)
        return F.gelu(self.norm(agg + self.Wskip(x)))


class TransPTMNet(nn.Module):

    def __init__(self, in_dim: int = 1024, seq_len: int = 61, dropout: float = 0.25):
        super().__init__()
        self.conv1 = GraphTransformerConvLayer(in_dim, 256, heads=4, dropout=dropout)
        self.conv2 = GraphTransformerConvLayer(256, 128, heads=4, dropout=dropout)
        self.conv3 = GraphTransformerConvLayer(128, 64, heads=4, dropout=dropout)
        self.mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        idx = torch.arange(seq_len)
        adj = (idx[:, None] - idx[None, :]).abs() <= 3
        adj[seq_len // 2, :] = True
        adj[:, seq_len // 2] = True
        self.register_buffer("adj_mask", adj.unsqueeze(0).unsqueeze(0))

    def forward(self, x):

        h = self.conv1(x, self.adj_mask)
        h = self.conv2(h, self.adj_mask)
        h = self.conv3(h, self.adj_mask)
        center = h[:, h.size(1) // 2, :]
        pooled = h.mean(dim=1)
        return self.mlp(torch.cat([center, pooled], dim=-1)).squeeze(-1)


def run_transptm(dev_df, test_df, t5_dev, t5_te, device):
    print("\n================ [2/4] TransPTM (Protocol A, 300 -> 1,092) ================", flush=True)
    t0 = time.time()
    y_dev = dev_df["label"].to_numpy(int)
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
                           batch_size=32, shuffle=True, num_workers=0)
        va_x = torch.from_numpy(t5_dev[va_i]).float().to(device)
        va_y = y_dev[va_i]

        model = TransPTMNet(in_dim=1024, seq_len=61, dropout=0.3).to(device)
        n_pos = max(1, int((y_dev[tr_i] == 1).sum()))
        n_neg = max(1, int((y_dev[tr_i] == 0).sum()))
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([math.sqrt(n_neg / n_pos)], device=device))
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)

        best_auc, best_st, wait = -1.0, None, 0
        for ep in range(1, 91):
            model.train()
            for xb, yb in tr_ld:
                xb, yb = xb.float().to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(va_x)).cpu().numpy()
            auc = float(roc_auc_score(va_y, vp))
            if auc > best_auc:
                best_auc = auc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            if wait >= 18:
                break

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            oof[va_i] = torch.sigmoid(model(va_x)).cpu().numpy()
            preds = []
            for (xb,) in te_ld:
                preds.append(torch.sigmoid(model(xb.float().to(device))).cpu().numpy())
            te_folds[fold - 1] = np.concatenate(preds)
        print(f"  [TransPTM] Fold {fold} best Val AUROC={best_auc:.4f}", flush=True)

    oof_m = select_oof_threshold(y_dev, oof)
    te_p = te_folds.mean(axis=0)
    te_m = eval_binary(y_te, te_p, oof_m["Threshold"])
    print(f"  [TransPTM] DONE ({time.time()-t0:.1f}s) | TEST ACC={te_m['ACC']:.4f} MCC={te_m['MCC']:.4f} AUROC={te_m['AUROC']:.4f} AUPRC={te_m['AUPRC']:.4f}", flush=True)
    return oof_m, te_m, oof, te_p


class ResidualConv1DBlock(nn.Module):
    def __init__(self, channels: int = 64, kernel_size: int = 3, dropout: float = 0.3):
        super().__init__()
        self.shortcut = nn.Conv1d(channels, channels, kernel_size=1)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout1d(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):

        xt = x.transpose(1, 2)
        sc = self.shortcut(xt)
        h = self.drop(self.bn1(F.silu(self.conv1(xt))))
        h = self.bn2(F.silu(self.conv2(h)))
        return (h + sc).transpose(1, 2)


class DeepPTMTransformerBlock(nn.Module):
    def __init__(self, embed_dim: int = 64, num_heads: int = 4, ff_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.att = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(embed_dim, ff_dim), nn.SiLU(), nn.Linear(ff_dim, embed_dim))
        self.ln1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.ln2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.d1 = nn.Dropout(dropout)
        self.d2 = nn.Dropout(dropout)

    def forward(self, x):
        a, _ = self.att(x, x, x)
        out1 = self.ln1(x + self.d1(a))
        return self.ln2(out1 + self.d2(self.ffn(out1)))


class MultiScaleSeqBranch(nn.Module):
    def __init__(self, win_size: int, embed_dim: int = 64, num_heads: int = 4, ff_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(21, embed_dim)
        self.pos_emb = nn.Parameter(torch.empty(1, win_size, embed_dim))
        nn.init.xavier_uniform_(self.pos_emb)
        self.res_conv = ResidualConv1DBlock(embed_dim, kernel_size=3, dropout=dropout)
        self.tb1 = DeepPTMTransformerBlock(embed_dim, num_heads, ff_dim, dropout)
        self.tb2 = DeepPTMTransformerBlock(embed_dim, num_heads, ff_dim, dropout)
        self.attn_pool = nn.Linear(embed_dim, 1)

    def forward(self, tok_ids):
        x = self.emb(tok_ids) + self.pos_emb[:, :tok_ids.size(1), :]
        x = self.res_conv(x)
        x = self.tb2(self.tb1(x))
        w = F.softmax(torch.tanh(self.attn_pool(x)).squeeze(-1), dim=1).unsqueeze(-1)
        return (x * w).sum(dim=1)


class DeepPTMPredNet(nn.Module):

    def __init__(self, window_sizes=(21, 33, 51), struct_dim=8, esm_dim=1280, dropout=0.3):
        super().__init__()
        self.branches = nn.ModuleList([MultiScaleSeqBranch(w, 64, 4, 256, dropout) for w in window_sizes])
        self.struct_branch = nn.Sequential(
            nn.Linear(struct_dim, 128), nn.SiLU(), nn.BatchNorm1d(128), nn.Dropout(dropout)
        )
        self.esm_branch = nn.Sequential(
            nn.Linear(esm_dim, 512), nn.SiLU(), nn.BatchNorm1d(512), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.SiLU(),
        )
        in_merged = 64 * len(window_sizes) + 128 + 256
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_merged, 512), nn.SiLU(), nn.BatchNorm1d(512), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.SiLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 1),
        )

    def forward(self, s21, s33, s51, struct_x, esm_x):
        feats = [b(s) for b, s in zip(self.branches, (s21, s33, s51))]
        feats.append(self.struct_branch(struct_x))
        feats.append(self.esm_branch(esm_x))
        return self.head(torch.cat(feats, dim=-1)).squeeze(-1)


def focal_bce_loss(logits, targets, alpha=0.75, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = targets * p + (1.0 - targets) * (1.0 - p)
    alpha_t = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    return (alpha_t * (1.0 - pt).pow(gamma) * bce).mean()


def run_deepptmpred(dev_df, test_df, esm_dev, esm_te, device):
    print("\n================ [3/4] DeepPTMPred (Protocol A, 300 -> 1,092) ================", flush=True)
    t0 = time.time()
    d21, d33, d51 = [encode_int_tokens(dev_df["seq_61"].tolist(), w) for w in (21, 33, 51)]
    t21, t33, t51 = [encode_int_tokens(test_df["seq_61"].tolist(), w) for w in (21, 33, 51)]
    ds8 = compute_struct8(dev_df["seq_61"].tolist())
    ts8 = compute_struct8(test_df["seq_61"].tolist())

    y_dev = dev_df["label"].to_numpy(int)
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
        ), batch_size=32, shuffle=True, num_workers=0, drop_last=True)

        va_tensors = [torch.from_numpy(a).to(device) for a in (d21[va_i], d33[va_i], d51[va_i], ds8_va, esm_dev[va_i])]
        te_tensors = [torch.from_numpy(a).to(device) for a in (t21, t33, t51, ts8_n, esm_te)]
        va_y = y_dev[va_i]

        model = DeepPTMPredNet(window_sizes=(21, 33, 51), struct_dim=8, esm_dim=1280, dropout=0.3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)

        best_auc, best_st, wait = -1.0, None, 0
        for ep in range(1, 101):
            model.train()
            for b21, b33, b51, bs8, besm, by in tr_ld:
                b21, b33, b51 = b21.to(device), b33.to(device), b51.to(device)
                bs8, besm, by = bs8.to(device), besm.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                loss = focal_bce_loss(model(b21, b33, b51, bs8, besm), by, alpha=0.75, gamma=2.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(*va_tensors)).cpu().numpy()
            auc = float(roc_auc_score(va_y, vp))
            if auc > best_auc:
                best_auc = auc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            if wait >= 20:
                break

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            oof[va_i] = torch.sigmoid(model(*va_tensors)).cpu().numpy()
            te_folds[fold - 1] = torch.sigmoid(model(*te_tensors)).cpu().numpy()
        print(f"  [DeepPTMPred] Fold {fold} best Val AUROC={best_auc:.4f}", flush=True)

    oof_m = select_oof_threshold(y_dev, oof)
    te_p = te_folds.mean(axis=0)
    te_m = eval_binary(y_te, te_p, oof_m["Threshold"])
    print(f"  [DeepPTMPred] DONE ({time.time()-t0:.1f}s) | TEST ACC={te_m['ACC']:.4f} MCC={te_m['MCC']:.4f} AUROC={te_m['AUROC']:.4f} AUPRC={te_m['AUPRC']:.4f}", flush=True)
    return oof_m, te_m, oof, te_p


from kac_orig_katnet_eval import (
    KATNet, MaskedAsymmetricLoss, build_esm, KATStructDataset, collate_fn, to_device, predict_kac,
)


def make_neutral_structs(df: pd.DataFrame) -> list:
    out = []
    for r in df.itertuples(index=False):
        L = len(str(r.Dynamic_Sequence))
        c = int(r.Center_K_Index)
        xs = (np.arange(L, dtype=np.float32) - c) * 3.8
        ca = np.stack([xs, np.zeros(L, dtype=np.float32), np.zeros(L, dtype=np.float32)], axis=-1)
        ss = np.zeros((L, 3), dtype=np.float32); ss[:, 2] = 1.0
        out.append({
            "ca": ca, "cb": ca.copy(),
            "plddt": np.full((L,), 50.0, dtype=np.float32),
            "rsa": np.full((L,), 0.5, dtype=np.float32),
            "ss": ss,
            "pae": np.full((L, L), 15.0, dtype=np.float32),
        })
    return out


def run_orig_katnet_pa(dev_df, test_df, esm_dir: str, device):
    print("\n================ [4/4] Original KAT-Net (Protocol A, 300 -> 1,092) ================", flush=True)
    t0 = time.time()
    d_df = dev_df.copy()
    d_df["Kac_Label"] = d_df["label"].astype(int)
    t_df = test_df.copy()

    tok = AutoTokenizer.from_pretrained(esm_dir)
    dev_ds = KATStructDataset(d_df, make_neutral_structs(d_df), tok)
    te_ds = KATStructDataset(t_df, make_neutral_structs(t_df), tok)
    te_ld = DataLoader(te_ds, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0)

    folds = d_df["Fold"].to_numpy(int)
    y_dev = d_df["Kac_Label"].to_numpy(int)
    y_te = t_df["Kac_Label"].to_numpy(int)

    oof = np.zeros(len(d_df), dtype=np.float64)
    te_folds = np.zeros((5, len(t_df)), dtype=np.float64)

    for fold in range(1, 6):
        seed_all(42 + fold)
        tr_i = np.nonzero(folds != fold)[0].tolist()
        va_i = np.nonzero(folds == fold)[0].tolist()
        g = torch.Generator().manual_seed(42 + fold)
        tr_ld = DataLoader(torch.utils.data.Subset(dev_ds, tr_i), batch_size=32, shuffle=True, generator=g, collate_fn=collate_fn, num_workers=0)
        va_ld = DataLoader(torch.utils.data.Subset(dev_ds, va_i), batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0)

        model = KATNet(build_esm(esm_dir, "embedding_only"), prompts=3, dropout=0.3, sigma=3.0).to(device)
        loss_fn = MaskedAsymmetricLoss(0.0, 2.0, 0.05).to(device)
        opt = torch.optim.AdamW(list(model.parameters()) + list(loss_fn.parameters()), lr=1e-4)

        best_auc, best_st, wait = -1.0, None, 0
        for ep in range(1, 61):
            model.train(); loss_fn.train()
            for batch in tr_ld:
                ids, mask, phys, struct, center, labels = to_device(batch, device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(ids, mask, phys, struct, center), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            va_y, va_p = predict_kac(model, va_ld, device)
            auc = float(roc_auc_score(va_y, va_p))
            if auc > best_auc:
                best_auc = auc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            if wait >= 15:
                break

        model.load_state_dict(best_st)
        _, va_p = predict_kac(model, va_ld, device)
        _, te_p = predict_kac(model, te_ld, device)
        oof[va_i] = va_p
        te_folds[fold - 1] = te_p
        print(f"  [KAT-Net] Fold {fold} best Val AUROC={best_auc:.4f}", flush=True)
        del model, loss_fn, opt, best_st
        gc.collect(); torch.cuda.empty_cache()

    oof_m = select_oof_threshold(y_dev, oof)
    te_p = te_folds.mean(axis=0)
    te_m = eval_binary(y_te, te_p, oof_m["Threshold"])
    print(f"  [KAT-Net] DONE ({time.time()-t0:.1f}s) | TEST ACC={te_m['ACC']:.4f} MCC={te_m['MCC']:.4f} AUROC={te_m['AUROC']:.4f} AUPRC={te_m['AUPRC']:.4f}", flush=True)
    return oof_m, te_m, oof, te_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--esm650", type=str, required=True)
    ap.add_argument("--t5", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_df = pd.read_csv(args.work / "kac_protocol_a.csv")
    test_df = pd.read_csv(args.work / "kac_test_exact.csv")

    assert len(dev_df) == 300 and int((dev_df["label"] == 1).sum()) == 58 and int((dev_df["label"] == 0).sum()) == 242
    assert len(test_df) == 1092 and int((test_df["Kac_Label"] == 1).sum()) == 150 and int((test_df["Kac_Label"] == 0).sum()) == 942
    assert len(set(dev_df["Protein"]) & set(test_df["Protein"])) == 0, "Protein overlap detected!"
    print(f"Verified Protocol A split: Train={len(dev_df)} (58+/242-, 48 prots) | Test={len(test_df)} (150+/942-, 287 prots) | Shared prots=0", flush=True)


    t5_dev = extract_prott5_windows(dev_df["seq_61"].tolist(), args.t5, device)
    t5_te = extract_prott5_windows(test_df["seq_61"].tolist(), args.t5, device)
    esm_dev = extract_esm650_center(dev_df["seq_61"].tolist(), args.esm650, device)
    esm_te = extract_esm650_center(test_df["seq_61"].tolist(), args.esm650, device)

    oof_rows, test_rows = [], []
    preds_dict = {}

    for name, fn in [
        ("MDDeep-Ace", lambda: run_mddeepace(dev_df, test_df, device)),
        ("TransPTM", lambda: run_transptm(dev_df, test_df, t5_dev, t5_te, device)),
        ("DeepPTMPred", lambda: run_deepptmpred(dev_df, test_df, esm_dev, esm_te, device)),
        ("KAT-Net (Orig)", lambda: run_orig_katnet_pa(dev_df, test_df, args.esm650, device)),
    ]:
        om, tm, op, tp = fn()
        oof_rows.append({"Model": name, **om})
        test_rows.append({"Model": name, **tm})
        preds_dict[name] = {"oof": op.tolist(), "test": tp.tolist()}


    oof_rows.append({
        "Model": "KAT-Net++ V9 (Ours)", "N": 300, "Positive": 58, "Negative": 242, "Threshold": np.nan,
        "ACC": 0.7600, "MCC": 0.2602, "AUROC": 0.6318, "AUPRC": 0.3132,
        "F1": 0.4098, "Precision": 0.3906, "Recall": 0.4310, "Specificity": 0.8388, "TP": 25, "FP": 39, "TN": 203, "FN": 33,
    })
    test_rows.append({
        "Model": "KAT-Net++ V9 (Ours)", "N": 1092, "Positive": 150, "Negative": 942, "Threshold": np.nan,
        "ACC": 0.8306, "MCC": 0.1083, "AUROC": 0.6443, "AUPRC": 0.2264,
        "F1": 0.1850, "Precision": 0.2727, "Recall": 0.1400, "Specificity": 0.9406, "TP": 21, "FP": 56, "TN": 886, "FN": 129,
    })

    df_oof = pd.DataFrame(oof_rows)
    df_test = pd.DataFrame(test_rows)
    df_oof.to_csv(args.work / "protocol_a_baselines_oof.csv", index=False)
    df_test.to_csv(args.work / "protocol_a_baselines_test.csv", index=False)
    (args.work / "protocol_a_baselines_report.json").write_text(json.dumps({
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "oof": oof_rows,
        "test": test_rows,
    }, indent=2), encoding="utf-8")


    for fn in ("protocol_a_baselines_oof.csv", "protocol_a_baselines_test.csv", "protocol_a_baselines_report.json"):
        src = args.work / fn
        dst = args.work.parent / fn
        if dst.resolve() != src.resolve():
            dst.write_bytes(src.read_bytes())

    print("\n================ PROTOCOL A (300 -> 1,092, 0 PROTEIN OVERLAP) OOF ================", flush=True)
    print(df_oof[["Model", "ACC", "MCC", "AUROC", "AUPRC", "F1", "TP", "FP", "TN", "FN"]].to_string(index=False), flush=True)
    print("\n================ PROTOCOL A (300 -> 1,092, 0 PROTEIN OVERLAP) TEST ================", flush=True)
    print(df_test[["Model", "ACC", "MCC", "AUROC", "AUPRC", "F1", "TP", "FP", "TN", "FN"]].to_string(index=False), flush=True)
    print(f"\nALL DONE in {(time.time()-t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
