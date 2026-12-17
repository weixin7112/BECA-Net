import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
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
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix, cohen_kappa_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, EsmModel

from losses_and_ema import ModelEMA, v9_multitask_loss, symmetric_kl_loss
from protein_context import _pool4_full
from becanet_modules import (
    AA_TO_ID, seed_all, _unit_vec, _extract_pos9,
    BioCSRE, MotifGradientBlock, CenterAttentionTaskHead,
)
from context_utils import EXTRA_CTX_DIM as REL_CTX_DIM

WIN = 35
HALF = WIN // 2
FIXED_THR = 0.50


def stable_seq_key(accession: str, seq: str) -> str:
    h = hashlib.sha1(seq.encode("utf-8")).hexdigest()[:10]
    return f"{accession}|{h}"


def _build_split_sites(proteins_list, win: int = 35, require_full_window: bool = True):

    half = win // 2
    pos_sites, neg_sites = [], []

    for acc, seq, sites in proteins_list:
        acc = str(acc)
        seq = str(seq)
        L = len(seq)
        pkey = stable_seq_key(acc, seq)
        pos_set = set(int(x) for x in sites)

        for p in sorted(pos_set):
            if not (1 <= p <= L) or seq[p - 1].upper() != "K":
                continue
            s = max(1, p - half)
            e = min(L, p + half)
            is_full = ((e - s + 1) == win)
            if require_full_window and not is_full:
                continue
            pos_sites.append({
                "protein_key": pkey, "accession": acc,
                "center": p, "start": s, "end": e,
                "seq_len": L, "is_full_window": is_full, "label": 1,
            })

        for i, aa in enumerate(seq):
            if aa.upper() != "K":
                continue
            p = i + 1
            if p in pos_set:
                continue
            s = max(1, p - half)
            e = min(L, p + half)
            is_full = ((e - s + 1) == win)
            if require_full_window and not is_full:
                continue
            neg_sites.append({
                "protein_key": pkey, "accession": acc,
                "center": p, "start": s, "end": e,
                "seq_len": L, "is_full_window": is_full, "label": 0,
            })
    return pos_sites, neg_sites


def prepare_kmal_manifests(data_json: Path, out_dir: Path):

    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "kmal_manifests.json").is_file():
        return json.loads((out_dir / "kmal_manifests.json").read_text(encoding="utf-8"))

    raw = json.loads(data_json.read_text(encoding="utf-8"))
    tr_prots = sorted(raw["train"], key=lambda x: (str(x[0]), str(x[1])))
    te_prots = sorted(raw["test"], key=lambda x: (str(x[0]), str(x[1])))

    tr_seq_set = {str(x[1]) for x in tr_prots}
    prot_seqs = {}
    for acc, seq, _ in tr_prots + te_prots:
        prot_seqs[stable_seq_key(str(acc), str(seq))] = str(seq)


    tr_pos_s1, tr_neg_s1_all = _build_split_sites(tr_prots, WIN, require_full_window=True)
    te_pos_s1, te_neg_s1_all = _build_split_sites(te_prots, WIN, require_full_window=True)
    tr_pos_s2, tr_neg_s2_all = _build_split_sites(tr_prots, WIN, require_full_window=False)
    te_pos_s2, te_neg_s2_all = _build_split_sites(te_prots, WIN, require_full_window=False)

    assert len(tr_pos_s1) == 4221 and len(te_pos_s1) == 568, (len(tr_pos_s1), len(te_pos_s1))
    assert len(tr_pos_s2) == 4555 and len(te_pos_s2) == 639, (len(tr_pos_s2), len(te_pos_s2))


    tr_neg_s1_shuf = list(tr_neg_s1_all)
    random.seed(42); random.shuffle(tr_neg_s1_shuf)
    te_neg_s1_shuf = list(te_neg_s1_all)
    random.seed(42); random.shuffle(te_neg_s1_shuf)

    tr_neg_s2_shuf = list(tr_neg_s2_all)
    random.seed(42); random.shuffle(tr_neg_s2_shuf)
    te_neg_s2_shuf = list(te_neg_s2_all)
    random.seed(42); random.shuffle(te_neg_s2_shuf)


    n_s3_max_neg = int(round(4.5 * len(tr_pos_s1)))
    tr_needed_keys = {}
    def _register(lst, store):
        for s in lst:
            k = (s["protein_key"], int(s["center"]))
            if k not in store:
                store[k] = dict(s)

    _register(tr_pos_s2, tr_needed_keys)
    _register(tr_neg_s1_shuf[:n_s3_max_neg], tr_needed_keys)
    _register(tr_neg_s2_shuf[:len(tr_pos_s2)], tr_needed_keys)


    te_needed_keys = {}
    _register(te_pos_s2, te_needed_keys)
    _register(te_neg_s2_all, te_needed_keys)

    tr_rows = list(tr_needed_keys.values())
    te_rows = list(te_needed_keys.values())
    tr_idx_map = {(r["protein_key"], int(r["center"])): i for i, r in enumerate(tr_rows)}
    te_idx_map = {(r["protein_key"], int(r["center"])): i for i, r in enumerate(te_rows)}


    tr_df = pd.DataFrame(tr_rows)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.zeros(len(tr_df), dtype=int)
    for fi, (_, va_i) in enumerate(sgkf.split(tr_df, tr_df["label"].to_numpy(int), tr_df["protein_key"].to_numpy()), start=1):
        folds[va_i] = fi
    tr_df["Fold"] = folds

    te_df = pd.DataFrame(te_rows)
    te_df["Is_Seq_Overlap_Train"] = [1 if prot_seqs[pk] in tr_seq_set else 0 for pk in te_df["protein_key"]]


    for fk in range(1, 6):
        p_va = set(tr_df.loc[tr_df["Fold"] == fk, "protein_key"])
        p_tr = set(tr_df.loc[tr_df["Fold"] != fk, "protein_key"])
        assert len(p_va & p_tr) == 0

    tr_df.to_csv(out_dir / "train_sites.csv", index=False)
    te_df.to_csv(out_dir / "test_sites.csv", index=False)
    (out_dir / "protein_seqs.json").write_text(json.dumps(prot_seqs), encoding="utf-8")

    def _to_ids(lst, imap):
        return [int(imap[(s["protein_key"], int(s["center"]))]) for s in lst]

    manifests = {
        "train_n_cached": len(tr_df),
        "test_n_cached": len(te_df),
        "setting1": {
            "train_pos": _to_ids(tr_pos_s1, tr_idx_map),
            "train_neg_1to1": _to_ids(tr_neg_s1_shuf[:len(tr_pos_s1)], tr_idx_map),
            "test_pos": _to_ids(te_pos_s1, te_idx_map),
            "test_neg_official": _to_ids(te_neg_s1_shuf[:len(te_pos_s1)], te_idx_map),
            "test_neg_all": _to_ids(te_neg_s1_all, te_idx_map),
        },
        "setting2": {
            "train_pos": _to_ids(tr_pos_s2, tr_idx_map),
            "train_neg_1to1": _to_ids(tr_neg_s2_shuf[:len(tr_pos_s2)], tr_idx_map),
            "test_pos": _to_ids(te_pos_s2, te_idx_map),
            "test_neg_official": _to_ids(te_neg_s2_shuf[:len(te_pos_s2)], te_idx_map),
            "test_neg_all": _to_ids(te_neg_s2_all, te_idx_map),
        },
        "setting3": {
            "train_pos": _to_ids(tr_pos_s1, tr_idx_map),
            "train_neg_shuf": _to_ids(tr_neg_s1_shuf[:n_s3_max_neg], tr_idx_map),
            "test_pos": _to_ids(te_pos_s1, te_idx_map),
            "test_neg_shuf": _to_ids(te_neg_s1_shuf, te_idx_map),
        },
    }
    (out_dir / "kmal_manifests.json").write_text(json.dumps(manifests), encoding="utf-8")
    print(f"[Manifests] Train cached={len(tr_df)} sites (2,107 proteins) | Test cached={len(te_df)} sites (639 proteins) | "
          f"S1={len(tr_pos_s1)*2}->{len(te_pos_s1)*2} | S2={len(tr_pos_s2)*2}->{len(te_pos_s2)*2} | "
          f"Test seq-overlap rows={int(te_df['Is_Seq_Overlap_Train'].sum())}", flush=True)
    return manifests


def _normalize_esm_seq(seq: str) -> str:
    seq = seq.strip().upper()
    return re.sub(r"[^ACDEFGHIKLMNPQRSTVWYX]", "X", seq)


def _sliding_chunks(L: int, max_len: int = 800, stride: int = 650):
    if L <= max_len:
        return [(0, L)]
    starts = list(range(0, max(1, L - max_len + 1), stride))
    if starts[-1] + max_len < L:
        starts.append(L - max_len)
    return [(s, min(s + max_len, L)) for s in starts]


@torch.no_grad()
def _encode_protein_full(seq: str, tok, mod, dev, max_len: int = 800, stride: int = 650) -> np.ndarray:

    s_clean = _normalize_esm_seq(seq)
    L = len(s_clean)
    chunks = _sliding_chunks(L, max_len=max_len, stride=stride)
    if len(chunks) == 1:
        enc = tok([s_clean], return_tensors="pt", padding=False, truncation=False, add_special_tokens=True)
        inp = enc["input_ids"].to(dev); am = enc["attention_mask"].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = mod(input_ids=inp, attention_mask=am, output_hidden_states=False, output_attentions=False)
        res = out.last_hidden_state[0, 1:L + 1].detach().float().cpu().numpy()
        del out, inp, am
        return res

    acc = np.zeros((L, 2560), dtype=np.float32)
    cnt = np.zeros((L,), dtype=np.float32)
    for cs, ce in chunks:
        sub = s_clean[cs:ce]
        enc = tok([sub], return_tensors="pt", padding=False, truncation=False, add_special_tokens=True)
        inp = enc["input_ids"].to(dev); am = enc["attention_mask"].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = mod(input_ids=inp, attention_mask=am, output_hidden_states=False, output_attentions=False)
        h = out.last_hidden_state[0, 1:(ce - cs) + 1].detach().float().cpu().numpy()
        acc[cs:ce] += h
        cnt[cs:ce] += 1.0
        del out, inp, am, h
    return acc / cnt[:, None]


@torch.no_grad()
def encode_split_shard(sites_csv: Path, prot_seqs_json: Path, esm3b_dir: str,
                       cache_dir: Path, split: str, shard_id: int, num_shards: int):

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    df = pd.read_csv(sites_csv)
    prot_seqs = json.loads(prot_seqs_json.read_text(encoding="utf-8"))

    prot_to_rows = {}
    for i, r in enumerate(df.itertuples()):
        prot_to_rows.setdefault(r.protein_key, []).append((i, int(r.center) - 1, int(r.start) - 1, int(r.end)))

    all_pkeys = sorted(prot_to_rows.keys(), key=lambda pk: len(prot_seqs[pk]))
    my_pkeys = [pk for idx, pk in enumerate(all_pkeys) if idx % num_shards == shard_id]

    my_rows = []
    for pk in my_pkeys:
        for gi, c0, s0, e0 in prot_to_rows[pk]:
            my_rows.append(gi)
    N_loc = len(my_rows)
    gi_to_loc = {gi: loc for loc, gi in enumerate(my_rows)}

    np.save(cache_dir / f"{split}_s{shard_id}_gids.npy", np.array(my_rows, dtype=np.int64))
    mm_h35 = np.lib.format.open_memmap(cache_dir / f"{split}_s{shard_id}_h35.npy", mode="w+", dtype=np.float16, shape=(N_loc, WIN, 2560))
    mm_m35 = np.lib.format.open_memmap(cache_dir / f"{split}_s{shard_id}_mask35.npy", mode="w+", dtype=bool, shape=(N_loc, WIN))
    mm_fp = np.lib.format.open_memmap(cache_dir / f"{split}_s{shard_id}_fpool.npy", mode="w+", dtype=np.float16, shape=(N_loc, 4, 2560))
    mm_p9 = np.lib.format.open_memmap(cache_dir / f"{split}_s{shard_id}_pos9.npy", mode="w+", dtype=np.float32, shape=(N_loc, 9))

    tok = AutoTokenizer.from_pretrained(str(esm3b_dir), local_files_only=True)
    mod = EsmModel.from_pretrained(
        str(esm3b_dir), add_pooling_layer=False, torch_dtype=torch.float16, local_files_only=True,
    ).to(dev).eval()

    short_pks = [pk for pk in my_pkeys if len(prot_seqs[pk]) <= 400]
    long_pks = [pk for pk in my_pkeys if len(prot_seqs[pk]) > 400]

    def _fill_protein(pk: str, emb_full: np.ndarray):
        seq = prot_seqs[pk]
        L = len(seq)
        prot_mean = emb_full.mean(axis=0)
        for gi, c0, s0, e0 in prot_to_rows[pk]:
            loc = gi_to_loc[gi]
            h35 = np.zeros((WIN, 2560), dtype=np.float16)
            m35 = np.zeros((WIN,), dtype=bool)
            for p_idx in range(s0, e0):
                slot = HALF + (p_idx - c0)
                if 0 <= slot < WIN:
                    h35[slot] = emb_full[p_idx].astype(np.float16)
                    m35[slot] = True
            mm_h35[loc] = h35
            mm_m35[loc] = m35

            lo7, hi7 = max(0, c0 - 7), min(L, c0 + 8)
            lo64, hi64 = max(0, c0 - 64), min(L, c0 + 65)
            mm_fp[loc, 0] = emb_full[c0].astype(np.float16)
            mm_fp[loc, 1] = emb_full[lo7:hi7].mean(axis=0).astype(np.float16)
            mm_fp[loc, 2] = emb_full[lo64:hi64].mean(axis=0).astype(np.float16)
            mm_fp[loc, 3] = prot_mean.astype(np.float16)

            rp = c0 / max(L - 1, 1)
            mm_p9[loc] = _extract_pos9(seq, c0, L, c0, rp, 1)

    done_p = 0
    for st in range(0, len(short_pks), 3):
        b_pks = short_pks[st:st + 3]
        b_seqs = [_normalize_esm_seq(prot_seqs[pk]) for pk in b_pks]
        enc = tok(b_seqs, return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
        inp = enc["input_ids"].to(dev); am = enc["attention_mask"].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = mod(input_ids=inp, attention_mask=am, output_hidden_states=False, output_attentions=False)
        hs = out.last_hidden_state.detach().float().cpu().numpy()
        for bi, pk in enumerate(b_pks):
            Lp = len(b_seqs[bi])
            _fill_protein(pk, hs[bi, 1:Lp + 1])
        del out, inp, am, hs
        done_p += len(b_pks)
        if done_p % 150 < 3:
            print(f"  [ESM3B {split} shard {shard_id}] {done_p}/{len(my_pkeys)} proteins ({(time.time()-t0)/60:.1f}m)", flush=True)

    for pk in long_pks:
        emb = _encode_protein_full(prot_seqs[pk], tok, mod, dev, max_len=800, stride=650)
        _fill_protein(pk, emb)
        del emb
        done_p += 1
        if done_p % 100 == 0 or done_p == len(my_pkeys):
            print(f"  [ESM3B {split} shard {shard_id}] {done_p}/{len(my_pkeys)} proteins ({(time.time()-t0)/60:.1f}m)", flush=True)

    for mm in (mm_h35, mm_m35, mm_fp, mm_p9):
        mm.flush()
    del mod, tok
    gc.collect(); torch.cuda.empty_cache()
    print(f"[ESM3B {split} shard {shard_id}] DONE ({len(my_pkeys)} proteins, {N_loc} sites) in {(time.time()-t0)/60:.2f} min", flush=True)


def load_kmal_cache(cache_dir: Path, split: str, n_total: int, num_shards: int = 2):
    shards = []
    gid_to_shard = np.full((n_total, 2), -1, dtype=np.int64)
    pos9_all = np.zeros((n_total, 9), dtype=np.float32)
    for sid in range(num_shards):
        gids = np.load(cache_dir / f"{split}_s{sid}_gids.npy")
        p9 = np.load(cache_dir / f"{split}_s{sid}_pos9.npy")
        gid_to_shard[gids, 0] = sid
        gid_to_shard[gids, 1] = np.arange(len(gids), dtype=np.int64)
        pos9_all[gids] = p9
        shards.append(dict(
            h35=np.load(cache_dir / f"{split}_s{sid}_h35.npy", mmap_mode="r"),
            mask35=np.load(cache_dir / f"{split}_s{sid}_mask35.npy", mmap_mode="r"),
            fpool=np.load(cache_dir / f"{split}_s{sid}_fpool.npy", mmap_mode="r"),
        ))
    assert (gid_to_shard[:, 0] >= 0).all(), f"Missing rows in {split} shard cache!"
    return dict(shards=shards, gid_to_shard=gid_to_shard, pos9=pos9_all)


class BECANetKmal(nn.Module):

    def __init__(self, d: int = 256, token_mask_p: float = 0.06, dropout: float = 0.22):
        super().__init__()
        self.token_mask_p = token_mask_p
        self.proj_esm = nn.Sequential(nn.LayerNorm(2560), nn.Dropout(0.15), nn.Linear(2560, d), nn.GELU())
        self.csre = BioCSRE(d)
        self.fuse_gate = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.Sigmoid())
        self.fuse_proj = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        self.blocks = nn.ModuleList([MotifGradientBlock(d, heads=8, dropout=dropout) for _ in range(2)])
        self.head = CenterAttentionTaskHead(d, extra_ctx_dim=REL_CTX_DIM, dropout=0.28)

    def forward(self, h61, aa61, mask61, extra_ctx, return_attn: bool = False):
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
            lg, w = self.head(x, mask61, extra_ctx=extra_ctx, return_attn=True)
            return lg, w
        return self.head(x, mask61, extra_ctx=extra_ctx)


class KmalSiteDataset(Dataset):
    def __init__(self, df: pd.DataFrame, prot_seqs: dict, cache: dict, indices: np.ndarray,
                 pos9_scaler: StandardScaler, with_labels: bool = True):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.pkeys = df["protein_key"].astype(str).tolist()
        self.centers = df["center"].to_numpy(int) - 1
        self.starts = df["start"].to_numpy(int) - 1
        self.ends = df["end"].to_numpy(int)
        self.labels = df["label"].to_numpy(int)
        self.prot_seqs = prot_seqs
        self.cache = cache
        self.p_mean = pos9_scaler.mean_.astype(np.float32)
        self.p_scale = np.where(pos9_scaler.scale_ > 1e-6, pos9_scaler.scale_, 1.0).astype(np.float32)
        self.with_labels = with_labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        gi = int(self.indices[pos])
        seq = self.prot_seqs[self.pkeys[gi]]
        c0 = int(self.centers[gi]); s0 = int(self.starts[gi]); e0 = int(self.ends[gi])


        sid, loc = int(self.cache["gid_to_shard"][gi, 0]), int(self.cache["gid_to_shard"][gi, 1])
        sh = self.cache["shards"][sid]
        h61 = np.zeros((61, 2560), dtype=np.float16)
        aa61 = np.zeros(61, dtype=np.int64)
        mask61 = np.zeros(61, dtype=bool)
        offset0 = 30 - HALF
        h61[offset0:offset0 + WIN] = np.asarray(sh["h35"][loc], dtype=np.float16)
        m35 = np.asarray(sh["mask35"][loc], dtype=bool)
        mask61[offset0:offset0 + WIN] = m35
        for p_idx in range(s0, e0):
            slot = 30 + (p_idx - c0)
            if 0 <= slot < 61:
                aa61[slot] = AA_TO_ID.get(seq[p_idx].upper(), 21)

        fp = np.asarray(sh["fpool"][loc], dtype=np.float32)
        p9 = np.clip((np.asarray(self.cache["pos9"][gi], dtype=np.float32) - self.p_mean) / self.p_scale, -8.0, 8.0)

        extra_ctx = np.concatenate([_unit_vec(fp[0] - fp[3]), _unit_vec(fp[2]), _unit_vec(fp[3]), p9]).astype(np.float32)

        item = {
            "h61": torch.from_numpy(h61),
            "aa61": torch.from_numpy(aa61),
            "mask61": torch.from_numpy(mask61),
            "extra_ctx": torch.from_numpy(extra_ctx),
        }
        if self.with_labels:
            item["y"] = torch.tensor([float(self.labels[gi])], dtype=torch.float32)
            item["ymask"] = torch.tensor([1.0], dtype=torch.float32)
        return item


def compute_full_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.50) -> dict:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    sn = tp / max(1, tp + fn)
    sp = tn / max(1, tn + fp)
    bacc = 0.5 * (sn + sp)
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = 0.0 if denom == 0 else (tp * tn - fp * fn) / denom
    prec = 0.0 if (tp + fp) == 0 else tp / (tp + fp)
    f1 = 0.0 if (prec + sn) == 0 else 2.0 * prec * sn / (prec + sn)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    ap = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    kap = float(cohen_kappa_score(y_true, y_pred)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "ACC": float(acc), "BACC": float(bacc), "MCC": float(mcc), "Kappa": kap,
        "SN": float(sn), "SP": float(sp), "F1": float(f1), "Precision": float(prec),
        "AUROC": auc, "AUPRC": ap, "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


@torch.no_grad()
def predict_kmal(model, loader, dev, collect_attn: bool = False):
    model.eval()
    probs, attns = [], []
    for b in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if collect_attn:
                lg, w = model(b["h61"].to(dev), b["aa61"].to(dev), b["mask61"].to(dev), b["extra_ctx"].to(dev), return_attn=True)
                attns.append(w.float().cpu().numpy())
            else:
                lg = model(b["h61"].to(dev), b["aa61"].to(dev), b["mask61"].to(dev), b["extra_ctx"].to(dev))
        probs.append(torch.sigmoid(lg.float()).squeeze(-1).cpu().numpy())
    p_all = np.concatenate(probs, axis=0)
    if collect_attn:
        return p_all, np.concatenate(attns, axis=0)
    return p_all


def _get_exp_indices(exp_name: str, manifests: dict):
    if exp_name == "S1_Balanced":
        m = manifests["setting1"]
        tr_idx = np.array(m["train_pos"] + m["train_neg_1to1"], dtype=np.int64)
        te_idx = np.array(m["test_pos"] + m["test_neg_all"], dtype=np.int64)
        pw = 1.0
    elif exp_name == "S2_NoTrim":
        m = manifests["setting2"]
        tr_idx = np.array(m["train_pos"] + m["train_neg_1to1"], dtype=np.int64)
        te_idx = np.array(m["test_pos"] + m["test_neg_all"], dtype=np.int64)
        pw = 1.0
    elif exp_name.startswith("S3_"):
        ratio = float(exp_name.split("_1to")[1])
        m = manifests["setting3"]
        n_pos = len(m["train_pos"])
        n_neg = int(round(ratio * n_pos))
        tr_idx = np.array(m["train_pos"] + m["train_neg_shuf"][:n_neg], dtype=np.int64)
        te_idx = np.array(m["test_pos"] + m["test_neg_shuf"], dtype=np.int64)
        pw = math.sqrt(max(1.0, float(n_neg) / max(1.0, float(n_pos))))
    else:
        raise ValueError(f"Unknown exp_name: {exp_name}")
    return tr_idx, te_idx, pw


def train_fold(exp_name: str, fold: int, args):
    t0 = time.time()
    fdir = args.work / f"exp_{exp_name}" / f"fold_{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "test_probs.npz").is_file() and (fdir / "oof_probs.npz").is_file():
        return

    tr_df = pd.read_csv(args.data / "train_sites.csv")
    te_df = pd.read_csv(args.data / "test_sites.csv")
    prot_seqs = json.loads((args.data / "protein_seqs.json").read_text(encoding="utf-8"))
    manifests = json.loads((args.data / "kmal_manifests.json").read_text(encoding="utf-8"))
    tr_cache = load_kmal_cache(args.cache, "train", len(tr_df))
    te_cache = load_kmal_cache(args.cache, "test", len(te_df))

    exp_tr_all, exp_te_all, pw = _get_exp_indices(exp_name, manifests)
    folds_all = tr_df["Fold"].to_numpy(int)
    tr_idx = exp_tr_all[folds_all[exp_tr_all] != fold]
    va_idx = exp_tr_all[folds_all[exp_tr_all] == fold]
    y_va = tr_df.iloc[va_idx]["label"].to_numpy(int)

    pos9_sc = StandardScaler().fit(np.asarray(tr_cache["pos9"][tr_idx], dtype=np.float32))
    dev_gpu = torch.device("cuda")

    seed_all(42 + 10 * fold)
    tr_ld = DataLoader(KmalSiteDataset(tr_df, prot_seqs, tr_cache, tr_idx, pos9_sc, True),
                       batch_size=32, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(KmalSiteDataset(tr_df, prot_seqs, tr_cache, va_idx, pos9_sc, False),
                       batch_size=96, shuffle=False, num_workers=0, pin_memory=True)
    te_ld = DataLoader(KmalSiteDataset(te_df, prot_seqs, te_cache, exp_te_all, pos9_sc, False),
                       batch_size=96, shuffle=False, num_workers=0, pin_memory=True)

    model = BECANetKmal(d=256, token_mask_p=0.06, dropout=0.22).to(dev_gpu)
    ema = ModelEMA(model, decay=0.988)
    lr_head = 1.7e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=0.025)
    scaler = torch.amp.GradScaler("cuda")
    epochs = 8 if len(tr_idx) <= 10000 else 6

    best_score = -1e9
    best_st = None
    best_ep = 1
    best_va_p = None

    for ep in range(1, epochs + 1):
        model.train()
        for step, b in enumerate(tr_ld):
            prog = ((ep - 1) + (step + 1) / max(len(tr_ld), 1)) / epochs
            warm = min(1.0, ((ep - 1) * len(tr_ld) + step + 1) / max(len(tr_ld) * 0.6, 1.0))
            cos = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = lr_head * warm * cos
            opt.zero_grad(set_to_none=True)
            yb = b["y"].to(dev_gpu); ym = b["ymask"].to(dev_gpu)
            h61 = b["h61"].to(dev_gpu); aa61 = b["aa61"].to(dev_gpu)
            m61 = b["mask61"].to(dev_gpu); ex = b["extra_ctx"].to(dev_gpu)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg1 = model(h61, aa61, m61, ex)
                lg2 = model(h61, aa61, m61, ex)
                l1 = v9_multitask_loss(lg1, yb, ym, [pw], [1.0], smooth=0.02, rank_w=0.18)
                l2 = v9_multitask_loss(lg2, yb, ym, [pw], [1.0], smooth=0.02, rank_w=0.18)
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
            va_p = predict_kmal(model, va_ld, dev_gpu)
            vm = compute_full_metrics(y_va, va_p, thr=FIXED_THR)
            score = vm["MCC"] + 0.5 * vm["AUROC"]
            if score > best_score:
                best_score = score
                best_st = cur_st
                best_ep = ep
                best_va_p = va_p
            model.load_state_dict(tmp_st, strict=True)

    model.load_state_dict(best_st, strict=False)
    collect_attn = (exp_name == "S1_Balanced")
    if collect_attn:
        te_p, te_attn = predict_kmal(model, te_ld, dev_gpu, collect_attn=True)

        np.savez_compressed(fdir / "test_attns.npz", attn35=te_attn[:, 13:48].astype(np.float16))
    else:
        te_p = predict_kmal(model, te_ld, dev_gpu, collect_attn=False)

    np.savez_compressed(fdir / "oof_probs.npz", idx=va_idx, p=best_va_p.astype(np.float32), best_ep=best_ep)
    np.savez_compressed(fdir / "test_probs.npz", idx=exp_te_all, p=te_p.astype(np.float32))
    vm_best = compute_full_metrics(y_va, best_va_p, thr=FIXED_THR)
    print(f"[{exp_name:11s} | Fold {fold} | ep={best_ep} | pw={pw:.2f}] Val ACC={vm_best['ACC']:.4f} "
          f"MCC={vm_best['MCC']:.4f} AUROC={vm_best['AUROC']:.4f} AUPRC={vm_best['AUPRC']:.4f} ({(time.time()-t0)/60:.2f}m)", flush=True)

    del model, opt, scaler, ema, best_st
    gc.collect(); torch.cuda.empty_cache()


def evaluate_all(args):
    tr_df = pd.read_csv(args.data / "train_sites.csv")
    te_df = pd.read_csv(args.data / "test_sites.csv")
    manifests = json.loads((args.data / "kmal_manifests.json").read_text(encoding="utf-8"))

    summary_rows = []
    s3_rows = []
    out_probs = {}
    attn_profile = None

    for exp_name in ("S1_Balanced", "S2_NoTrim", "S3_1to1", "S3_1to2", "S3_1to3", "S3_1to4.5"):

        src_exp = "S1_Balanced" if exp_name == "S3_1to1" else exp_name
        edir = args.work / f"exp_{src_exp}"
        exp_tr_all, exp_te_all, pw = _get_exp_indices(src_exp, manifests)

        oof_map = {}
        te_p_sum = np.zeros(len(exp_te_all), dtype=np.float64)
        attn_sum = None
        for fold in range(1, 6):
            zo = np.load(edir / f"fold_{fold}" / "oof_probs.npz")
            zt = np.load(edir / f"fold_{fold}" / "test_probs.npz")
            for ii, pp in zip(zo["idx"], zo["p"]):
                oof_map[int(ii)] = float(pp)
            te_p_sum += zt["p"].astype(np.float64) / 5.0
            if exp_name == "S1_Balanced":
                za = np.load(edir / f"fold_{fold}" / "test_attns.npz")["attn35"].astype(np.float64)
                attn_sum = za / 5.0 if attn_sum is None else attn_sum + za / 5.0

        y_oof = tr_df.iloc[exp_tr_all]["label"].to_numpy(int)
        p_oof = np.array([oof_map[int(i)] for i in exp_tr_all], dtype=np.float64)
        m_oof = compute_full_metrics(y_oof, p_oof, thr=FIXED_THR)

        te_pos_map = {int(gi): pos for pos, gi in enumerate(exp_te_all)}
        out_probs[f"{exp_name}_te_idx"] = exp_te_all
        out_probs[f"{exp_name}_te_p"] = te_p_sum.astype(np.float32)

        if exp_name in ("S1_Balanced", "S2_NoTrim"):
            m_key = "setting1" if exp_name == "S1_Balanced" else "setting2"
            pos_ids = manifests[m_key]["test_pos"]
            neg_off_ids = manifests[m_key]["test_neg_official"]
            neg_all_ids = manifests[m_key]["test_neg_all"]


            off_ids = pos_ids + neg_off_ids
            off_pos = [te_pos_map[i] for i in off_ids]
            y_off = te_df.iloc[off_ids]["label"].to_numpy(int)
            p_off = te_p_sum[off_pos]
            m_off = compute_full_metrics(y_off, p_off, thr=FIXED_THR)
            summary_rows.append({"Experiment": exp_name, "Eval_Protocol": "Official_Balanced_1to1 (seed=42)", "N_Test": len(off_ids), **m_off})


            ov_mask = (te_df.iloc[off_ids]["Is_Seq_Overlap_Train"].to_numpy(int) == 0)
            m_noov = compute_full_metrics(y_off[ov_mask], p_off[ov_mask], thr=FIXED_THR)
            summary_rows.append({"Experiment": exp_name, "Eval_Protocol": "Strict_0SeqOverlap_Subset", "N_Test": int(ov_mask.sum()), **m_noov})


            rng = np.random.default_rng(42)
            pos_arr = np.array([te_pos_map[i] for i in pos_ids], dtype=int)
            neg_arr = np.array([te_pos_map[i] for i in neg_all_ids], dtype=int)
            rep_ms = []
            for _ in range(100):
                pick = rng.choice(neg_arr, size=len(pos_arr), replace=False)
                sel = np.concatenate([pos_arr, pick])
                ys = np.concatenate([np.ones(len(pos_arr), dtype=int), np.zeros(len(pick), dtype=int)])
                rep_ms.append(compute_full_metrics(ys, te_p_sum[sel], thr=FIXED_THR))
            rep_row = {"Experiment": exp_name, "Eval_Protocol": "100x_Balanced_Test (Mean)", "N_Test": 2 * len(pos_arr)}
            sd_row = {"Experiment": exp_name, "Eval_Protocol": "100x_Balanced_Test (SD)", "N_Test": 2 * len(pos_arr)}
            for k in ("ACC", "BACC", "MCC", "Kappa", "SN", "SP", "F1", "Precision", "AUROC", "AUPRC"):
                vals = [d[k] for d in rep_ms]
                rep_row[k] = float(np.mean(vals))
                sd_row[k] = float(np.std(vals, ddof=1))
            summary_rows.extend([rep_row, sd_row])


            summary_rows.append({"Experiment": exp_name, "Eval_Protocol": "5Fold_ProteinGroup_OOF_CV", "N_Test": len(exp_tr_all), **m_oof})

            print(f"\n=== {exp_name} ===", flush=True)
            print(f"  5-Fold OOF CV   (N={len(exp_tr_all)}): ACC={m_oof['ACC']:.4f} MCC={m_oof['MCC']:.4f} AUROC={m_oof['AUROC']:.4f} AUPRC={m_oof['AUPRC']:.4f} F1={m_oof['F1']:.4f}", flush=True)
            print(f"  Official Test   (N={len(off_ids)}): ACC={m_off['ACC']:.4f} MCC={m_off['MCC']:.4f} AUROC={m_off['AUROC']:.4f} AUPRC={m_off['AUPRC']:.4f} F1={m_off['F1']:.4f} Kappa={m_off['Kappa']:.4f} SN={m_off['SN']:.4f} SP={m_off['SP']:.4f}", flush=True)
            print(f"  Strict 0-Ovlp   (N={int(ov_mask.sum())}): ACC={m_noov['ACC']:.4f} MCC={m_noov['MCC']:.4f} AUROC={m_noov['AUROC']:.4f} AUPRC={m_noov['AUPRC']:.4f}", flush=True)
            print(f"  100x Balanced   (N={2*len(pos_arr)}): ACC={rep_row['ACC']:.4f}±{sd_row['ACC']:.4f} MCC={rep_row['MCC']:.4f}±{sd_row['MCC']:.4f} AUROC={rep_row['AUROC']:.4f}±{sd_row['AUROC']:.4f} AUPRC={rep_row['AUPRC']:.4f}±{sd_row['AUPRC']:.4f}", flush=True)

            if exp_name == "S1_Balanced" and attn_sum is not None:
                attn_off = attn_sum[off_pos]
                attn_profile = {
                    "pos_mean_35": [round(float(x), 6) for x in attn_off[y_off == 1].mean(axis=0)],
                    "neg_mean_35": [round(float(x), 6) for x in attn_off[y_off == 0].mean(axis=0)],
                }
        else:

            m3 = manifests["setting3"]
            pos_arr = np.array([te_pos_map[i] for i in m3["test_pos"]], dtype=int)
            neg_all_arr = np.array([te_pos_map[i] for i in m3["test_neg_shuf"]], dtype=int)
            n_neg_1to8 = 8 * len(pos_arr)


            sel_1to8 = np.concatenate([pos_arr, neg_all_arr[:n_neg_1to8]])
            y_1to8 = np.concatenate([np.ones(len(pos_arr), dtype=int), np.zeros(n_neg_1to8, dtype=int)])
            m_1to8 = compute_full_metrics(y_1to8, te_p_sum[sel_1to8], thr=FIXED_THR)
            s3_rows.append({"Setting": exp_name, "Test_Ratio": "1:8 (seed=42, Table 1 Match)", "N_Test": len(sel_1to8), **m_1to8})


            rng = np.random.default_rng(42)
            r10 = []
            for _ in range(10):
                pick = rng.choice(neg_all_arr, size=n_neg_1to8, replace=False)
                sel = np.concatenate([pos_arr, pick])
                r10.append(compute_full_metrics(y_1to8, te_p_sum[sel], thr=FIXED_THR))
            r10_mean = {"Setting": exp_name, "Test_Ratio": "1:8 (10x Mean)", "N_Test": len(sel_1to8)}
            for k in ("ACC", "BACC", "MCC", "Kappa", "SN", "SP", "F1", "Precision", "AUROC", "AUPRC"):
                r10_mean[k] = float(np.mean([d[k] for d in r10]))
            s3_rows.append(r10_mean)


            sel_full = np.concatenate([pos_arr, neg_all_arr])
            y_full = np.concatenate([np.ones(len(pos_arr), dtype=int), np.zeros(len(neg_all_arr), dtype=int)])
            m_full = compute_full_metrics(y_full, te_p_sum[sel_full], thr=FIXED_THR)
            s3_rows.append({"Setting": exp_name, "Test_Ratio": "1:30.2 (Full Natural Test)", "N_Test": len(sel_full), **m_full})

            print(f"  [{exp_name:9s} | Test 1:8  ] BACC={m_1to8['BACC']*100:.2f}% AUROC={m_1to8['AUROC']:.4f} AUPRC={m_1to8['AUPRC']:.4f} MCC={m_1to8['MCC']:.4f} Kappa={m_1to8['Kappa']:.4f} SN={m_1to8['SN']*100:.2f}% SP={m_1to8['SP']*100:.2f}% F1={m_1to8['F1']:.4f}", flush=True)
            print(f"  [{exp_name:9s} | Test 1:30 ] BACC={m_full['BACC']*100:.2f}% AUROC={m_full['AUROC']:.4f} AUPRC={m_full['AUPRC']:.4f} MCC={m_full['MCC']:.4f} F1={m_full['F1']:.4f}", flush=True)

    df_s12 = pd.DataFrame(summary_rows)
    df_s3 = pd.DataFrame(s3_rows)
    for base in (args.work, args.work.parent):
        df_s12.to_csv(base / "kmal_setting12_results.csv", index=False)
        df_s3.to_csv(base / "kmal_setting3_imbalanced_results.csv", index=False)
        np.savez_compressed(base / "kmal_test_probs.npz", **out_probs)
        if attn_profile is not None:
            (base / "kmal_s1_attention_profile.json").write_text(json.dumps(attn_profile, indent=2), encoding="utf-8")


def run_preflight():
    print("=== KAT-NET++ BIOCLEAN (FROZEN ESM-2 3B) KMAL EXTERNAL PREFLIGHT ===", flush=True)
    dev = torch.device("cuda")
    m = BECANetKmal(d=256).to(dev)
    n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    B = 4
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg = m(torch.randn((B, 61, 2560), dtype=torch.float16, device=dev),
               torch.randint(1, 21, (B, 61), device=dev),
               torch.ones((B, 61), dtype=torch.bool, device=dev),
               torch.randn((B, REL_CTX_DIM), dtype=torch.float32, device=dev))
        lg.pow(2).mean().backward()
    assert torch.isfinite(lg).all() and lg.shape == (B, 1)
    print(f"  [OK] BECANetKmal trainable_params={n_p:,}", flush=True)
    del m, lg
    gc.collect(); torch.cuda.empty_cache()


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
    prepare_kmal_manifests(args.raw_json, args.data)


    for split in ("train", "test"):
        done_mk = args.cache / f"{split}_kmal_esm3b.done"
        if not done_mk.is_file():
            print(f"\n=== PHASE 1 ({split.upper()}): Sequence-First Frozen ESM-2 3B Encoding ===", flush=True)
            bc = [sys.executable, script_path, "--stage", "cache_shard", "--split", split,
                  "--work", str(args.work), "--data", str(args.data), "--cache", str(args.cache),
                  "--esm3b", str(args.esm3b), "--raw-json", str(args.raw_json), "--num-shards", "2"]
            run_pair(bc + ["--shard-id", "0"], bc + ["--shard-id", "1"])
            done_mk.write_text("ok", encoding="utf-8")

    print("\n=== PHASE 2: Training ALL Kmal Settings (S1, S2, S3 1:2..1:4.5; S3_1to1 reuses S1!) ===", flush=True)
    for exp_name in ("S1_Balanced", "S2_NoTrim", "S3_1to2", "S3_1to3", "S3_1to4.5"):
        print(f"\n--- Running {exp_name} ---", flush=True)
        bc = [sys.executable, script_path, "--stage", "folds", "--exp", exp_name,
              "--work", str(args.work), "--data", str(args.data), "--cache", str(args.cache),
              "--esm3b", str(args.esm3b), "--raw-json", str(args.raw_json)]
        run_pair(bc + ["--fold-list", "1,3,5"], bc + ["--fold-list", "2,4"])

    print("\n=== PHASE 3: Final Evaluation (Fixed tau=0.50, Zero OOF Tuning) ===", flush=True)
    evaluate_all(args)
    print(f"\n=== KMAL EXTERNAL BENCHMARK COMPLETE in {(time.time()-t0)/60:.2f} min ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "cache_shard", "folds", "eval"), default="all")
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--exp", type=str, default="S1_Balanced")
    ap.add_argument("--fold-list", type=str, default="")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--esm3b", type=Path, required=True)
    ap.add_argument("--raw-json", type=Path, required=True)
    args = ap.parse_args()

    if args.stage == "cache_shard":
        encode_split_shard(
            args.data / f"{args.split}_sites.csv",
            args.data / "protein_seqs.json",
            str(args.esm3b), args.cache, args.split, args.shard_id, args.num_shards,
        )
    elif args.stage == "folds":
        for fk in [int(x.strip()) for x in args.fold_list.split(",") if x.strip()]:
            train_fold(args.exp, fk, args)
    elif args.stage == "eval":
        evaluate_all(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
