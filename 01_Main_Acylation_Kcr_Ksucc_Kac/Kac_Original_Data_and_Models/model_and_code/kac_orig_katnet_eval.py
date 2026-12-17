import argparse
import concurrent.futures
import copy
import gc
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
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
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, EsmModel


TASKS = ("Kcr", "Ksucc", "Kac")
LABELS = ("Kcr_Label", "Ksucc_Label", "Kac_Label")
KAC_IDX = 2
N_TASKS = 3
HIDDEN = 64
LPE_DIM = 8

AA_PHYS = {
    "A": [1.8, 0, 0, 0], "R": [-4.5, 1, 1, 0], "N": [-3.5, 0, 0.2, 0],
    "D": [-3.5, -1, 0.2, 0], "C": [2.5, 0, 0.1, 0], "Q": [-3.5, 0, 0.5, 0],
    "E": [-3.5, -1, 0.5, 0], "G": [-0.4, 0, -1, 0], "H": [-3.2, 0.5, 0.5, 1],
    "I": [4.5, 0, 0.6, 0], "L": [3.8, 0, 0.6, 0], "K": [-3.9, 1, 0.8, 0],
    "M": [1.9, 0, 0.6, 0], "F": [2.8, 0, 0.8, 1], "P": [-1.6, 0, 0.1, 0],
    "S": [-0.8, 0, -0.5, 0], "T": [-0.7, 0, 0.1, 0], "W": [-0.9, 0, 1.5, 1],
    "Y": [-1.3, 0, 1, 1], "V": [4.2, 0, 0.4, 0], "X": [0, 0, 0, 0],
}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}


DISTO_EDGES = np.linspace(2.3125, 21.6875, 63, dtype=np.float32)
DISTO_CENTERS = np.concatenate([
    np.array([2.15625], dtype=np.float32),
    0.5 * (DISTO_EDGES[:-1] + DISTO_EDGES[1:]),
    np.array([22.5], dtype=np.float32),
])

UNIPROT_RE = re.compile(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$")


def norm_prot(uid: str) -> str:
    s = str(uid).strip().split(";")[0].split("-")[0].strip()
    return s


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def phys_features(seq: str):
    return torch.tensor(
        [AA_PHYS.get(x.upper(), AA_PHYS["X"]) for x in seq],
        dtype=torch.float32,
    )


class SoftPromptAdapter(nn.Module):
    def __init__(self, dim=1280, n=3):
        super().__init__()
        self.n = n
        self.prompt = nn.Parameter(torch.randn(1, n * 2, dim))
        nn.init.xavier_uniform_(self.prompt)

    def forward(self, x):
        p = self.prompt.expand(x.size(0), -1, -1)
        return torch.cat((p[:, :self.n], x, p[:, self.n:]), dim=1), self.n


class ChemoSpatialEmbedding(nn.Module):
    def __init__(self, dim=64, sigma=3.0):
        super().__init__()
        self.phys = nn.Sequential(nn.Linear(4, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))
        self.sigma = nn.Parameter(torch.tensor(float(sigma)))
        self.rel_pos = nn.Embedding(401, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, center):
        B, L, _ = x.shape
        pos = torch.arange(L, device=x.device).float().unsqueeze(0).expand(B, -1)
        rel = pos - center.unsqueeze(1).float()
        w = torch.exp(-(rel ** 2) / (2 * self.sigma ** 2)).unsqueeze(-1)
        idx = torch.clamp((rel + 200).long(), 0, 400)
        return self.norm(self.phys(x) * w + self.rel_pos(idx))


class MambaBlock(nn.Module):
    def __init__(self, d_model=64, d_state=16, d_conv=4, expand=2, dropout=0.2):
        super().__init__()
        self.inner = expand * d_model
        self.rank = math.ceil(self.inner / 16)
        self.state = d_state

        self.in_proj = nn.Linear(d_model, self.inner * 2, bias=False)
        self.conv = nn.Conv1d(
            self.inner, self.inner, d_conv,
            groups=self.inner, padding=d_conv - 1
        )
        self.x_proj = nn.Linear(self.inner, self.rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.rank, self.inner)
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.inner, 1))
        )
        self.D = nn.Parameter(torch.ones(self.inner))
        self.out_proj = nn.Linear(self.inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L, _ = x.shape
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv(u.transpose(1, 2))[:, :, :L].transpose(1, 2))

        dt, b, c = torch.split(
            self.x_proj(u),
            [self.rank, self.state, self.state],
            dim=-1,
        )
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log)

        h = torch.zeros(B, self.inner, self.state, device=x.device)
        outputs = []

        for i in range(L):
            dti = dt[:, i].unsqueeze(-1)
            h = (
                torch.exp(dti * A) * h
                + (dti * b[:, i].unsqueeze(1)) * u[:, i].unsqueeze(-1)
            )
            outputs.append((h * c[:, i].unsqueeze(1)).sum(-1))

        y = (torch.stack(outputs, dim=1) + u * self.D) * F.silu(z)
        return x + self.dropout(self.out_proj(y))


class CenterAnchoredMamba(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1280 + HIDDEN, HIDDEN)
        self.norm1 = nn.LayerNorm(HIDDEN)
        self.layers = nn.ModuleList([MambaBlock() for _ in range(2)])
        self.norm2 = nn.LayerNorm(HIDDEN)

    def forward(self, esm, csre, prompt_len):
        L = csre.size(1)
        csre = F.pad(csre, (0, 0, prompt_len, prompt_len))
        x = self.norm1(self.proj(torch.cat((esm, csre), dim=-1)))

        for layer in self.layers:
            x = (layer(x) + layer(x.flip(1)).flip(1)) / 2

        return self.norm2(x[:, prompt_len:prompt_len + L])


class EGNNLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Linear(HIDDEN * 2 + 16 + 1, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.SiLU(),
        )
        self.att = nn.Sequential(nn.Linear(HIDDEN, 1), nn.Sigmoid())
        self.node = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
        )
        self.coord = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, 1, bias=False),
        )

    def forward(self, h, x, edge_attr, pae_weight):
        B, N, _ = h.shape
        diff = x.unsqueeze(2) - x.unsqueeze(1)
        radial = (diff ** 2).sum(-1, keepdim=True)

        hi = h.unsqueeze(2).expand(B, N, N, -1)
        hj = h.unsqueeze(1).expand(B, N, N, -1)

        m = self.edge(torch.cat((hi, hj, radial, edge_attr), dim=-1)) * pae_weight
        agg = (m * self.att(m)).sum(2)

        h = h + self.node(torch.cat((h, agg), dim=-1))
        x = x + (diff * self.coord(m)).sum(2)
        return h, x


class StructureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_embed = nn.Linear(5 + LPE_DIM, HIDDEN)
        self.disto_embed = nn.Linear(64, 16)
        self.pae_scale = nn.Parameter(torch.tensor(0.1))
        self.layers = nn.ModuleList([EGNNLayer() for _ in range(2)])
        self.norm = nn.LayerNorm(HIDDEN)

    @staticmethod
    def laplacian_pe(coords):
        B, N, _ = coords.shape
        dist = torch.cdist(coords, coords)
        k = min(7, N)
        idx = torch.topk(dist, k=k, largest=False).indices

        adj = torch.zeros(B, N, N, device=coords.device)
        bi = torch.arange(B, device=coords.device).view(-1, 1, 1)
        ni = torch.arange(N, device=coords.device).view(1, -1, 1)
        adj[bi, ni, idx] = 1
        adj = ((adj + adj.transpose(1, 2)) > 0).float()

        d = torch.diag_embed((adj.sum(-1) + 1e-6).pow(-0.5))
        eye = torch.eye(N, device=coords.device).unsqueeze(0)
        lap = eye - d @ adj @ d + 1e-6 * eye

        try:
            vec = torch.linalg.eigh(lap).eigenvectors[:, :, 1:LPE_DIM + 1]
        except RuntimeError:
            vec = torch.zeros(B, N, 0, device=coords.device)

        return F.pad(vec, (0, max(0, LPE_DIM - vec.size(-1))))

    def forward(self, struct):
        coords, plddt, rsa, ss, pae, disto = struct

        node = torch.cat(
            (plddt.unsqueeze(-1), rsa.unsqueeze(-1), ss, self.laplacian_pe(coords)),
            dim=-1,
        )
        h = F.gelu(self.node_embed(node))
        edge = F.gelu(self.disto_embed(disto))
        pae_weight = torch.exp(-pae * self.pae_scale.abs()).unsqueeze(-1)

        x = coords
        for layer in self.layers:
            h, x = layer(h, x, edge, pae_weight)

        return self.norm(h)


class HyperbolicRouting(nn.Module):
    def __init__(self, c_init=2.0):
        super().__init__()
        self.task_anchors = nn.Parameter(torch.randn(N_TASKS, HIDDEN))
        nn.init.xavier_uniform_(self.task_anchors)

        self.c_raw = nn.Parameter(
            torch.tensor([np.log(np.exp(c_init) - 1)], dtype=torch.float32)
        )
        self.geo_scale = nn.Parameter(torch.tensor(1.0))

        self.Wq = nn.Linear(HIDDEN, HIDDEN)
        self.Wk = nn.Linear(HIDDEN, HIDDEN)
        self.Wv = nn.Linear(HIDDEN, HIDDEN)
        self.proj_struct = nn.Linear(HIDDEN, HIDDEN)

        self.gate = nn.Sequential(nn.Linear(HIDDEN * 2, HIDDEN), nn.Sigmoid())
        self.out = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU(),
            nn.Dropout(0.2),
        )

    @property
    def c(self):
        return F.softplus(self.c_raw) + 1e-5

    def hyp_dist(self, x, y):
        x2 = x.norm(dim=-1, keepdim=True).pow(2)
        y2 = y.norm(dim=-1, keepdim=True).pow(2)
        d2 = (x - y).norm(dim=-1, keepdim=True).pow(2)

        denom = torch.clamp((1 - self.c * x2) * (1 - self.c * y2), min=1e-5)
        z = torch.clamp(1 + self.c * (2 * d2 / denom), min=1 + 1e-6)
        return torch.acosh(z) / torch.sqrt(self.c)

    def forward(self, seq, struct, center):
        B = seq.size(0)
        bi = torch.arange(B, device=seq.device)

        p = self.proj_struct(struct)
        n = p.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        z = torch.tanh(torch.sqrt(self.c) * n) / (torch.sqrt(self.c) * n) * p

        center_z = z[bi, center].unsqueeze(1)
        d_hyp = self.hyp_dist(z, center_z)

        center_seq = seq[bi, center].unsqueeze(1)
        query = center_seq + self.task_anchors.unsqueeze(0)

        q = self.Wq(query)
        k = self.Wk(struct)
        v = self.Wv(struct)

        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(HIDDEN)
        att = F.softmax(att - d_hyp.transpose(1, 2) * self.geo_scale, dim=-1)

        context = torch.matmul(att, v)
        combined = torch.cat((query, context), dim=-1)
        gate = self.gate(combined)
        fused = gate * query + (1 - gate) * context

        return self.out(torch.cat((query, fused), dim=-1)) + query


class KATNet(nn.Module):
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
        esm = self.esm2(input_ids=ids, attention_mask=mask).last_hidden_state

        if self.training:
            esm = esm + torch.randn_like(esm) * 0.002

        L = phys.size(1)
        esm = esm[:, 1:L + 1]

        esm, prompt_len = self.prompt_adapter(esm)
        csre = self.csre_embedding(phys, center)
        seq = self.seq_encoder(esm, csre, prompt_len)
        struct = self.struct_encoder(struct)
        features = self.fusion_module(seq, struct, center)

        logits = torch.cat(
            [head(features[:, i]) for i, head in enumerate(self.task_heads)],
            dim=-1,
        )
        return logits


class MaskedAsymmetricLoss(nn.Module):
    def __init__(self, gamma_pos=0.0, gamma_neg=2.0, clip=0.05):
        super().__init__()
        self.gp = gamma_pos
        self.gn = gamma_neg
        self.clip = clip
        self.log_vars = nn.Parameter(torch.zeros(N_TASKS))

    def forward(self, logits, targets):
        total = logits.new_tensor(0.0)
        log_vars = self.log_vars.clamp(-1.5, 2.0)

        for t in range(N_TASKS):
            valid = targets[:, t] != -1
            if not valid.any():
                continue

            y = targets[valid, t]
            p = torch.sigmoid(logits[valid, t])

            pos = -y * (1 - p).pow(self.gp) * torch.log(p + 1e-8)
            pn = torch.clamp(p - self.clip, min=0.0)
            neg = -(1 - y) * pn.pow(self.gn) * torch.log(1 - p + 1e-8)

            loss = (pos + neg).mean()
            precision = torch.exp(-log_vars[t])
            total += 0.5 * precision * loss + log_vars[t]

        return total


def build_esm(source: str, policy: str = "embedding_only"):
    esm = EsmModel.from_pretrained(source)
    esm.encoder.layer = esm.encoder.layer[:6]

    if policy == "embedding_only":
        for p in esm.embeddings.parameters():
            p.requires_grad = False
        for layer in esm.encoder.layer:
            for p in layer.parameters():
                p.requires_grad = True
    elif policy == "all":
        for p in esm.parameters():
            p.requires_grad = False
    else:
        for p in esm.parameters():
            p.requires_grad = True

    return esm


def _http_get(url: str, timeout: int = 25, retries: int = 3) -> bytes:
    last_err = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KATNetRepro/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            last_err = e
            time.sleep(0.6 * (k + 1))
        except Exception as e:
            last_err = e
            time.sleep(0.6 * (k + 1))
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def _kabsch_sander_ss(N_xyz: np.ndarray, CA_xyz: np.ndarray, C_xyz: np.ndarray, O_xyz: np.ndarray, seq: str) -> np.ndarray:

    L = len(seq)
    ss = np.zeros((L, 3), dtype=np.float32)
    ss[:, 2] = 1.0
    if L < 5:
        return ss


    H_xyz = np.copy(N_xyz)
    valid_h = np.zeros(L, dtype=bool)
    for i in range(1, L):
        if seq[i] == "P":
            continue
        v1 = N_xyz[i] - C_xyz[i - 1]
        v2 = N_xyz[i] - CA_xyz[i]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-4 or n2 < 1e-4:
            continue
        u = v1 / n1 + v2 / n2
        nu = np.linalg.norm(u)
        if nu < 1e-4:
            continue
        H_xyz[i] = N_xyz[i] + 1.01 * (u / nu)
        valid_h[i] = True


    CA_dist = np.linalg.norm(CA_xyz[:, None, :] - CA_xyz[None, :, :], axis=-1)
    hb = np.zeros((L, L), dtype=bool)

    blk = 256
    for j0 in range(0, L, blk):
        j1 = min(L, j0 + blk)
        sub_ca = CA_dist[j0:j1, :]


        r_on = np.linalg.norm(N_xyz[j0:j1, None, :] - O_xyz[None, :, :], axis=-1).clip(0.5, None)
        r_ch = np.linalg.norm(H_xyz[j0:j1, None, :] - C_xyz[None, :, :], axis=-1).clip(0.5, None)
        r_oh = np.linalg.norm(H_xyz[j0:j1, None, :] - O_xyz[None, :, :], axis=-1).clip(0.5, None)
        r_cn = np.linalg.norm(N_xyz[j0:j1, None, :] - C_xyz[None, :, :], axis=-1).clip(0.5, None)
        E = 27.888 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn)

        js = np.arange(j0, j1)[:, None]
        is_ = np.arange(L)[None, :]
        mask = (np.abs(js - is_) >= 2) & (sub_ca < 11.0) & valid_h[j0:j1, None]
        hb[j0:j1, :] = mask & (E < -0.5)


    is_helix = np.zeros(L, dtype=bool)
    for k in (4, 3, 5):
        if L <= k + 1:
            continue
        turn = np.array([hb[i + k, i] for i in range(L - k)], dtype=bool)
        for i in range(len(turn) - 1):
            if turn[i] and turn[i + 1]:
                is_helix[i + 1:i + k + 1] = True


    is_strand = np.zeros(L, dtype=bool)
    for i in range(1, L - 1):


        cand = np.nonzero(CA_dist[i] < 8.5)[0]
        for j in cand:
            if j <= i + 2 or j >= L - 1:
                continue
            anti = (hb[i, j] and hb[j, i]) or (hb[i + 1, j - 1] and hb[j + 1, i - 1])
            para = (hb[i, j - 1] and hb[j + 1, i]) or (hb[j, i - 1] and hb[i + 1, j])
            if anti or para:
                is_strand[i] = True
                is_strand[j] = True

    ss[is_strand] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ss[is_helix] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return ss


def _compute_rsa_from_pdb(pdb_text: str, seq: str, ca_xyz: np.ndarray) -> np.ndarray:

    L = len(seq)
    try:
        import io
        from Bio.PDB import PDBParser
        from Bio.PDB.SASA import ShrakeRupley

        parser = PDBParser(QUIET=True)
        struct = parser.get_structure("p", io.StringIO(pdb_text))
        model = next(struct.get_models())
        sr = ShrakeRupley(n_points=50)
        sr.compute(model, level="R")
        rsas = []
        for chain in model:
            for res in chain:
                if res.id[0] != " " or "CA" not in res:
                    continue
                aa = AA3_TO_1.get(res.get_resname().strip(), "A")
                sasa = float(getattr(res, "sasa", 0.0))
                rsas.append(min(1.0, max(0.0, sasa / MAX_ASA.get(aa, 180.0))))
        if len(rsas) == L:
            return np.asarray(rsas, dtype=np.float32)
    except Exception:
        pass


    d = np.linalg.norm(ca_xyz[:, None, :] - ca_xyz[None, :, :], axis=-1)
    cn = (d < 10.0).sum(axis=-1).astype(np.float32) - 1.0
    return np.clip(1.0 - cn / 22.0, 0.0, 1.0).astype(np.float32)


def _parse_afdb_pdb(pdb_text: str):

    res_atoms = {}
    res_order = []
    res_name = {}
    res_bfac = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom = line[12:16].strip()
        if atom not in ("N", "CA", "C", "O", "CB"):
            continue
        resn = line[17:20].strip()
        resi = int(line[22:26].strip())
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        bf = float(line[60:66])
        if resi not in res_atoms:
            res_atoms[resi] = {}
            res_order.append(resi)
            res_name[resi] = resn
        res_atoms[resi][atom] = np.array([x, y, z], dtype=np.float32)
        if atom == "CA":
            res_bfac[resi] = bf

    seq_chars, resnums, ca, cb, n_a, c_a, o_a, plddt = [], [], [], [], [], [], [], []
    for ri in res_order:
        atoms = res_atoms[ri]
        if "CA" not in atoms:
            continue
        aa = AA3_TO_1.get(res_name[ri], "X")
        seq_chars.append(aa)
        resnums.append(ri)
        ca_v = atoms["CA"]
        ca.append(ca_v)
        cb.append(atoms.get("CB", ca_v))
        n_a.append(atoms.get("N", ca_v))
        c_a.append(atoms.get("C", ca_v))
        o_a.append(atoms.get("O", ca_v))
        plddt.append(res_bfac.get(ri, 50.0))

    seq = "".join(seq_chars)
    return (
        seq,
        np.asarray(resnums, dtype=np.int32),
        np.asarray(ca, dtype=np.float32),
        np.asarray(cb, dtype=np.float32),
        np.asarray(n_a, dtype=np.float32),
        np.asarray(c_a, dtype=np.float32),
        np.asarray(o_a, dtype=np.float32),
        np.asarray(plddt, dtype=np.float32),
    )


def _parse_afdb_pae(pae_bytes: bytes, L: int) -> np.ndarray:
    if not pae_bytes:
        return np.full((L, L), 15.0, dtype=np.float16)
    data = json.loads(pae_bytes.decode("utf-8"))
    if isinstance(data, list) and data:
        obj = data[0]
    else:
        obj = data
    if "predicted_aligned_error" in obj:
        arr = np.asarray(obj["predicted_aligned_error"], dtype=np.float32)
        if arr.shape[0] >= L and arr.shape[1] >= L:
            return arr[:L, :L].astype(np.float16)
    if "residue1" in obj and "residue2" in obj and "distance" in obj:
        r1 = np.asarray(obj["residue1"], dtype=np.int32) - 1
        r2 = np.asarray(obj["residue2"], dtype=np.int32) - 1
        dist = np.asarray(obj["distance"], dtype=np.float32)
        mat = np.full((L, L), 15.0, dtype=np.float32)
        m = (r1 >= 0) & (r1 < L) & (r2 >= 0) & (r2 < L)
        mat[r1[m], r2[m]] = dist[m]
        return mat.astype(np.float16)
    return np.full((L, L), 15.0, dtype=np.float16)


def fetch_afdb_protein(acc: str, cache_dir: Path):

    meta_file = cache_dir / f"{acc}_meta.json"
    if meta_file.exists():
        entries = json.loads(meta_file.read_text(encoding="utf-8"))
    else:
        raw = _http_get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}")
        if not raw:
            meta_file.write_text("[]", encoding="utf-8")
            return acc, []
        entries = json.loads(raw.decode("utf-8"))
        if not isinstance(entries, list):
            entries = [entries]
        meta_file.write_text(json.dumps(entries), encoding="utf-8")

    frags = []
    for idx, ent in enumerate(entries):
        pdb_url = ent.get("pdbUrl")
        pae_url = ent.get("paeDocUrl")
        if not pdb_url:
            continue
        pdb_f = cache_dir / f"{acc}_f{idx}.pdb"
        pae_f = cache_dir / f"{acc}_f{idx}_pae.json"
        if not pdb_f.exists():
            b = _http_get(pdb_url)
            if not b:
                continue
            pdb_f.write_bytes(b)
        if pae_url and not pae_f.exists():
            b = _http_get(pae_url)
            if b:
                pae_f.write_bytes(b)

        pdb_text = pdb_f.read_text(encoding="utf-8", errors="ignore")
        seq, resnums, ca, cb, n_a, c_a, o_a, plddt = _parse_afdb_pdb(pdb_text)
        if len(seq) == 0:
            continue
        rsa = _compute_rsa_from_pdb(pdb_text, seq, ca)
        ss = _kabsch_sander_ss(n_a, ca, c_a, o_a, seq)
        pae = _parse_afdb_pae(pae_f.read_bytes() if pae_f.exists() else b"", len(seq))
        frags.append({
            "uniprotStart": int(ent.get("uniprotStart", 1)),
            "uniprotEnd": int(ent.get("uniprotEnd", len(seq))),
            "seq": seq,
            "ca": ca,
            "cb": cb,
            "plddt": plddt,
            "rsa": rsa,
            "ss": ss,
            "pae": pae,
        })
    return acc, frags


def fetch_all_afdb(accs: list, cache_dir: Path) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = {}
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch_afdb_protein, a, cache_dir) for a in sorted(accs)]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                acc, frags = fut.result()
                if frags:
                    out[acc] = frags
                    ok += 1
            except Exception as e:
                print(f"  [AFDB warn] {e}", flush=True)
            if i % 50 == 0 or i == len(futs):
                print(f"  [AFDB] {i}/{len(futs)} proteins fetched ({ok} matched, {time.time()-t0:.1f}s)", flush=True)
    return out


def compute_distogram_64_torch(cb_xyz: torch.Tensor, pae: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:

    B, L, _ = cb_xyz.shape
    centers = torch.from_numpy(DISTO_CENTERS).to(device=cb_xyz.device, dtype=torch.float32)
    d = torch.cdist(cb_xyz, cb_xyz).clamp(max=22.5)
    sigma = (0.45 + 0.12 * pae).clamp(0.45, 3.0)
    z = (d.unsqueeze(-1) - centers.view(1, 1, 1, 64)) / sigma.unsqueeze(-1)
    probs = F.softmax(-0.5 * (z ** 2), dim=-1)
    idx = torch.arange(L, device=cb_xyz.device).unsqueeze(0)
    valid = (idx < lengths.unsqueeze(1)).float()
    pair_mask = (valid.unsqueeze(2) * valid.unsqueeze(1)).unsqueeze(-1)
    return probs * pair_mask


def align_peptide_to_afdb(seq: str, center_idx: int, acc: str, site_pos_1b: int, afdb: dict):

    L = len(seq)
    frags = afdb.get(acc, [])
    best = None

    for frag in frags:
        fseq = frag["seq"]
        fstart = frag["uniprotStart"]
        Lf = len(fseq)


        pos = fseq.find(seq)
        if pos != -1:

            if site_pos_1b > 0:
                expected_k = (site_pos_1b - fstart)
                all_pos = [m.start() for m in re.finditer(re.escape(seq), fseq)]
                pos = min(all_pos, key=lambda p: abs((p + center_idx) - expected_k))
            best = (1.0, frag, pos)
            break


        if site_pos_1b > 0:
            k_in_frag = site_pos_1b - fstart
            if 0 <= k_in_frag < Lf and fseq[k_in_frag] == "K":
                off = k_in_frag - center_idx

                s0 = max(0, -off)
                s1 = min(L, Lf - off)
                if s1 - s0 >= 11:
                    matches = sum(1 for k in range(s0, s1) if seq[k] == fseq[off + k])
                    ident = matches / float(s1 - s0)
                    if ident >= 0.65 and (best is None or ident > best[0]):
                        best = (ident, frag, off)


        c0 = max(0, center_idx - 7)
        c1 = min(L, center_idx + 8)
        core = seq[c0:c1]
        if len(core) >= 11:
            p_core = fseq.find(core)
            if p_core != -1:
                off = p_core - c0
                s0 = max(0, -off)
                s1 = min(L, Lf - off)
                matches = sum(1 for k in range(s0, s1) if seq[k] == fseq[off + k])
                ident = matches / max(1, s1 - s0)
                if ident >= 0.70 and (best is None or ident > best[0]):
                    best = (ident, frag, off)

    if best is not None:
        _, frag, off = best
        Lf = len(frag["seq"])
        ca = np.zeros((L, 3), dtype=np.float32)
        cb = np.zeros((L, 3), dtype=np.float32)
        plddt = np.zeros((L,), dtype=np.float32)
        rsa = np.zeros((L,), dtype=np.float32)
        ss = np.zeros((L, 3), dtype=np.float32)
        ss[:, 2] = 1.0
        pae = np.full((L, L), 30.0, dtype=np.float32)

        s0 = max(0, -off)
        s1 = min(L, Lf - off)
        f0 = s0 + off
        f1 = s1 + off

        ca[s0:s1] = frag["ca"][f0:f1]
        cb[s0:s1] = frag["cb"][f0:f1]
        plddt[s0:s1] = frag["plddt"][f0:f1]
        rsa[s0:s1] = frag["rsa"][f0:f1]
        ss[s0:s1] = frag["ss"][f0:f1]
        pae[s0:s1, s0:s1] = frag["pae"][f0:f1, f0:f1].astype(np.float32)


        mean_c = ca[s0:s1].mean(axis=0, keepdims=True)
        ca[s0:s1] -= mean_c
        cb[s0:s1] -= mean_c

        return {"ca": ca, "cb": cb, "plddt": plddt, "rsa": rsa, "ss": ss, "pae": pae}, True


    xs = (np.arange(L, dtype=np.float32) - center_idx) * 3.8
    ca = np.stack([xs, np.zeros(L, dtype=np.float32), np.zeros(L, dtype=np.float32)], axis=-1)
    ss = np.zeros((L, 3), dtype=np.float32)
    ss[:, 2] = 1.0
    return {
        "ca": ca,
        "cb": ca.copy(),
        "plddt": np.full((L,), 50.0, dtype=np.float32),
        "rsa": np.full((L,), 0.5, dtype=np.float32),
        "ss": ss,
        "pae": np.full((L, L), 15.0, dtype=np.float32),
    }, False


class KATStructDataset(Dataset):
    def __init__(self, df: pd.DataFrame, structs: list, tokenizer):
        self.seqs = df["Dynamic_Sequence"].astype(str).tolist()
        self.centers = df["Center_K_Index"].astype(int).tolist()
        self.kac_labels = df["Kac_Label"].astype(int).tolist()
        self.structs = structs
        self.enc_ids = []
        self.enc_masks = []
        self.phys = []
        for s in self.seqs:
            enc = tokenizer(s, return_tensors="pt", truncation=False, padding=False)
            self.enc_ids.append(enc["input_ids"].squeeze(0))
            self.enc_masks.append(enc["attention_mask"].squeeze(0))
            self.phys.append(phys_features(s))

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        st = self.structs[idx]
        structure = {
            "coords": torch.from_numpy(st["ca"]),
            "cb": torch.from_numpy(st["cb"]),
            "plddt": torch.from_numpy(st["plddt"]),
            "rsa": torch.from_numpy(st["rsa"]),
            "ss": torch.from_numpy(st["ss"]),
            "pae": torch.from_numpy(st["pae"]),
        }

        labels = torch.tensor([-1.0, -1.0, float(self.kac_labels[idx])], dtype=torch.float32)
        return (
            self.enc_ids[idx],
            self.enc_masks[idx],
            self.phys[idx],
            structure,
            self.centers[idx],
            labels,
        )


def collate_fn(batch):
    ids, masks, phys, structs, centers, labels = zip(*batch)
    B = len(batch)
    T = max(len(x) for x in ids)
    L = max(len(x) for x in phys)

    p_ids = torch.zeros(B, T, dtype=torch.long)
    p_masks = torch.zeros(B, T, dtype=torch.long)
    p_phys = torch.zeros(B, L, 4)

    coords = torch.zeros(B, L, 3)
    cb_coords = torch.zeros(B, L, 3)
    plddt = torch.zeros(B, L)
    rsa = torch.zeros(B, L)
    ss = torch.zeros(B, L, 3)
    pae = torch.full((B, L, L), 30.0)
    lengths = torch.zeros(B, dtype=torch.long)

    for i in range(B):
        t, n = len(ids[i]), len(phys[i])
        lengths[i] = n
        p_ids[i, :t] = ids[i]
        p_masks[i, :t] = masks[i]
        p_phys[i, :n] = phys[i]
        coords[i, :n] = structs[i]["coords"][:n]
        cb_coords[i, :n] = structs[i]["cb"][:n]
        plddt[i, :n] = structs[i]["plddt"][:n]
        rsa[i, :n] = structs[i]["rsa"][:n]
        ss[i, :n] = structs[i]["ss"][:n]
        pae[i, :n, :n] = structs[i]["pae"][:n, :n]

    structure = (coords, cb_coords, plddt, rsa, ss, pae, lengths)
    return p_ids, p_masks, p_phys, structure, torch.tensor(centers, dtype=torch.long), torch.stack(labels)


def to_device(batch, device):
    ids, mask, phys, struct, center, labels = batch
    coords, cb_coords, plddt, rsa, ss, pae, lengths = (x.to(device) for x in struct)
    disto = compute_distogram_64_torch(cb_coords, pae, lengths)
    return (
        ids.to(device),
        mask.to(device),
        phys.to(device),
        (coords, plddt, rsa, ss, pae, disto),
        center.to(device),
        labels.to(device),
    )


def metric_at_threshold(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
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
        "Sensitivity": float(recall_score(y, pred, zero_division=0)),
        "Specificity": float(tn / max(tn + fp, 1)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def best_threshold(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> dict:
    best = None
    for th in thresholds:
        m = metric_at_threshold(y, p, float(th))
        if best is None or (
            m["MCC"], m["Sensitivity"], m["Specificity"]
        ) > (
            best["MCC"], best["Sensitivity"], best["Specificity"]
        ):
            best = m
    return best


@torch.no_grad()
def predict_kac(model, loader, device):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        ids, mask, phys, struct, center, y = to_device(batch, device)
        logits = model(ids, mask, phys, struct, center)
        ys.append(y[:, KAC_IDX].cpu().numpy())
        ps.append(torch.sigmoid(logits[:, KAC_IDX]).cpu().numpy())
    return np.concatenate(ys).astype(int), np.concatenate(ps).astype(np.float64)


def prepare_data_and_structures(repo: Path, work: Path):
    work.mkdir(parents=True, exist_ok=True)
    root = repo / "datasets"
    dyn = pd.read_csv(next((root / "data_cleaned").glob("*.csv")))
    nh = pd.read_csv(root / "Kac" / "NHAC.csv")

    seq_meta = {}
    for r in nh.itertuples(index=False):
        s = str(r.seq_61).strip("-")
        up = str(r.unique_id).split(";")
        acc = norm_prot(up[0])
        pos1b = int(up[1]) if len(up) > 1 and up[1].isdigit() else -1
        if s not in seq_meta:
            seq_meta[s] = (acc if UNIPROT_RE.match(acc) else "", pos1b, str(r.unique_id))


    nh_te = nh[nh["set"] == "test"].copy().reset_index(drop=True)
    te_rows = []
    for i, r in enumerate(nh_te.itertuples(index=False)):
        raw = str(r.seq_61)
        left = len(raw) - len(raw.lstrip("-"))
        s = raw.strip("-")
        c = 30 - left
        up = str(r.unique_id).split(";")
        acc = norm_prot(up[0])
        pos1b = int(up[1]) if len(up) > 1 and up[1].isdigit() else -1
        te_rows.append({
            "Core_Key": f"kac_test_{i}",
            "Dynamic_Sequence": s,
            "Center_K_Index": c,
            "Kac_Label": int(r.label),
            "UniProt_Acc": acc if UNIPROT_RE.match(acc) else "",
            "Site_Pos_1b": pos1b,
            "Source_ID": str(r.unique_id),
        })
    test_df = pd.DataFrame(te_rows)
    assert len(test_df) == 1092 and int((test_df["Kac_Label"] == 1).sum()) == 150
    nh_te_seqs = set(test_df["Dynamic_Sequence"])


    leaked_df = dyn[dyn["Kac_Label"] != -1].copy().reset_index(drop=True)
    assert len(leaked_df) == 5311 and int((leaked_df["Kac_Label"] == 1).sum()) == 761
    leaked_df["UniProt_Acc"] = [seq_meta.get(s, ("", -1, ""))[0] for s in leaked_df["Dynamic_Sequence"]]
    leaked_df["Site_Pos_1b"] = [seq_meta.get(s, ("", -1, ""))[1] for s in leaked_df["Dynamic_Sequence"]]


    clean_df = leaked_df[
        (leaked_df["Split"] != "test") & (~leaked_df["Dynamic_Sequence"].isin(nh_te_seqs))
    ].copy().reset_index(drop=True)
    assert len(clean_df) == 4262 and int((clean_df["Kac_Label"] == 1).sum()) == 625
    assert len(set(clean_df["Dynamic_Sequence"]) & nh_te_seqs) == 0

    leaked_seqs = set(leaked_df["Dynamic_Sequence"])
    test_df["In_Orig_CSV"] = [int(s in leaked_seqs) for s in test_df["Dynamic_Sequence"]]
    test_df["In_Clean_CSV"] = [int(s in set(clean_df["Dynamic_Sequence"])) for s in test_df["Dynamic_Sequence"]]
    assert int(test_df["In_Clean_CSV"].sum()) == 0


    clean_df.to_csv(work / "kac_clean_dev.csv", index=False)
    leaked_df.to_csv(work / "kac_leaked_dev.csv", index=False)
    test_df.to_csv(work / "kac_test.csv", index=False)


    tmp_dir = Path("/tmp/orig_katnet_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    all_accs = sorted({a for a in (set(leaked_df["UniProt_Acc"]) | set(test_df["UniProt_Acc"])) if a})
    print(f"Fetching AlphaFold DB v6 structures for {len(all_accs)} unique human proteins...", flush=True)
    afdb = fetch_all_afdb(all_accs, tmp_dir / "afdb_cache")


    def build_struct_list(df):
        structs = []
        hits = 0
        for r in df.itertuples(index=False):
            st, ok = align_peptide_to_afdb(str(r.Dynamic_Sequence), int(r.Center_K_Index),
                                           str(r.UniProt_Acc), int(r.Site_Pos_1b), afdb)
            structs.append(st)
            hits += int(ok)
        return structs, hits

    s_clean, h_clean = build_struct_list(clean_df)
    s_leaked, h_leaked = build_struct_list(leaked_df)
    s_test, h_test = build_struct_list(test_df)


    torch.save(s_clean, tmp_dir / "structs_clean.pt")
    torch.save(s_leaked, tmp_dir / "structs_leaked.pt")
    torch.save(s_test, tmp_dir / "structs_test.pt")

    audit = {
        "unique_uniprot_proteins": len(all_accs),
        "afdb_proteins_downloaded": len(afdb),
        "clean_dev_rows": len(clean_df),
        "clean_dev_pos": int((clean_df["Kac_Label"] == 1).sum()),
        "clean_dev_neg": int((clean_df["Kac_Label"] == 0).sum()),
        "clean_afdb_matched": f"{h_clean}/{len(clean_df)} ({100.0*h_clean/len(clean_df):.2f}%)",
        "leaked_dev_rows": len(leaked_df),
        "leaked_dev_pos": int((leaked_df["Kac_Label"] == 1).sum()),
        "leaked_dev_neg": int((leaked_df["Kac_Label"] == 0).sum()),
        "leaked_afdb_matched": f"{h_leaked}/{len(leaked_df)} ({100.0*h_leaked/len(leaked_df):.2f}%)",
        "test_rows": len(test_df),
        "test_pos": int((test_df["Kac_Label"] == 1).sum()),
        "test_neg": int((test_df["Kac_Label"] == 0).sum()),
        "test_afdb_matched": f"{h_test}/{len(test_df)} ({100.0*h_test/len(test_df):.2f}%)",
        "test_in_clean_dev": int(test_df["In_Clean_CSV"].sum()),
        "test_in_leaked_dev": int(test_df["In_Orig_CSV"].sum()),
    }
    (work / "orig_katnet_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("Audit:\n" + json.dumps(audit, indent=2), flush=True)


def run_arm(arm: str, work: Path, esm_model: str, epochs: int = 70, patience: int = 15,
            batch_size: int = 64, lr: float = 1e-4, seed: int = 42):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = arm.upper()
    print(f"[{tag}] Starting Original KAT-Net 5-fold CV on {device} (epochs={epochs}, patience={patience})", flush=True)

    tmp_dir = Path("/tmp/orig_katnet_tmp")
    dev_df = pd.read_csv(work / f"kac_{arm}_dev.csv")
    test_df = pd.read_csv(work / "kac_test.csv")
    dev_structs = torch.load(tmp_dir / f"structs_{arm}.pt", weights_only=False)
    test_structs = torch.load(tmp_dir / "structs_test.pt", weights_only=False)

    tokenizer = AutoTokenizer.from_pretrained(esm_model)
    dev_ds = KATStructDataset(dev_df, dev_structs, tokenizer)
    test_ds = KATStructDataset(test_df, test_structs, tokenizer)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    folds = dev_df["Fold"].to_numpy(int)
    y_dev = dev_df["Kac_Label"].to_numpy(int)
    y_test = test_df["Kac_Label"].to_numpy(int)

    oof_probs = np.zeros(len(dev_df), dtype=np.float64)
    test_probs_folds = np.zeros((5, len(test_df)), dtype=np.float64)
    fold_summary = []

    val_grid = np.arange(0.30, 0.70 + 1e-12, 0.05)

    for fold in range(1, 6):
        tf = time.time()
        seed_all(seed + fold)

        tr_idx = np.nonzero(folds != fold)[0].tolist()
        va_idx = np.nonzero(folds == fold)[0].tolist()

        g = torch.Generator().manual_seed(seed + fold)
        tr_loader = DataLoader(
            torch.utils.data.Subset(dev_ds, tr_idx),
            batch_size=batch_size, shuffle=True, generator=g,
            collate_fn=collate_fn, num_workers=0,
        )
        va_loader = DataLoader(
            torch.utils.data.Subset(dev_ds, va_idx),
            batch_size=batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=0,
        )

        model = KATNet(
            build_esm(esm_model, "embedding_only"),
            prompts=3, dropout=0.3, sigma=3.0,
        ).to(device)
        loss_fn = MaskedAsymmetricLoss(gamma_pos=0.0, gamma_neg=2.0, clip=0.05).to(device)
        optimizer = AdamW(list(model.parameters()) + list(loss_fn.parameters()), lr=lr)

        best_mcc = -np.inf
        best_epoch = 0
        best_state = None
        best_metrics = None
        wait = 0

        for ep in range(1, epochs + 1):
            model.train()
            loss_fn.train()
            loss_sum = 0.0

            for batch in tr_loader:
                ids, mask, phys, struct, center, labels = to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(ids, mask, phys, struct, center)
                loss = loss_fn(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(loss.item())

            va_y, va_p = predict_kac(model, va_loader, device)
            m = best_threshold(va_y, va_p, val_grid)
            improved = m["MCC"] > best_mcc

            if improved:
                best_mcc = m["MCC"]
                best_epoch = ep
                best_metrics = copy.deepcopy(m)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1

            if improved or ep == 1 or ep % 5 == 0 or wait >= patience:
                print(
                    f"[{tag}] Fold {fold} | Ep {ep:02d} | Loss={loss_sum/max(len(tr_loader),1):.4f} | "
                    f"Val MCC={m['MCC']:.4f} AUROC={m['AUROC']:.4f} AUPRC={m['AUPRC']:.4f}"
                    f"{' *BEST*' if improved else ''}",
                    flush=True,
                )

            if wait >= patience:
                print(f"[{tag}] Fold {fold} early stopped at ep {ep} (best={best_epoch})", flush=True)
                break

        model.load_state_dict(best_state)
        _, va_p_best = predict_kac(model, va_loader, device)
        _, te_p_fold = predict_kac(model, test_loader, device)
        oof_probs[va_idx] = va_p_best
        test_probs_folds[fold - 1] = te_p_fold

        fold_summary.append({
            "Arm": arm, "Fold": fold, "Train_N": len(tr_idx), "Val_N": len(va_idx),
            "Best_Epoch": best_epoch,
            "Val_MCC": best_metrics["MCC"], "Val_AUROC": best_metrics["AUROC"],
            "Val_AUPRC": best_metrics["AUPRC"], "Fold_Min": round((time.time() - tf) / 60.0, 2),
        })
        del model, loss_fn, optimizer, best_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


    oof_grid = np.arange(0.001, 1.0, 0.001)
    oof_m = best_threshold(y_dev, oof_probs, oof_grid)
    thr = oof_m["Threshold"]


    te_probs = test_probs_folds.mean(axis=0)
    rows = [
        {"Arm": arm, "Scope": f"OOF_{arm}_{len(dev_df)}", **oof_m},
        {"Arm": arm, "Scope": f"TEST_Full_1092 ({arm})", **metric_at_threshold(y_test, te_probs, thr)},
    ]

    if arm == "leaked":
        m_in = test_df["In_Orig_CSV"].to_numpy() == 1
        m_un = ~m_in
        if m_in.any():
            rows.append({"Arm": arm, "Scope": f"TEST_Subset_InOrigCSV_{int(m_in.sum())}", **metric_at_threshold(y_test[m_in], te_probs[m_in], thr)})
        if m_un.any():
            rows.append({"Arm": arm, "Scope": f"TEST_Subset_TrulyUnseen_{int(m_un.sum())}", **metric_at_threshold(y_test[m_un], te_probs[m_un], thr)})

    arm_dir = work / f"arm_{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(arm_dir / "metrics.csv", index=False)
    pd.DataFrame(fold_summary).to_csv(arm_dir / "folds.csv", index=False)
    np.save(arm_dir / "oof_probs.npy", oof_probs)
    np.save(arm_dir / "test_probs.npy", te_probs)
    (arm_dir / "done.json").write_text(json.dumps({
        "arm": arm, "threshold": thr, "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "oof": oof_m, "test_full": rows[1],
    }, indent=2), encoding="utf-8")

    print(f"\n[{tag}] COMPLETE in {(time.time()-t0)/60.0:.1f} min | Thr={thr:.3f}", flush=True)
    print(pd.DataFrame(rows)[["Scope", "N", "ACC", "MCC", "AUROC", "AUPRC", "TP", "FP", "TN", "FN"]].to_string(index=False), flush=True)


def run_parallel_arms(args):
    t0 = time.time()
    prepare_data_and_structures(args.repo, args.work)


    print("Pre-downloading facebook/esm2_t33_650M_UR50D tokenizer & weights...", flush=True)
    AutoTokenizer.from_pretrained(args.esm_model)
    m = EsmModel.from_pretrained(args.esm_model)
    del m
    gc.collect()

    n_gpus = torch.cuda.device_count()
    script_path = str(Path(__file__).resolve())
    common = [
        sys.executable, script_path,
        "--repo", str(args.repo),
        "--work", str(args.work),
        "--esm-model", args.esm_model,
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
    ]

    if n_gpus >= 2:
        print(f"Launching Dual-GPU parallel run: GPU0=CLEAN (4,262), GPU1=LEAKED (5,311)", flush=True)
        env0 = os.environ.copy(); env0["CUDA_VISIBLE_DEVICES"] = "0"; env0["PYTHONUNBUFFERED"] = "1"
        env1 = os.environ.copy(); env1["CUDA_VISIBLE_DEVICES"] = "1"; env1["PYTHONUNBUFFERED"] = "1"
        p0 = subprocess.Popen(common + ["--stage", "worker", "--arm", "clean"], env=env0, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        p1 = subprocess.Popen(common + ["--stage", "worker", "--arm", "leaked"], env=env1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

        import threading
        def pump(proc):
            for line in proc.stdout:
                print(line, end="", flush=True)
        t_a = threading.Thread(target=pump, args=(p0,), daemon=True)
        t_b = threading.Thread(target=pump, args=(p1,), daemon=True)
        t_a.start(); t_b.start()
        rc0 = p0.wait(); rc1 = p1.wait()
        t_a.join(); t_b.join()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Worker failed: clean rc={rc0}, leaked rc={rc1}")
    else:
        print(f"Single GPU detected ({n_gpus}); running CLEAN then LEAKED sequentially", flush=True)
        run_arm("clean", args.work, args.esm_model, args.epochs, args.patience, args.batch_size, args.lr)
        run_arm("leaked", args.work, args.esm_model, args.epochs, args.patience, args.batch_size, args.lr)


    df_c = pd.read_csv(args.work / "arm_clean" / "metrics.csv")
    df_l = pd.read_csv(args.work / "arm_leaked" / "metrics.csv")
    summary = pd.concat([df_c, df_l], ignore_index=True)
    folds_all = pd.concat([
        pd.read_csv(args.work / "arm_clean" / "folds.csv"),
        pd.read_csv(args.work / "arm_leaked" / "folds.csv"),
    ], ignore_index=True)

    summary.to_csv(args.work / "orig_katnet_kac_summary.csv", index=False)
    folds_all.to_csv(args.work / "orig_katnet_kac_folds.csv", index=False)

    report = {
        "total_elapsed_min": round((time.time() - t0) / 60.0, 2),
        "audit": json.loads((args.work / "orig_katnet_audit.json").read_text(encoding="utf-8")),
        "clean": json.loads((args.work / "arm_clean" / "done.json").read_text(encoding="utf-8")),
        "leaked": json.loads((args.work / "arm_leaked" / "done.json").read_text(encoding="utf-8")),
    }
    (args.work / "orig_katnet_kac_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


    for fn in ("orig_katnet_kac_summary.csv", "orig_katnet_kac_folds.csv", "orig_katnet_kac_report.json", "orig_katnet_audit.json"):
        src = args.work / fn
        dst = args.work.parent / fn
        if src.exists() and dst.resolve() != src.resolve():
            dst.write_bytes(src.read_bytes())

    print("\n================ FINAL 2-ARM ORIGINAL KAT-NET KAC SUMMARY ================", flush=True)
    print(summary[["Arm", "Scope", "N", "Positive", "Negative", "ACC", "MCC", "AUROC", "AUPRC", "TP", "FP", "TN", "FN"]].to_string(index=False), flush=True)
    print(f"\nALL DONE in {(time.time()-t0)/60.0:.1f} min!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "worker"), default="all")
    ap.add_argument("--arm", choices=("clean", "leaked"), default="clean")
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--esm-model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    if args.stage == "worker":
        run_arm(args.arm, args.work, args.esm_model, args.epochs, args.patience, args.batch_size, args.lr)
    else:
        run_parallel_arms(args)


if __name__ == "__main__":
    main()
