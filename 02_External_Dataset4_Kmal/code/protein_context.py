import gc, json, math, pathlib, re
import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel, T5EncoderModel, T5Tokenizer

AA20 = 'ACDEFGHIKLMNPQRSTVWY'
AA20_IDX = {c: i for i, c in enumerate(AA20)}
_RAW_PHYS = {
    'A': [ 1.8,  0.0,  88.6,  8.1, 0.0, 0.0, 0.0, 1.42, 0.83, 0.66],
    'C': [ 2.5,  0.0, 108.5,  5.5, 0.0, 0.0, 0.0, 0.70, 1.19, 1.19],
    'D': [-3.5, -1.0, 111.1, 13.0, 0.0, 0.0, 2.0, 1.01, 0.54, 1.46],
    'E': [-3.5, -1.0, 138.4, 12.3, 0.0, 0.0, 2.0, 1.51, 0.37, 0.74],
    'F': [ 2.8,  0.0, 189.9,  5.2, 1.0, 0.0, 0.0, 1.13, 1.38, 0.60],
    'G': [-0.4,  0.0,  60.1,  9.0, 0.0, 0.0, 0.0, 0.57, 0.75, 1.56],
    'H': [-3.2,  0.5, 153.2, 10.4, 1.0, 1.0, 1.0, 1.00, 0.87, 0.95],
    'I': [ 4.5,  0.0, 166.7,  5.2, 0.0, 0.0, 0.0, 1.08, 1.60, 0.47],
    'K': [-3.9,  1.0, 168.6, 11.3, 0.0, 2.0, 0.0, 1.16, 0.74, 1.01],
    'L': [ 3.8,  0.0, 166.7,  4.9, 0.0, 0.0, 0.0, 1.21, 1.30, 0.59],
    'M': [ 1.9,  0.0, 162.9,  5.7, 0.0, 0.0, 0.0, 1.45, 1.05, 0.60],
    'N': [-3.5,  0.0, 114.1, 11.6, 0.0, 1.0, 1.0, 0.67, 0.89, 1.56],
    'P': [-1.6,  0.0, 112.7,  8.0, 0.0, 0.0, 0.0, 0.57, 0.55, 1.52],
    'Q': [-3.5,  0.0, 143.8, 10.5, 0.0, 1.0, 1.0, 1.11, 1.10, 0.98],
    'R': [-4.5,  1.0, 173.4, 10.5, 0.0, 3.0, 0.0, 0.98, 0.93, 0.95],
    'S': [-0.8,  0.0,  89.0,  9.2, 0.0, 1.0, 1.0, 0.77, 0.75, 1.43],
    'T': [-0.7,  0.0, 116.1,  8.6, 0.0, 1.0, 1.0, 0.83, 1.19, 0.96],
    'V': [ 4.2,  0.0, 140.0,  5.9, 0.0, 0.0, 0.0, 1.06, 1.70, 0.50],
    'W': [-0.9,  0.0, 227.8,  5.4, 1.0, 1.0, 0.0, 1.08, 1.37, 0.96],
    'Y': [-1.3,  0.0, 193.6,  6.2, 1.0, 1.0, 1.0, 0.69, 1.47, 1.14],
}
_PHYS_ARR = np.array([_RAW_PHYS[c] for c in AA20], dtype=np.float32)
_PHYS_NORM = (_PHYS_ARR - _PHYS_ARR.mean(0, keepdims=True)) / np.maximum(_PHYS_ARR.std(0, keepdims=True), 1e-6)
_PHYS_LUT = np.vstack([_PHYS_NORM, np.zeros((1, 10), dtype=np.float32)])

def _pool5(x, c):
    L = x.shape[0]
    lo3, hi3 = max(0, c - 3), min(L, c + 4)
    lo7, hi7 = max(0, c - 7), min(L, c + 8)
    return np.stack([x[c], x[lo3:hi3].mean(0), x[lo7:hi7].mean(0), x.mean(0), x.max(0)], axis=0)

def _pool4_full(x, c):
    L = x.shape[0]
    lo7, hi7 = max(0, c - 7), min(L, c + 8)
    lo64, hi64 = max(0, c - 64), min(L, c + 65)
    return np.stack([x[c], x[lo7:hi7].mean(0), x[lo64:hi64].mean(0), x.mean(0)], axis=0)

def _extract_contact_struct(C: np.ndarray, c: int):

    L = C.shape[0]
    idx = np.arange(L)
    dist = np.abs(idx[:, None] - idx[None, :])
    np.fill_diagonal(C, 0.0)
    C = np.clip(C, 0.0, 1.0)

    c_short = (C * ((dist >= 1) & (dist <= 4))).sum(1)
    c_med   = (C * ((dist >= 5) & (dist <= 11))).sum(1)
    c_long  = (C * (dist >= 12)).sum(1)
    c_all   = C.sum(1)
    c_max   = (C * (dist >= 4)).max(1) if L > 4 else C.max(1)
    p = C / np.maximum(c_all[:, None], 1e-6)
    ent = -(p * np.log(np.maximum(p, 1e-6))).sum(1) / max(math.log(max(L, 2)), 1.0)
    burial = np.log1p(c_all)
    c_to_ctr = C[:, c]
    struct8 = np.stack([c_short, c_med, c_long, c_all, c_max, ent, burial, c_to_ctr], axis=1).astype(np.float16)

    c31 = np.zeros((31, 31), dtype=np.float16)
    for r_off in range(-15, 16):
        ri = c + r_off
        if not (0 <= ri < L):
            continue
        for k_off in range(-15, 16):
            ki = c + k_off
            if 0 <= ki < L:
                c31[r_off + 15, k_off + 15] = C[ri, ki]
    return c31, struct8

def _extract_longrange_struct3d(C: np.ndarray, seq: str, c_local: int, full_prot_len: int, full_c_idx: int):

    L = C.shape[0]
    C = np.clip(C, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(C, 0.0)
    rel = np.arange(L) - c_local
    adist = np.abs(rel)
    c_row = C[c_local]

    m_s = (adist >= 1) & (adist <= 5)
    m_m = (adist >= 6) & (adist <= 23)
    m_l = (adist >= 24)
    m_nl6 = (adist >= 6)
    m_nl12 = (adist >= 12)

    s_sum, m_sum, l_sum = float(c_row[m_s].sum()), float(c_row[m_m].sum()), float(c_row[m_l].sum())
    all_sum = float(c_row.sum())
    l_max = float(c_row[m_l].max()) if m_l.any() else 0.0
    m_max = float(c_row[m_m].max()) if m_m.any() else 0.0
    l_cnt1 = float((c_row[m_l] > 0.10).sum()) if m_l.any() else 0.0
    l_cnt2 = float((c_row[m_l] > 0.25).sum()) if m_l.any() else 0.0
    l_cnt4 = float((c_row[m_l] > 0.45).sum()) if m_l.any() else 0.0
    nl_cnt2 = float((c_row[m_nl6] > 0.25).sum()) if m_nl6.any() else 0.0


    lo3, hi3 = max(0, c_local - 3), min(L, c_local + 4)
    idx_all = np.arange(L)
    dist_sub = np.abs(idx_all[lo3:hi3, None] - idx_all[None, :])
    lr_deg3 = float((C[lo3:hi3] * (dist_sub >= 24)).sum(1).mean())
    tot_deg3 = float(C[lo3:hi3].sum(1).mean())

    p = c_row / max(all_sum, 1e-6)
    ent = float(-(p * np.log(np.maximum(p, 1e-6))).sum() / max(math.log(max(L, 2)), 1.0))
    asym = float(c_row[rel < 0].sum() - c_row[rel > 0].sum()) if (rel < 0).any() and (rel > 0).any() else 0.0
    burial_log = float(math.log1p(all_sum))
    lr_frac = float(l_sum / max(all_sum, 1e-4))

    c_feats = np.array([
        s_sum, m_sum, l_sum, all_sum, l_max, m_max,
        l_cnt1, l_cnt2, l_cnt4, nl_cnt2,
        lr_deg3, tot_deg3, ent, asym, burial_log, lr_frac,
    ], dtype=np.float32)


    seq_idx = np.array([AA20_IDX.get(ch, 20) for ch in seq], dtype=np.int32)
    phys = _PHYS_LUT[seq_idx]
    w6 = c_row * m_nl6
    w12 = c_row * m_nl12
    pock6 = (phys * w6[:, None]).sum(0) / max(float(w6.sum()), 1e-4)
    pock12 = (phys * w12[:, None]).sum(0) / max(float(w12.sum()), 1e-4)


    plen = max(int(full_prot_len), L, 1)
    fc = max(0, min(int(full_c_idx), plen - 1))
    rel_p = fc / max(plen - 1, 1)
    dist_n = min(fc, 200) / 200.0
    dist_c = min(plen - 1 - fc, 200) / 200.0
    is_nt = 1.0 if fc <= 30 else 0.0
    is_ct = 1.0 if (plen - 1 - fc) <= 30 else 0.0
    log_plen = math.log1p(plen) / 8.0
    lo50, hi50 = max(0, c_local - 50), min(L, c_local + 51)
    sub50 = seq[lo50:hi50]
    k_dens = sum(1 for ch in seq if ch == 'K') / max(L, 1)
    kr_dens50 = sum(1 for ch in sub50 if ch in ('K', 'R')) / max(len(sub50), 1)
    pos_feats = np.array([rel_p, dist_n, dist_c, is_nt, is_ct, log_plen, k_dens, kr_dens50], dtype=np.float32)

    out = np.concatenate([c_feats, pock6, pock12, pos_feats]).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

def _positional_fallback44(seq: str, c_win: int, full_prot_len: int, full_c_idx: int, rel_pos: float):

    out = np.zeros(44, dtype=np.float32)
    L = max(len(seq), 1)
    plen = max(int(full_prot_len), L)
    fc = max(0, int(full_c_idx)) if full_c_idx >= 0 else c_win
    rp = float(rel_pos) if rel_pos >= 0 else (fc / max(plen - 1, 1))
    out[36] = rp
    out[37] = min(fc, 200) / 200.0
    out[38] = min(max(plen - 1 - fc, 0), 200) / 200.0
    out[39] = 1.0 if fc <= 30 and full_prot_len > 61 else 0.0
    out[40] = 1.0 if (plen - 1 - fc) <= 30 and full_prot_len > 61 else 0.0
    out[41] = math.log1p(plen) / 8.0
    out[42] = sum(1 for ch in seq if ch == 'K') / L
    out[43] = sum(1 for ch in seq if ch in ('K', 'R')) / L
    return out

def _compute_crop(full_seq: str, center_idx: int, max_len: int = 510):
    L = len(full_seq)
    if L <= max_len:
        return 0, L, center_idx
    half = max_len // 2
    s = max(0, center_idx - half)
    e = s + max_len
    if e > L:
        e = L
        s = L - max_len
    return s, e, center_idx - s

def _slice_win61_from_full(res_arr: np.ndarray, c_local: int):

    L, D = res_arr.shape
    out = np.zeros((61, D), dtype=np.float16)
    mask = np.zeros(61, dtype=bool)
    for off in range(-30, 31):
        p = c_local + off
        if 0 <= p < L:
            out[off + 30] = res_arr[p]
            mask[off + 30] = True
    return out, mask

def _ensure_esm3b_window_cache(df, esm3b_dir: pathlib.Path, out_dir: pathlib.Path, prefix: str, batch_size: int = 12):
    marker = out_dir / f'{prefix}_esm3b_v9.done'
    if marker.is_file():
        return
    seqs = df.Dynamic_Sequence.tolist()
    centers = df.Center_K_Index.to_numpy(int)
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    N = len(seqs)

    off_tok = np.zeros(N + 1, dtype=np.int64)
    off_tok[1:] = np.cumsum(lens + 2)
    off_res = np.zeros(N + 1, dtype=np.int64)
    off_res[1:] = np.cumsum(lens)
    np.save(out_dir / f'{prefix}_off_tok.npy', off_tok)
    np.save(out_dir / f'{prefix}_off_res.npy', off_res)

    h32_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_esm3b_h32.npy', mode='w+', dtype=np.float16, shape=(int(off_tok[-1]), 2560))
    res_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_esm3b_res.npy', mode='w+', dtype=np.float16, shape=(int(off_res[-1]), 2560))
    pool_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_esm3b_pool.npy', mode='w+', dtype=np.float16, shape=(N, 7, 2560))
    c31_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_contacts31.npy', mode='w+', dtype=np.float16, shape=(N, 31, 31))
    s8_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_struct8.npy', mode='w+', dtype=np.float16, shape=(int(off_res[-1]), 8))

    dev = torch.device('cuda')
    tok = AutoTokenizer.from_pretrained(str(esm3b_dir), local_files_only=True)
    model = EsmModel.from_pretrained(str(esm3b_dir), add_pooling_layer=False, torch_dtype=torch.float16, attn_implementation='eager', local_files_only=True).to(dev).eval()
    assert len(model.encoder.layer) == 36
    has_ch = hasattr(model, 'contact_head') and model.contact_head is not None
    if has_ch:
        model.contact_head.float()
    print(f'[CacheV9-3B-Win] {prefix}: N={N}, contact_head={has_ch}, batch={batch_size}', flush=True)

    order = np.argsort(lens)
    with torch.no_grad():
        for start in range(0, N, batch_size):
            b_idx = order[start:start + batch_size]
            b_seqs = [seqs[i] for i in b_idx]
            enc = tok(b_seqs, return_tensors='pt', padding=True, truncation=False, add_special_tokens=True)
            inp = enc['input_ids'].to(dev)
            am = enc['attention_mask'].to(dev)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                out = model(input_ids=inp, attention_mask=am, output_hidden_states=True, output_attentions=True)
            hs32 = out.hidden_states[32].detach().cpu().numpy().astype(np.float16)
            hs24 = out.hidden_states[24].detach().cpu().numpy().astype(np.float32)
            hs36 = out.last_hidden_state.detach().cpu().numpy().astype(np.float32)

            if has_ch:
                atts = torch.stack([a.float() for a in out.attentions], dim=1)
                c_pred = model.contact_head(inp, atts).detach().cpu().numpy()
                del atts
            else:
                atts = torch.stack([a.float() for a in out.attentions[-6:]], dim=1).mean(dim=(1, 2))
                c_pred = (0.5 * (atts + atts.transpose(-1, -2)))[:, 1:-1, 1:-1].detach().cpu().numpy()
                del atts

            for bi, gi in enumerate(b_idx):
                L = int(lens[gi])
                c = int(centers[gi])
                h32_mm[off_tok[gi]:off_tok[gi + 1]] = hs32[bi, :L + 2]
                r24 = hs24[bi, 1:L + 1]
                r36 = hs36[bi, 1:L + 1]
                res_mm[off_res[gi]:off_res[gi + 1]] = r36.astype(np.float16)
                lo3, hi3 = max(0, c - 3), min(L, c + 4)
                p24 = np.stack([r24[c], r24[lo3:hi3].mean(0)], axis=0)
                p36 = _pool5(r36, c)
                pool_mm[gi] = np.concatenate([p24, p36], axis=0).astype(np.float16)

                C = np.array(c_pred[bi, :L, :L], dtype=np.float32, copy=True)
                C = 0.5 * (C + C.T)
                c31, s8 = _extract_contact_struct(C, c)
                c31_mm[gi] = c31
                s8_mm[off_res[gi]:off_res[gi + 1]] = s8

            if (start // batch_size) % 200 == 0:
                print(f'  [3B-Win {prefix}] {min(start + batch_size, N)}/{N}', flush=True)

    for mm in (h32_mm, res_mm, pool_mm, c31_mm, s8_mm):
        mm.flush()
    del model, tok
    gc.collect(); torch.cuda.empty_cache()
    marker.write_text('ok', encoding='utf-8')
    print(f'[CacheV9-3B-Win] {prefix} COMPLETE', flush=True)

def _ensure_esm650_window_cache(df, esm650_dir: pathlib.Path, out_dir: pathlib.Path, prefix: str, batch_size: int = 32):
    marker = out_dir / f'{prefix}_esm650_v9.done'
    if marker.is_file():
        return
    seqs = df.Dynamic_Sequence.tolist()
    centers = df.Center_K_Index.to_numpy(int)
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    N = len(seqs)
    off_tok = np.load(out_dir / f'{prefix}_off_tok.npy')

    h28_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_esm650_h28.npy', mode='w+', dtype=np.float16, shape=(int(off_tok[-1]), 1280))
    pool_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_esm650_pool.npy', mode='w+', dtype=np.float16, shape=(N, 5, 1280))

    dev = torch.device('cuda')
    tok = AutoTokenizer.from_pretrained(str(esm650_dir), local_files_only=True)
    model = EsmModel.from_pretrained(str(esm650_dir), add_pooling_layer=False, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    print(f'[CacheV9-650M-Win] {prefix}: N={N}, batch={batch_size}', flush=True)

    order = np.argsort(lens)
    with torch.no_grad():
        for start in range(0, N, batch_size):
            b_idx = order[start:start + batch_size]
            enc = tok([seqs[i] for i in b_idx], return_tensors='pt', padding=True, truncation=False, add_special_tokens=True)
            inp = enc['input_ids'].to(dev)
            am = enc['attention_mask'].to(dev)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                out = model(input_ids=inp, attention_mask=am, output_hidden_states=True)
            hs28 = out.hidden_states[28].detach().cpu().numpy().astype(np.float16)
            hs33 = out.last_hidden_state.detach().cpu().numpy().astype(np.float32)
            for bi, gi in enumerate(b_idx):
                L = int(lens[gi])
                c = int(centers[gi])
                h28_mm[off_tok[gi]:off_tok[gi + 1]] = hs28[bi, :L + 2]
                pool_mm[gi] = _pool5(hs33[bi, 1:L + 1], c).astype(np.float16)
            if (start // batch_size) % 200 == 0:
                print(f'  [650M-Win {prefix}] {min(start + batch_size, N)}/{N}', flush=True)

    h28_mm.flush(); pool_mm.flush()
    del model, tok
    gc.collect(); torch.cuda.empty_cache()
    marker.write_text('ok', encoding='utf-8')
    print(f'[CacheV9-650M-Win] {prefix} COMPLETE', flush=True)

def _ensure_t5_window_cache(df, t5_dir: pathlib.Path, out_dir: pathlib.Path, prefix: str, batch_size: int = 32):
    marker = out_dir / f'{prefix}_t5_v9.done'
    if marker.is_file():
        return
    seqs = df.Dynamic_Sequence.tolist()
    centers = df.Center_K_Index.to_numpy(int)
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    N = len(seqs)
    off_res = np.load(out_dir / f'{prefix}_off_res.npy')
    off_t5 = np.zeros(N + 1, dtype=np.int64)
    off_t5[1:] = np.cumsum(lens + 1)
    np.save(out_dir / f'{prefix}_off_t5.npy', off_t5)

    h20_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_t5_h20.npy', mode='w+', dtype=np.float16, shape=(int(off_t5[-1]), 1024))
    res_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_t5_res.npy', mode='w+', dtype=np.float16, shape=(int(off_res[-1]), 1024))
    pool_mm = np.lib.format.open_memmap(out_dir / f'{prefix}_t5_pool.npy', mode='w+', dtype=np.float16, shape=(N, 5, 1024))

    dev = torch.device('cuda')
    tok = T5Tokenizer.from_pretrained(str(t5_dir), do_lower_case=False, legacy=False, local_files_only=True)
    model = T5EncoderModel.from_pretrained(str(t5_dir), torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    assert len(model.encoder.block) == 24
    print(f'[CacheV9-T5-Win] {prefix}: N={N}, batch={batch_size}', flush=True)

    order = np.argsort(lens)
    with torch.no_grad():
        for start in range(0, N, batch_size):
            b_idx = order[start:start + batch_size]
            spaced = [' '.join(list(re.sub(r'[UZOB]', 'X', seqs[i]))) for i in b_idx]
            enc = tok(spaced, return_tensors='pt', padding=True, add_special_tokens=True)
            inp = enc['input_ids'].to(dev)
            am = enc['attention_mask'].to(dev)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                out = model(input_ids=inp, attention_mask=am, output_hidden_states=True)
            hs20 = out.hidden_states[20].detach().cpu().numpy().astype(np.float16)
            hs24 = out.last_hidden_state.detach().cpu().numpy().astype(np.float32)
            for bi, gi in enumerate(b_idx):
                L = int(lens[gi])
                c = int(centers[gi])
                h20_mm[off_t5[gi]:off_t5[gi + 1]] = hs20[bi, :L + 1]
                r = hs24[bi, :L]
                res_mm[off_res[gi]:off_res[gi + 1]] = r.astype(np.float16)
                pool_mm[gi] = _pool5(r, c).astype(np.float16)
            if (start // batch_size) % 200 == 0:
                print(f'  [T5-Win {prefix}] {min(start + batch_size, N)}/{N}', flush=True)

    h20_mm.flush(); res_mm.flush(); pool_mm.flush()
    del model, tok
    gc.collect(); torch.cuda.empty_cache()
    marker.write_text('ok', encoding='utf-8')
    print(f'[CacheV9-T5-Win] {prefix} COMPLETE', flush=True)

def _ensure_full_protein_cache(df, uniprot_seqs: dict, esm3b_dir: pathlib.Path, esm650_dir: pathlib.Path,
                               out_dir: pathlib.Path, prefix: str, kac_mask: np.ndarray, max_crop: int = 510):

    marker = out_dir / f'{prefix}_fullctx_v9.done'
    if marker.is_file():
        return

    N = len(df)
    kac_rows = np.nonzero(kac_mask)[0]
    kac_pos_map = {int(gi): ki for ki, gi in enumerate(kac_rows)}
    N_kac = len(kac_rows)
    np.save(out_dir / f'{prefix}_kac_rows.npy', kac_rows.astype(np.int64))

    full3b_pool = np.lib.format.open_memmap(out_dir / f'{prefix}_full3b_pool.npy', mode='w+', dtype=np.float16, shape=(N, 4, 2560))
    full650_pool = np.lib.format.open_memmap(out_dir / f'{prefix}_full650_pool.npy', mode='w+', dtype=np.float16, shape=(N, 4, 1280))
    full_struct3d = np.lib.format.open_memmap(out_dir / f'{prefix}_full_struct3d.npy', mode='w+', dtype=np.float32, shape=(N, 44))
    kac_3b_h32 = np.lib.format.open_memmap(out_dir / f'{prefix}_kac_full3b_h32.npy', mode='w+', dtype=np.float16, shape=(N_kac, 61, 2560))
    kac_650_h28 = np.lib.format.open_memmap(out_dir / f'{prefix}_kac_full650_h28.npy', mode='w+', dtype=np.float16, shape=(N_kac, 61, 1280))
    kac_mask61 = np.lib.format.open_memmap(out_dir / f'{prefix}_kac_full_mask.npy', mode='w+', dtype=bool, shape=(N_kac, 61))


    win3b_pool = np.load(out_dir / f'{prefix}_esm3b_pool.npy', mmap_mode='r')
    win650_pool = np.load(out_dir / f'{prefix}_esm650_pool.npy', mmap_mode='r')
    win3b_h32 = np.load(out_dir / f'{prefix}_esm3b_h32.npy', mmap_mode='r')
    win650_h28 = np.load(out_dir / f'{prefix}_esm650_h28.npy', mmap_mode='r')
    off_tok = np.load(out_dir / f'{prefix}_off_tok.npy')


    full3b_pool[:, 0] = win3b_pool[:, 2]
    full3b_pool[:, 1] = win3b_pool[:, 4]
    full3b_pool[:, 2] = win3b_pool[:, 5]
    full3b_pool[:, 3] = win3b_pool[:, 5]
    full650_pool[:, 0] = win650_pool[:, 0]
    full650_pool[:, 1] = win650_pool[:, 2]
    full650_pool[:, 2] = win650_pool[:, 3]
    full650_pool[:, 3] = win650_pool[:, 3]

    seqs = df.Dynamic_Sequence.tolist()
    centers = df.Center_K_Index.to_numpy(int)
    has_full = df.Has_Full_Seq.to_numpy(int) if 'Has_Full_Seq' in df.columns else np.zeros(N, dtype=int)
    accs = df.UniProt_Acc.fillna('').astype(str).tolist() if 'UniProt_Acc' in df.columns else [''] * N
    full_lens = df.Full_Prot_Len.to_numpy(int) if 'Full_Prot_Len' in df.columns else np.array([len(s) for s in seqs])
    full_ctrs = df.Full_Center_Idx.to_numpy(int) if 'Full_Center_Idx' in df.columns else centers.copy()
    rel_pos = df.Rel_Pos.to_numpy(float) if 'Rel_Pos' in df.columns else np.full(N, -1.0)

    for i in range(N):
        full_struct3d[i] = _positional_fallback44(seqs[i], int(centers[i]), int(full_lens[i]), int(full_ctrs[i]), float(rel_pos[i]))

    for ki, gi in enumerate(kac_rows):
        L = len(seqs[gi]); c = int(centers[gi])
        s3 = np.asarray(win3b_h32[off_tok[gi] + 1:off_tok[gi] + 1 + L], dtype=np.float16)
        s6 = np.asarray(win650_h28[off_tok[gi] + 1:off_tok[gi] + 1 + L], dtype=np.float16)
        w3, m61 = _slice_win61_from_full(s3, c)
        w6, _ = _slice_win61_from_full(s6, c)
        kac_3b_h32[ki] = w3
        kac_650_h28[ki] = w6
        kac_mask61[ki] = m61


    crop_groups = {}
    for i in range(N):
        if has_full[i] == 1 and accs[i] in uniprot_seqs:
            fseq = uniprot_seqs[accs[i]]
            cs, ce, c_loc = _compute_crop(fseq, int(full_ctrs[i]), max_len=max_crop)
            crop_groups.setdefault((accs[i], cs, ce), []).append((i, c_loc))

    crop_keys = sorted(crop_groups.keys(), key=lambda k: k[2] - k[1])
    print(f'[CacheV9-FullCtx] {prefix}: {sum(len(v) for v in crop_groups.values())}/{N} rows matched -> {len(crop_keys)} unique <=510aa crops', flush=True)

    if crop_keys:
        dev = torch.device('cuda')

        tok3 = AutoTokenizer.from_pretrained(str(esm3b_dir), local_files_only=True)
        m3 = EsmModel.from_pretrained(str(esm3b_dir), add_pooling_layer=False, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
        with torch.no_grad():
            for st in range(0, len(crop_keys), 2):
                b_keys = crop_keys[st:st + 2]
                b_seqs = [uniprot_seqs[k[0]][k[1]:k[2]] for k in b_keys]
                enc = tok3(b_seqs, return_tensors='pt', padding=True, truncation=False, add_special_tokens=True)
                inp = enc['input_ids'].to(dev); am = enc['attention_mask'].to(dev)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    out = m3(input_ids=inp, attention_mask=am, output_hidden_states=True, output_attentions=False)
                hs32 = out.hidden_states[32].detach().cpu().numpy().astype(np.float16)
                hs36 = out.last_hidden_state.detach().cpu().numpy().astype(np.float32)
                for bi, ck in enumerate(b_keys):
                    Lc = ck[2] - ck[1]
                    r32 = hs32[bi, 1:Lc + 1]
                    r36 = hs36[bi, 1:Lc + 1]
                    for gi, c_loc in crop_groups[ck]:
                        full3b_pool[gi] = _pool4_full(r36, c_loc).astype(np.float16)
                        if gi in kac_pos_map:
                            ki = kac_pos_map[gi]
                            w3, m61 = _slice_win61_from_full(r32, c_loc)
                            kac_3b_h32[ki] = w3
                            kac_mask61[ki] = m61
                if (st // 2) % 150 == 0:
                    print(f'  [Full3B {prefix}] {min(st + 2, len(crop_keys))}/{len(crop_keys)} crops', flush=True)
        del m3, tok3
        gc.collect(); torch.cuda.empty_cache()


        tok6 = AutoTokenizer.from_pretrained(str(esm650_dir), local_files_only=True)
        m6 = EsmModel.from_pretrained(str(esm650_dir), add_pooling_layer=False, torch_dtype=torch.float16, attn_implementation='eager', local_files_only=True).to(dev).eval()
        has_ch6 = hasattr(m6, 'contact_head') and m6.contact_head is not None
        if has_ch6:
            m6.contact_head.float()
        with torch.no_grad():
            for ci, ck in enumerate(crop_keys):
                cseq = uniprot_seqs[ck[0]][ck[1]:ck[2]]
                Lc = len(cseq)
                enc = tok6([cseq], return_tensors='pt', padding=False, truncation=False, add_special_tokens=True)
                inp = enc['input_ids'].to(dev); am = enc['attention_mask'].to(dev)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    out = m6(input_ids=inp, attention_mask=am, output_hidden_states=True, output_attentions=True)
                r28 = out.hidden_states[28][0, 1:Lc + 1].detach().cpu().numpy().astype(np.float16)
                r33 = out.last_hidden_state[0, 1:Lc + 1].detach().cpu().numpy().astype(np.float32)
                if has_ch6:
                    atts = torch.stack([a.float() for a in out.attentions], dim=1)
                    C = m6.contact_head(inp, atts)[0, :Lc, :Lc].detach().cpu().numpy().astype(np.float32)
                    del atts
                else:
                    atts = torch.stack([a.float() for a in out.attentions[-6:]], dim=1).mean(dim=(1, 2))
                    C = (0.5 * (atts + atts.transpose(-1, -2)))[0, 1:Lc + 1, 1:Lc + 1].detach().cpu().numpy().astype(np.float32)
                    del atts
                C = 0.5 * (C + C.T)
                for gi, c_loc in crop_groups[ck]:
                    full650_pool[gi] = _pool4_full(r33, c_loc).astype(np.float16)
                    full_struct3d[gi] = _extract_longrange_struct3d(C, cseq, c_loc, int(full_lens[gi]), int(full_ctrs[gi]))
                    if gi in kac_pos_map:
                        ki = kac_pos_map[gi]
                        w6, _ = _slice_win61_from_full(r28, c_loc)
                        kac_650_h28[ki] = w6
                if ci % 250 == 0:
                    print(f'  [Full650+3D {prefix}] {ci + 1}/{len(crop_keys)} crops', flush=True)
        del m6, tok6
        gc.collect(); torch.cuda.empty_cache()

    for mm in (full3b_pool, full650_pool, full_struct3d, kac_3b_h32, kac_650_h28, kac_mask61):
        mm.flush()
    marker.write_text('ok', encoding='utf-8')
    print(f'[CacheV9-FullCtx] {prefix} COMPLETE', flush=True)

def ensure_v9_cache(df, uniprot_seqs: dict, esm3b_dir: pathlib.Path, esm650_dir: pathlib.Path, t5_dir: pathlib.Path,
                    out_dir: pathlib.Path, prefix: str, kac_mask: np.ndarray):
    out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_esm3b_window_cache(df, esm3b_dir, out_dir, prefix, batch_size=12)
    _ensure_esm650_window_cache(df, esm650_dir, out_dir, prefix, batch_size=32)
    _ensure_t5_window_cache(df, t5_dir, out_dir, prefix, batch_size=32)
    _ensure_full_protein_cache(df, uniprot_seqs, esm3b_dir, esm650_dir, out_dir, prefix, kac_mask, max_crop=510)

def load_v9_cache(out_dir: pathlib.Path, prefix: str):
    return dict(
        off_tok=np.load(out_dir / f'{prefix}_off_tok.npy'),
        off_res=np.load(out_dir / f'{prefix}_off_res.npy'),
        off_t5=np.load(out_dir / f'{prefix}_off_t5.npy'),
        esm3b_h32=np.load(out_dir / f'{prefix}_esm3b_h32.npy', mmap_mode='r'),
        esm3b_res=np.load(out_dir / f'{prefix}_esm3b_res.npy', mmap_mode='r'),
        esm3b_pool=np.load(out_dir / f'{prefix}_esm3b_pool.npy', mmap_mode='r'),
        esm650_h28=np.load(out_dir / f'{prefix}_esm650_h28.npy', mmap_mode='r'),
        esm650_pool=np.load(out_dir / f'{prefix}_esm650_pool.npy', mmap_mode='r'),
        t5_h20=np.load(out_dir / f'{prefix}_t5_h20.npy', mmap_mode='r'),
        t5_res=np.load(out_dir / f'{prefix}_t5_res.npy', mmap_mode='r'),
        t5_pool=np.load(out_dir / f'{prefix}_t5_pool.npy', mmap_mode='r'),
        contacts31=np.load(out_dir / f'{prefix}_contacts31.npy', mmap_mode='r'),
        struct8=np.load(out_dir / f'{prefix}_struct8.npy', mmap_mode='r'),
        full3b_pool=np.load(out_dir / f'{prefix}_full3b_pool.npy', mmap_mode='r'),
        full650_pool=np.load(out_dir / f'{prefix}_full650_pool.npy', mmap_mode='r'),
        full_struct3d=np.load(out_dir / f'{prefix}_full_struct3d.npy', mmap_mode='r'),
        kac_rows=np.load(out_dir / f'{prefix}_kac_rows.npy'),
        kac_full3b_h32=np.load(out_dir / f'{prefix}_kac_full3b_h32.npy', mmap_mode='r'),
        kac_full650_h28=np.load(out_dir / f'{prefix}_kac_full650_h28.npy', mmap_mode='r'),
        kac_full_mask=np.load(out_dir / f'{prefix}_kac_full_mask.npy', mmap_mode='r'),
    )
