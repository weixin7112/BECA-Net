import argparse, gc, json, math, pathlib, random, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from data_preparation import fetch_uniprot_fastas, attach_full_protein_alignment, norm_prot, UNIPROT_RE
from protein_context import ensure_v9_cache, load_v9_cache
from losses_and_ema import CGDLHNetV9, ModelEMA, v9_kac_loss, symmetric_kl_loss
from tabular_experts_v9 import (
    build_explicit_features_v9, FoldTripleFeaturizerV9,
    fit_lgbm, fit_catboost, MultiViewKernelExpertV9,
    fit_nondegenerate_stacker, apply_nondegenerate_stacker,
)
from metrics import select_task_threshold, eval_binary
from run_v9 import (
    V9KacFullDataset, collate_kac, _forward_batch, predict_model,
    _load_trainable_state, _make_kac_model, _blend_ema_states, seed_all,
)

KAC_FAMS = ['nn_3b', 'nn_650', 'lgbm', 'cat', 'kernel']

def prepare_orig_kac_data(repo: pathlib.Path, out: pathlib.Path):
    out.mkdir(parents=True, exist_ok=True)
    root = repo / 'datasets'
    dyn = pd.read_csv(next((root / 'data_cleaned').glob('*.csv')))
    nh = pd.read_csv(root / 'Kac' / 'NHAC.csv')


    seq_meta = {}
    for r in nh.itertuples(index=False):
        s = r.seq_61.strip('-')
        up = r.unique_id.split(';')
        prot = norm_prot(up[0])
        pos1b = int(up[1]) if len(up) > 1 and up[1].isdigit() else -1
        plen = int(up[2]) if len(up) > 2 and up[2].isdigit() else -1
        if s not in seq_meta:
            seq_meta[s] = (prot if UNIPROT_RE.match(prot) else '', pos1b, plen, prot)

    kac_dev = dyn[dyn['Kac_Label'] != -1].copy().reset_index(drop=True)
    assert len(kac_dev) == 5311
    assert int((kac_dev['Kac_Label'] == 1).sum()) == 761
    assert int((kac_dev['Kac_Label'] == 0).sum()) == 4550
    kac_dev['UniProt_Acc'] = [seq_meta[s][0] for s in kac_dev['Dynamic_Sequence']]
    kac_dev['Site_Pos_1b'] = [seq_meta[s][1] for s in kac_dev['Dynamic_Sequence']]
    kac_dev['Prot_Len_Hdr'] = [seq_meta[s][2] for s in kac_dev['Dynamic_Sequence']]
    kac_dev['Protein'] = [seq_meta[s][3] for s in kac_dev['Dynamic_Sequence']]


    nh_te = nh[nh['set'] == 'test'].copy().reset_index(drop=True)
    te_rows = []
    dev_seq_set = set(kac_dev['Dynamic_Sequence'])
    dev_test_seq_set = set(kac_dev.loc[kac_dev['Split'] == 'test', 'Dynamic_Sequence'])
    for i, r in enumerate(nh_te.itertuples(index=False)):
        raw = r.seq_61
        left = len(raw) - len(raw.lstrip('-'))
        s = raw.strip('-')
        c = 30 - left
        up = r.unique_id.split(';')
        prot = norm_prot(up[0])
        pos1b = int(up[1]) if len(up) > 1 and up[1].isdigit() else -1
        plen = int(up[2]) if len(up) > 2 and up[2].isdigit() else -1
        te_rows.append(dict(
            Core_Key=f'kac_test_{i}', Dynamic_Sequence=s, Center_K_Index=c, Length=len(s),
            Task='Kac', Source_ID=r.unique_id, Protein=prot,
            UniProt_Acc=prot if UNIPROT_RE.match(prot) else '',
            Site_Pos_1b=pos1b, Prot_Len_Hdr=plen, Kac_Label=int(r.label),
            In_Orig_Train_CSV=int(s in dev_seq_set),
            In_Orig_Split_Test=int(s in dev_test_seq_set),
        ))
    kac_test = pd.DataFrame(te_rows)
    assert len(kac_test) == 1092 and int((kac_test['Kac_Label'] == 1).sum()) == 150

    all_accs = set(kac_dev['UniProt_Acc']) | set(kac_test['UniProt_Acc'])
    all_accs.discard('')
    uni = fetch_uniprot_fastas(all_accs, out / 'uniprot_kac_seqs.json')
    kac_dev = attach_full_protein_alignment(kac_dev, uni)
    kac_test = attach_full_protein_alignment(kac_test, uni)

    kac_dev.to_csv(out / 'kac_orig_dev.csv', index=False)
    kac_test.to_csv(out / 'kac_orig_test.csv', index=False)
    info = dict(
        protocol='DIAGNOSTIC_ORIG_CSV_REPRO (CONTAINS 1,049 Split==test ROWS FROM PAPER CSV)',
        dev_rows=len(kac_dev), dev_pos=int((kac_dev['Kac_Label'] == 1).sum()), dev_neg=int((kac_dev['Kac_Label'] == 0).sum()),
        dev_split_counts=kac_dev['Split'].value_counts().to_dict(),
        test_rows=len(kac_test), test_pos=int((kac_test['Kac_Label'] == 1).sum()), test_neg=int((kac_test['Kac_Label'] == 0).sum()),
        test_rows_in_orig_train_csv=int(kac_test['In_Orig_Train_CSV'].sum()),
        test_rows_unseen_in_orig_csv=int((kac_test['In_Orig_Train_CSV'] == 0).sum()),
        dev_full_matched=f"{int(kac_dev['Has_Full_Seq'].sum())}/{len(kac_dev)}",
        test_full_matched=f"{int(kac_test['Has_Full_Seq'].sum())}/{len(kac_test)}",
    )
    (out / 'diag_audit.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2), flush=True)
    return kac_dev, kac_test, uni

def train_kac_4ep(kind, df, cache, tr_idx, esm3b_dir, esm650_dir, scaler_s3d, epochs=4, seed=42):
    seed_all(seed)
    dev = torch.device('cuda')
    bs = 40 if kind == 'esm3b' else 48
    lr_lora = 3.0e-5 if kind == 'esm3b' else 3.8e-5
    lr_head = 1.3e-4

    tr_ld = DataLoader(V9KacFullDataset(df, cache, tr_idx, kind, scaler_s3d, with_labels=True),
                       batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_kac, drop_last=True)
    model = _make_kac_model(kind, esm3b_dir, esm650_dir).to(dev)
    ema = ModelEMA(model, decay=0.985)
    opt = torch.optim.AdamW(model.param_groups(lr_lora=lr_lora, lr_head=lr_head, wd=0.03))
    scaler = torch.amp.GradScaler('cuda')
    y_tr = df.iloc[tr_idx]['Kac_Label'].to_numpy(int)
    pos_w = math.sqrt(max(1.0, float((y_tr == 0).sum()) / max(1.0, float((y_tr == 1).sum()))))

    st3, st4 = None, None
    for ep in range(1, epochs + 1):
        model.train()
        tot, nst = 0.0, 0
        for step, b in enumerate(tr_ld):
            prog = ((ep - 1) + (step + 1) / max(len(tr_ld), 1)) / max(epochs, 1)
            warm = min(1.0, ((ep - 1) * len(tr_ld) + step + 1) / max(len(tr_ld) * 0.8, 1.0))
            cos = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]['lr'] = lr_lora * warm * cos
            opt.param_groups[1]['lr'] = lr_head * warm * cos
            opt.zero_grad(set_to_none=True)
            yb = b['y'].to(dev)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                lg1 = _forward_batch(model, b, dev)
                lg2 = _forward_batch(model, b, dev)
                loss = 0.5 * (v9_kac_loss(lg1, yb, pos_weight=pos_w) + v9_kac_loss(lg2, yb, pos_weight=pos_w)) + 0.30 * symmetric_kl_loss(lg1, lg2)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); ema.update(model)
            tot += float(loss.item()); nst += 1
        print(f'  [OrigKac-{kind}] ep={ep} loss={tot/max(nst,1):.4f}', flush=True)
        if ep == epochs - 1:
            st3 = ema.state_dict_cpu()
        elif ep == epochs:
            st4 = ema.state_dict_cpu()
    st = _blend_ema_states(st3, st4, 0.45, 0.55)
    del model, opt, scaler, ema, st3, st4
    gc.collect(); torch.cuda.empty_cache()
    return st

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=pathlib.Path, required=True)
    ap.add_argument('--work', type=pathlib.Path, required=True)
    ap.add_argument('--cache', type=pathlib.Path, required=True)
    ap.add_argument('--esm3b', type=pathlib.Path, required=True)
    ap.add_argument('--esm650', type=pathlib.Path, required=True)
    ap.add_argument('--t5', type=pathlib.Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = args.work / 'data'
    res_dir = args.work / 'results'
    res_dir.mkdir(parents=True, exist_ok=True)

    dev_df, test_df, uni = prepare_orig_kac_data(args.repo, data_dir)

    print('\n=== Caching Kac Orig Dev (5,311) + Test (1,092) ===', flush=True)
    ensure_v9_cache(dev_df, uni, args.esm3b, args.esm650, args.t5, args.cache, 'kac_dev', np.ones(len(dev_df), dtype=bool))
    ensure_v9_cache(test_df, uni, args.esm3b, args.esm650, args.t5, args.cache, 'kac_test', np.ones(len(test_df), dtype=bool))
    d_cache = load_v9_cache(args.cache, 'kac_dev')
    t_cache = load_v9_cache(args.cache, 'kac_test')

    Xd_bio, Xd_m31, Xd_m61 = build_explicit_features_v9(dev_df, d_cache['contacts31'], d_cache['struct8'], d_cache['off_res'], d_cache['full_struct3d'])
    Xt_bio, Xt_m31, Xt_m61 = build_explicit_features_v9(test_df, t_cache['contacts31'], t_cache['struct8'], t_cache['off_res'], t_cache['full_struct3d'])

    N_dev, N_test = len(dev_df), len(test_df)
    folds = dev_df['Fold'].to_numpy(int)
    y_dev = dev_df['Kac_Label'].to_numpy(int)
    y_test = test_df['Kac_Label'].to_numpy(int)
    all_te = np.arange(N_test, dtype=np.int64)
    dev_gpu = torch.device('cuda')

    oof = {f: np.zeros(N_dev, dtype=np.float64) for f in KAC_FAMS}
    te_acc = {f: np.zeros(N_test, dtype=np.float64) for f in KAC_FAMS}

    for fold in range(1, 6):
        tf = time.time()
        inner_fold = (fold % 5) + 1
        va_idx = np.nonzero(folds == fold)[0]
        tr_idx = np.nonzero(folds != fold)[0]
        tr_in = np.nonzero((folds != fold) & (folds != inner_fold))[0]
        va_in = np.nonzero(folds == inner_fold)[0]
        print(f'\n=== Orig-Kac Fold {fold}/5 (tr={len(tr_idx)}, va={len(va_idx)}) ===', flush=True)

        s3d_sc = StandardScaler().fit(np.asarray(d_cache['full_struct3d'][tr_idx], dtype=np.float32))
        for kind, fam in [('esm3b', 'nn_3b'), ('esm650', 'nn_650')]:
            st = train_kac_4ep(kind, dev_df, d_cache, tr_idx, args.esm3b, args.esm650, s3d_sc, epochs=4, seed=42 + 10 * fold)
            m = _make_kac_model(kind, args.esm3b, args.esm650).to(dev_gpu)
            _load_trainable_state(m, st)
            va_ld = DataLoader(V9KacFullDataset(dev_df, d_cache, va_idx, kind, s3d_sc, with_labels=False), batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_kac)
            te_ld = DataLoader(V9KacFullDataset(test_df, t_cache, all_te, kind, s3d_sc, with_labels=False), batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_kac)
            oof[fam][va_idx] = predict_model(m, va_ld, dev_gpu).ravel()
            te_acc[fam] += predict_model(m, te_ld, dev_gpu).ravel() / 5.0
            del m; gc.collect(); torch.cuda.empty_cache()


        ft_in = FoldTripleFeaturizerV9(use_full_ctx=True, seed=42 + fold)
        Xti = ft_in.fit_transform(d_cache, Xd_bio, tr_in, y_dev[tr_in])
        Xvi = ft_in.transform(d_cache, Xd_bio, va_in)
        _, n_lgb = fit_lgbm(Xti, y_dev[tr_in], Xvi, y_dev[va_in], seed=42 + fold)
        _, n_cat = fit_catboost(Xti, y_dev[tr_in], Xvi, y_dev[va_in], seed=42 + fold)
        ki = MultiViewKernelExpertV9(use_full_ctx=True, seed=42 + fold).fit(d_cache, Xd_bio, Xd_m31, Xd_m61, tr_in, y_dev[tr_in])
        best_reg, _, _ = ki.select_reg(d_cache, Xd_bio, Xd_m31, Xd_m61, va_in, y_dev[va_in])

        ft = FoldTripleFeaturizerV9(use_full_ctx=True, seed=142 + fold)
        Xtr = ft.fit_transform(d_cache, Xd_bio, tr_idx, y_dev[tr_idx])
        Xva = ft.transform(d_cache, Xd_bio, va_idx)
        Xte = ft.transform(t_cache, Xt_bio, all_te)
        m_lgb, _ = fit_lgbm(Xtr, y_dev[tr_idx], n_estimators=n_lgb, seed=142 + fold)
        m_cat, _ = fit_catboost(Xtr, y_dev[tr_idx], iterations=n_cat, seed=142 + fold)
        m_ker = MultiViewKernelExpertV9(use_full_ctx=True, reg=best_reg, seed=142 + fold).fit(d_cache, Xd_bio, Xd_m31, Xd_m61, tr_idx, y_dev[tr_idx], regs=(best_reg,))
        m_ker.selected_reg = best_reg

        oof['lgbm'][va_idx] = m_lgb.predict_proba(Xva)[:, 1]
        oof['cat'][va_idx] = m_cat.predict_proba(Xva)[:, 1]
        oof['kernel'][va_idx] = m_ker.predict_proba(d_cache, Xd_bio, Xd_m31, Xd_m61, va_idx)
        te_acc['lgbm'] += m_lgb.predict_proba(Xte)[:, 1] / 5.0
        te_acc['cat'] += m_cat.predict_proba(Xte)[:, 1] / 5.0
        te_acc['kernel'] += m_ker.predict_proba(t_cache, Xt_bio, Xt_m31, Xt_m61, all_te) / 5.0

        print(f'  Fold {fold} done ({(time.time()-tf)/60:.1f} min) | OOF AUPRC=' +
              str({f: round(float(average_precision_score(y_dev[va_idx], oof[f][va_idx])), 4) for f in KAC_FAMS}), flush=True)


    sp, oof_p = fit_nondegenerate_stacker(y_dev, folds, oof)
    pol = select_task_threshold(y_dev, oof_p, task_name='Kac')
    thr = pol['threshold']
    te_p = apply_nondegenerate_stacker(te_acc, sp)


    rows = []
    rows.append(dict(Scope='OOF_All_5311 (Paper CSV)', **eval_binary(y_dev, oof_p, thr)))
    m_oof_nt = (dev_df['Split'] != 'test').to_numpy()
    rows.append(dict(Scope='OOF_Split_NotTest_4262', **eval_binary(y_dev[m_oof_nt], oof_p[m_oof_nt], thr)))
    rows.append(dict(Scope='TEST_Full_1092 (LEAKED_ORIG_CSV_REPRO)', **eval_binary(y_test, te_p, thr)))
    m_leaked = test_df['In_Orig_Train_CSV'].to_numpy() == 1
    m_unseen = ~m_leaked
    if m_leaked.any() and len(set(y_test[m_leaked])) > 1:
        rows.append(dict(Scope=f'TEST_Subset_InOrigCSV_{int(m_leaked.sum())}', **eval_binary(y_test[m_leaked], te_p[m_leaked], thr)))
    if m_unseen.any() and len(set(y_test[m_unseen])) > 1:
        rows.append(dict(Scope=f'TEST_Subset_TrulyUnseen_{int(m_unseen.sum())}', **eval_binary(y_test[m_unseen], te_p[m_unseen], thr)))


    fam_rows = []
    for f in KAC_FAMS:
        fam_rows.append(dict(
            Family=f, Weight=sp['weights'][f],
            OOF_AUROC=float(roc_auc_score(y_dev, oof[f])),
            OOF_AUPRC=float(average_precision_score(y_dev, oof[f])),
            TEST_AUROC=float(roc_auc_score(y_test, te_acc[f])),
            TEST_AUPRC=float(average_precision_score(y_test, te_acc[f])),
        ))

    res_df = pd.DataFrame(rows)
    fam_df = pd.DataFrame(fam_rows)
    res_df.to_csv(res_dir / 'kac_orig_diag_metrics.csv', index=False)
    fam_df.to_csv(res_dir / 'kac_orig_diag_families.csv', index=False)
    (res_dir / 'kac_orig_diag_lock.json').write_text(json.dumps({'stacker': sp, 'policy': pol, 'elapsed_min': round((time.time()-t0)/60, 1)}, indent=2), encoding='utf-8')


    for fn in ('kac_orig_diag_metrics.csv', 'kac_orig_diag_families.csv', 'kac_orig_diag_lock.json'):
        (args.work.parent / fn).write_bytes((res_dir / fn).read_bytes())

    print(f'\n=== KAC ORIG-CSV DIAGNOSTIC COMPLETE in {(time.time()-t0)/60:.1f} min ===', flush=True)
    print(res_df[['Scope', 'N', 'Positive', 'Negative', 'ACC', 'MCC', 'AUROC', 'AUPRC', 'TP', 'FP', 'TN', 'FN']].to_string(index=False))
    print('\n--- Family Breakdown ---')
    print(fam_df.to_string(index=False))

if __name__ == '__main__':
    main()
