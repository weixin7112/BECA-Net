import numpy as np
import pandas as pd
from metrics import eval_binary

PAPER_TABLE2 = {
    'Kcr': [
        ('DeepCap-Kcr', 0.8303, 0.6640, 0.9092, 0.8917),
        ('EDS-Kcr', 0.8410, 0.6863, 0.9204, 0.9129),
        ('DeepPTMPred', 0.7114, 0.5054, 0.8670, 0.8373),
        ('KAT-Net (paper)', 0.8532, 0.7094, 0.9303, 0.9204),
        ('KAT-Net-Seq (retrained)', 0.7862, 0.5885, 0.8780, 0.8594),
        ('KAT-Net++ V5', 0.8366, 0.6749, 0.9113, 0.8989),
        ('KAT-Net++ V7', 0.8377, 0.6757, 0.9137, 0.9024),
        ('KAT-Net++ V8', 0.8346, 0.6702, 0.9084, 0.8972),
    ],
    'Ksucc': [
        ('LMSuccSite', 0.6630, 0.2391, 0.8043, 0.2798),
        ('RLSuccSite', 0.6332, 0.2203, 0.7875, 0.2407),
        ('DeepPTMPred', 0.5877, 0.1851, 0.7418, 0.1962),
        ('KAT-Net (paper)', 0.6711, 0.2546, 0.8187, 0.3096),
        ('KAT-Net-Seq (retrained)', 0.5883, 0.2222, 0.7744, 0.2093),
        ('KAT-Net++ V5', 0.8267, 0.2983, 0.8196, 0.2555),
        ('KAT-Net++ V7', 0.8184, 0.2829, 0.8265, 0.2807),
        ('KAT-Net++ V8', 0.8320, 0.2864, 0.8163, 0.2689),
    ],
    'Kac': [
        ('MDDeepAce', 0.8672, 0.4813, 0.8739, 0.5638),
        ('TransPTM', 0.8800, 0.4952, 0.8477, 0.5187),
        ('DeepPTMPred', 0.8653, 0.4143, 0.8394, 0.5025),
        ('KAT-Net (paper)', 0.9267, 0.7332, 0.9579, 0.8212),
        ('KAT-Net-Seq (retrained)', 0.7921, 0.2238, 0.6503, 0.3079),
        ('KAT-Net++ V5', 0.8333, 0.2643, 0.7285, 0.3431),
        ('KAT-Net++ V7', 0.8352, 0.4094, 0.8102, 0.4822),
        ('KAT-Net++ V8', 0.8324, 0.4248, 0.8100, 0.4857),
    ],
}

PAPER_TABLE3 = [
    ('LMSuccSite', 0.7170, 0.0159, 0.4374, 0.0303, 0.8043, 0.0155, 0.7861, 0.0205),
    ('RLSuccSite', 0.6996, 0.0157, 0.4049, 0.0296, 0.7860, 0.0171, 0.7597, 0.0231),
    ('DeepPTMPred', 0.6701, 0.0153, 0.3472, 0.0291, 0.7403, 0.0157, 0.7200, 0.0225),
    ('KAT-Net (paper)', 0.7291, 0.0152, 0.4628, 0.0288, 0.8196, 0.0143, 0.8058, 0.0196),
    ('KAT-Net++ V5', 0.7153, 0.0115, 0.4463, 0.0255, 0.8189, 0.0148, 0.7843, 0.0205),
    ('KAT-Net++ V7', 0.7083, 0.0116, 0.4320, 0.0268, 0.8258, 0.0151, 0.7974, 0.0201),
    ('KAT-Net++ V8', 0.7023, 0.0116, 0.4252, 0.0275, 0.8158, 0.0156, 0.7881, 0.0210),
]

def run_table3_ksucc_repeats(y_ksucc, p_ksucc, thr_ksucc, n_repeats=100, seed=42):
    y = np.asarray(y_ksucc, dtype=int)
    p = np.asarray(p_ksucc, dtype=float)
    pos_ix = np.nonzero(y == 1)[0]
    neg_ix = np.nonzero(y == 0)[0]
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(n_repeats):
        sel_neg = rng.choice(neg_ix, size=len(pos_ix), replace=False)
        ix = np.concatenate([pos_ix, sel_neg])
        m = eval_binary(y[ix], p[ix], thr_ksucc)
        m['Repeat'] = rep + 1
        rows.append(m)
    rep_df = pd.DataFrame(rows)
    summary = {
        'Model': 'KAT-Net++ V9 (Multi-Backbone 3B-LoRA + FullCtx)',
        'ACC_mean': float(rep_df.ACC.mean()), 'ACC_sd': float(rep_df.ACC.std(ddof=1)),
        'MCC_mean': float(rep_df.MCC.mean()), 'MCC_sd': float(rep_df.MCC.std(ddof=1)),
        'AUROC_mean': float(rep_df.AUROC.mean()), 'AUROC_sd': float(rep_df.AUROC.std(ddof=1)),
        'AUPRC_mean': float(rep_df.AUPRC.mean()), 'AUPRC_sd': float(rep_df.AUPRC.std(ddof=1)),
    }
    return rep_df, summary

def build_comparison_tables(v9_metrics_by_task, v9_kac_prot_a, v9_table3_summary, out_dir):
    t2_rows = []
    for task in ('Kcr', 'Ksucc', 'Kac'):
        for name, acc, mcc, auroc, auprc in PAPER_TABLE2[task]:
            t2_rows.append(dict(Task=task, Model=name, ACC=acc, MCC=mcc, AUROC=auroc, AUPRC=auprc))
        m = v9_metrics_by_task[task]
        label = 'KAT-Net++ V9 (Protocol B: FullCtx + 3B-LoRA)' if task == 'Kac' else 'KAT-Net++ V9 (Multi-Backbone 3B-LoRA)'
        t2_rows.append(dict(Task=task, Model=label, ACC=m['ACC'], MCC=m['MCC'], AUROC=m['AUROC'], AUPRC=m['AUPRC']))
        if task == 'Kac' and v9_kac_prot_a is not None:
            t2_rows.append(dict(
                Task='Kac', Model='KAT-Net++ V9 (Protocol A: Protein-Isolated)',
                ACC=v9_kac_prot_a['ACC'], MCC=v9_kac_prot_a['MCC'],
                AUROC=v9_kac_prot_a['AUROC'], AUPRC=v9_kac_prot_a['AUPRC'],
            ))
    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(out_dir / 'Table2_comparison.csv', index=False)

    t3_rows = [
        dict(Model=n, ACC_mean=am, ACC_sd=asd, MCC_mean=mm, MCC_sd=msd,
             AUROC_mean=rm, AUROC_sd=rsd, AUPRC_mean=pm, AUPRC_sd=psd)
        for n, am, asd, mm, msd, rm, rsd, pm, psd in PAPER_TABLE3
    ]
    t3_rows.append(v9_table3_summary)
    t3_df = pd.DataFrame(t3_rows)
    t3_df.to_csv(out_dir / 'Table3_comparison.csv', index=False)

    macro_models = ['KAT-Net-Seq (retrained)', 'KAT-Net++ V5', 'KAT-Net++ V7', 'KAT-Net++ V8', 'KAT-Net (paper)']
    macro_rows = []
    for mname in macro_models:
        sub = t2_df[t2_df.Model == mname]
        if len(sub) == 3:
            macro_rows.append(dict(
                Model=mname, ACC=float(sub.ACC.mean()), MCC=float(sub.MCC.mean()),
                AUROC=float(sub.AUROC.mean()), AUPRC=float(sub.AUPRC.mean()),
            ))
    macro_rows.append(dict(
        Model='KAT-Net++ V9 (Multi-Backbone 3B-LoRA + FullCtx)',
        ACC=float(np.mean([v9_metrics_by_task[t]['ACC'] for t in ('Kcr', 'Ksucc', 'Kac')])),
        MCC=float(np.mean([v9_metrics_by_task[t]['MCC'] for t in ('Kcr', 'Ksucc', 'Kac')])),
        AUROC=float(np.mean([v9_metrics_by_task[t]['AUROC'] for t in ('Kcr', 'Ksucc', 'Kac')])),
        AUPRC=float(np.mean([v9_metrics_by_task[t]['AUPRC'] for t in ('Kcr', 'Ksucc', 'Kac')])),
    ))
    macro_df = pd.DataFrame(macro_rows)
    macro_df.to_csv(out_dir / 'test_macro_comparison.csv', index=False)

    delta_rows = []
    for task in ('Kcr', 'Ksucc', 'Kac'):
        v9 = v9_metrics_by_task[task]
        v8 = {n: (acc, mcc, roc, prc) for n, acc, mcc, roc, prc in PAPER_TABLE2[task]}['KAT-Net++ V8']
        v7 = {n: (acc, mcc, roc, prc) for n, acc, mcc, roc, prc in PAPER_TABLE2[task]}['KAT-Net++ V7']
        pp = {n: (acc, mcc, roc, prc) for n, acc, mcc, roc, prc in PAPER_TABLE2[task]}['KAT-Net (paper)']
        for idx_m, metric in enumerate(('ACC', 'MCC', 'AUROC', 'AUPRC')):
            delta_rows.append(dict(
                Task=task, Metric=metric, V9=v9[metric], V8=v8[idx_m], V7=v7[idx_m], Paper=pp[idx_m],
                Delta_vs_V8=v9[metric] - v8[idx_m],
                Delta_vs_V7=v9[metric] - v7[idx_m],
                Delta_vs_Paper=v9[metric] - pp[idx_m],
                Beats_V8=bool(v9[metric] > v8[idx_m]),
                Beats_V7=bool(v9[metric] > v7[idx_m]),
                Beats_Paper=bool(v9[metric] > pp[idx_m]),
            ))
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(out_dir / 'V9_deltas.csv', index=False)
    return t2_df, t3_df, macro_df, delta_df
