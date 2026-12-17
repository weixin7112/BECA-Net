import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

def _exact_mcc_at_prior(tpr, tnr, prior):
    p = float(prior)
    q = 1.0 - p
    tp = p * tpr
    fn = p * (1.0 - tpr)
    tn = q * tnr
    fp = q * (1.0 - tnr)
    den = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    return (tp * tn - fp * fn) / den

def select_task_threshold(y, p, task_name='Kcr', min_pos_rate=0.0, max_pos_rate=1.0):
    y = np.asarray(y, dtype=np.int32)
    p = np.asarray(p, dtype=np.float64)
    grid = np.unique(np.concatenate([
        np.linspace(0.03, 0.97, 380),
        np.quantile(p, np.linspace(0.02, 0.98, 250)),
    ]))
    pos = y == 1
    neg = ~pos
    n_pos = max(1, int(pos.sum()))
    n_neg = max(1, int(neg.sum()))
    nat_prior = float(pos.mean())

    tprs = np.array([(p[pos] >= t).sum() / n_pos for t in grid], dtype=np.float64)
    tnrs = np.array([(p[neg] < t).sum() / n_neg for t in grid], dtype=np.float64)
    pos_rates = np.array([(p >= t).mean() for t in grid], dtype=np.float64)

    if task_name == 'Kcr':
        obj = _exact_mcc_at_prior(tprs, tnrs, 0.50)
    elif task_name == 'Ksucc':
        obj = (
            0.25 * _exact_mcc_at_prior(tprs, tnrs, 0.08)
            + 0.25 * _exact_mcc_at_prior(tprs, tnrs, 0.15)
            + 0.25 * _exact_mcc_at_prior(tprs, tnrs, 0.25)
            + 0.25 * _exact_mcc_at_prior(tprs, tnrs, 0.50)
        )
    else:

        obj = 0.85 * _exact_mcc_at_prior(tprs, tnrs, nat_prior) + 0.15 * _exact_mcc_at_prior(tprs, tnrs, 0.20)

    valid = (pos_rates >= min_pos_rate) & (pos_rates <= max_pos_rate)
    if valid.any():
        masked_obj = np.where(valid, obj, -1e9)
        best_idx = int(np.argmax(masked_obj))
    else:
        best_idx = int(np.argmax(obj))

    thr = float(grid[best_idx])
    pred = (p >= thr).astype(int)
    return dict(
        threshold=thr,
        ACC=float(accuracy_score(y, pred)),
        Balanced_ACC=float(0.5 * (tprs[best_idx] + tnrs[best_idx])),
        MCC=float(matthews_corrcoef(y, pred)),
        Recall=float(tprs[best_idx]),
        Specificity=float(tnrs[best_idx]),
        Pred_Pos_Rate=float(pos_rates[best_idx]),
    )

def eval_binary(y, p, thr):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= float(thr)).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return dict(
        N=int(len(y)), Positive=int((y == 1).sum()), Negative=int((y == 0).sum()),
        ACC=float(accuracy_score(y, pred)),
        MCC=float(matthews_corrcoef(y, pred)) if len(set(pred)) > 1 else 0.0,
        AUROC=float(roc_auc_score(y, p)),
        AUPRC=float(average_precision_score(y, p)),
        F1=float(f1_score(y, pred, zero_division=0)),
        Precision=float(tp / max(tp + fp, 1)),
        Recall=float(tp / max(tp + fn, 1)),
        Specificity=float(tn / max(tn + fp, 1)),
        TP=tp, FP=fp, TN=tn, FN=fn,
    )
