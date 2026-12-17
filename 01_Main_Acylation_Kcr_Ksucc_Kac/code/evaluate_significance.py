from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef

ROOT = Path(r"C:\Users\lenovo\.gemini\antigravity\scratch\KATNetPlus_V9")
INP = ROOT / "kaggle_outputs_a6_frozen_abl"
OUT = ROOT / "ablation_a6_frozen_final"
OUT.mkdir(parents=True, exist_ok=True)

te_in = pd.read_csv(INP / "a6_frozen_ablation/audited_data/test_inputs.csv")
te_lb = pd.read_csv(INP / "a6_frozen_ablation/audited_data/test_labels.csv")
te_df = te_in.merge(te_lb, on="Core_Key", how="inner")

p_full_npz = np.load(INP / "a6_abl_Full_test_probs.npz")
rng = np.random.default_rng(2026)
N_BOOT = 2000

sig_rows = []
for task in ["Kcr", "Ksucc", "Kac"]:
    y = te_df.loc[te_df["Task"] == task, f"{task}_Label"].to_numpy(int)
    n = len(y)
    p_ref = p_full_npz[f"{task}_raw"].astype(np.float64)
    pred_ref = (p_ref >= 0.50).astype(int)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n))

    for var in ["F-A1", "F-A2", "F-A3", "F-A4", "F-A5"]:
        p_ab = np.load(INP / f"a6_abl_{var}_test_probs.npz")[f"{task}_raw"].astype(np.float64)
        pred_ab = (p_ab >= 0.50).astype(int)

        c_ref = (pred_ref == y)
        c_ab = (pred_ab == y)
        b = int((c_ref & (~c_ab)).sum())
        c = int(((~c_ref) & c_ab).sum())
        p_mcn = float(chi2.sf(((abs(b - c) - 1.0) ** 2) / (b + c), 1)) if (b + c) > 0 else 1.0

        d_auc, d_prc, d_mcc = np.empty(N_BOOT), np.empty(N_BOOT), np.empty(N_BOOT)
        for bi in range(N_BOOT):
            ix = boot_idx[bi]
            yb = y[ix]
            if yb.min() == yb.max():
                d_auc[bi] = d_prc[bi] = d_mcc[bi] = 0.0
                continue
            d_auc[bi] = roc_auc_score(yb, p_ab[ix]) - roc_auc_score(yb, p_ref[ix])
            d_prc[bi] = average_precision_score(yb, p_ab[ix]) - average_precision_score(yb, p_ref[ix])
            d_mcc[bi] = matthews_corrcoef(yb, pred_ab[ix]) - matthews_corrcoef(yb, pred_ref[ix])

        def p2(arr):
            return float(min(1.0, 2.0 * min((arr >= 0).mean(), (arr <= 0).mean())))

        sig_rows.append({
            "Task": task, "Variant": var,
            "d_AUROC": float(roc_auc_score(y, p_ab) - roc_auc_score(y, p_ref)), "p_AUROC": p2(d_auc),
            "d_AUPRC": float(average_precision_score(y, p_ab) - average_precision_score(y, p_ref)), "p_AUPRC": p2(d_prc),
            "d_MCC": float(matthews_corrcoef(y, pred_ab) - matthews_corrcoef(y, pred_ref)), "p_MCC": p2(d_mcc),
            "p_McNemar": p_mcn,
        })

df_sig = pd.DataFrame(sig_rows)
df_sig.to_csv(OUT / "a6_frozen_significance_fixed050.csv", index=False)
for fn in ["a6_ablation_macro.csv", "a6_ablation_table2_fixed050.csv", "a6_ablation_table2_oof.csv", "a6_ablation_table3.csv"]:
    pd.read_csv(INP / fn).to_csv(OUT / fn, index=False)

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 200)
print(df_sig.to_string(index=False))
