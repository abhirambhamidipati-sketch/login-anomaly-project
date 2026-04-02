# src/evaluate.py
"""
Evaluate ensemble results and save plots + metrics.
Reads data/anomaly_scores_ensemble.parquet (created by train_ensemble.py).
Produces:
 - plots/pr_curve.png
 - plots/score_histogram.png
 - plots/ensemble_metrics.json (contains AP, precision@k, recall@k, threshold info)
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

SCORES_PATH = "data/anomaly_scores_ensemble.parquet"
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

if not os.path.exists(SCORES_PATH):
    raise SystemExit(f"Missing ensemble scores at {SCORES_PATH}. Run src/train_ensemble.py first.")

df = pd.read_parquet(SCORES_PATH)
if 'is_attack' not in df.columns:
    # try to attach redteam labels if available
    redp = "data/redteam_user_day.parquet"
    if os.path.exists(redp):
        red = pd.read_parquet(redp)
        df = df.merge(red, on=['user','day'], how='left')
        df['is_attack'] = df['is_attack'].fillna(0).astype(int)
    else:
        df['is_attack'] = 0

y = df['is_attack'].values
scores = df['ensemble_score'].values

metrics = {}
# Average precision
if y.sum() > 0:
    ap = average_precision_score(y, scores)
else:
    ap = None
metrics['average_precision'] = None if ap is None else float(ap)

# precision-recall curve and plot
if ap is not None:
    precisions, recalls, thresholds = precision_recall_curve(y, scores)
    plt.figure(figsize=(6,4))
    plt.plot(recalls, precisions, lw=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Ensemble)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_path = os.path.join(PLOTS_DIR, "pr_curve.png")
    plt.savefig(pr_path)
    plt.close()
    metrics['pr_curve'] = pr_path
else:
    metrics['pr_curve'] = None

# Precision@k (top 1%, top 5%)
def precision_at_k(y_true, scores, k):
    order = np.argsort(-scores)
    topk = order[:k]
    return y_true.take(topk).sum() / float(k)

for pct in [0.01, 0.05, 0.1]:
    k = max(1, int(len(scores) * pct))
    if y.sum() == 0:
        p_at_k = None
    else:
        p_at_k = precision_at_k(y, scores, k)
    metrics[f'precision_at_{int(pct*100)}pct'] = None if p_at_k is None else float(p_at_k)

# Histogram of ensemble scores
plt.figure(figsize=(6,4))
plt.hist(scores, bins=40)
plt.xlabel("Ensemble score")
plt.ylabel("Count")
plt.title("Ensemble score distribution")
hist_path = os.path.join(PLOTS_DIR, "score_histogram.png")
plt.tight_layout()
plt.savefig(hist_path)
plt.close()
metrics['score_histogram'] = hist_path

# If we have ground truth, compute confusion at threshold = top 1% cutoff
if y.sum() > 0:
    k = max(1, int(len(scores) * 0.01))
    thr = np.sort(scores)[-k] if k>0 else np.max(scores)
    preds = (scores >= thr).astype(int)
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)
    metrics.update({
        "threshold_top1pct": float(thr),
        "precision_top1pct": float(precision),
        "recall_top1pct": float(recall),
        "f1_top1pct": float(f1),
        "n_ground_truth_positives": int(y.sum())
    })

# save metrics JSON
metrics_path = os.path.join(PLOTS_DIR, "ensemble_metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print("Saved evaluation metrics to", metrics_path)
print("Saved plots to", PLOTS_DIR)
