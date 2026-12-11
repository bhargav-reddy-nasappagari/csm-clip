"""Metrics: AUROC with 95% bootstrap CI (1000 resamples), average precision, accuracy at threshold 0.
Scores are logits (fake = positive class); threshold 0 on the logit."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def bootstrap_auroc(y, s, n_boot=1000, seed=0, alpha=0.05):
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    while len(vals) < n_boot:
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():  # degenerate resample, redraw
            continue
        vals.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(roc_auc_score(y, s)), float(lo), float(hi)


def evaluate(y, logits, n_boot=1000, seed=0):
    y, logits = np.asarray(y).astype(int), np.asarray(logits, dtype=np.float64)
    auc, lo, hi = bootstrap_auroc(y, logits, n_boot, seed)
    return {"auroc": auc, "auroc_ci95": [lo, hi],
            "ap": float(average_precision_score(y, logits)),
            "acc_at_0": float(((logits > 0).astype(int) == y).mean()), "n": int(len(y))}


def within_ci(value, lo, hi):
    return lo <= value <= hi


# ---- v2: per-epoch validation metrics (conventions: label 1 = fake = positive class; "predicted fake" means logit > thr)
def stratified_bootstrap_auroc(y, s, n_boot=1000, seed=0, alpha=0.05):
    """AUROC with a percentile CI from resampling the fakes and the reals separately. Every resample contains both
    classes, so nothing is ever redrawn (the plain bootstrap above redraws degenerate resamples)."""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    assert len(pos) and len(neg), "AUROC needs both classes"
    rng = np.random.default_rng(seed)
    lab = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]
    vals = [roc_auc_score(lab, np.r_[pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))]])
            for _ in range(n_boot)]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(roc_auc_score(y, s)), float(lo), float(hi)


def threshold_metrics(logits, y, thr=0.0):
    """Accuracy, real recall (reals called real), fake recall (fakes called fake) and their mean at logit threshold thr."""
    logits, y = np.asarray(logits, dtype=np.float64), np.asarray(y).astype(int)
    fake = logits > thr
    real_recall = float((~fake[y == 0]).mean())
    fake_recall = float(fake[y == 1].mean())
    return {"acc": float((fake == (y == 1)).mean()), "real_recall": real_recall, "fake_recall": fake_recall,
            "balanced_acc": 0.5 * (real_recall + fake_recall)}


def val_epoch_metrics(logits, y, n_boot=1000, seed=0):
    """What is logged for the validation set after every epoch (the loss is added by the Trainer)."""
    auc, lo, hi = stratified_bootstrap_auroc(y, logits, n_boot, seed)
    m = threshold_metrics(logits, y, 0.0)
    return {"auroc": auc, "auroc_ci95": [lo, hi], "acc_at_0": m["acc"], "real_recall": m["real_recall"],
            "fake_recall": m["fake_recall"], "n": int(len(y))}


def paired_auroc_delta(y, a, b, n_boot=1000, seed=0, alpha=0.05):
    """AUROC(a) - AUROC(b) on the same images, CI from resampling the fakes and the reals separately. a, b: (n,) or
    (n_seeds, n); with several seeds the statistic is the mean difference and every seed sees the same resample."""
    y = np.asarray(y).astype(int)
    a, b = np.atleast_2d(np.asarray(a, dtype=np.float64)), np.atleast_2d(np.asarray(b, dtype=np.float64))
    assert a.shape == b.shape and a.shape[1] == len(y), (a.shape, b.shape, len(y))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    lab = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]

    def delta(idx):
        return float(np.mean([roc_auc_score(lab, u[idx]) - roc_auc_score(lab, v[idx]) for u, v in zip(a, b)]))

    rng = np.random.default_rng(seed)
    vals = [delta(np.r_[pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))]])
            for _ in range(n_boot)]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta_auroc": delta(np.r_[pos, neg]), "ci95": [float(lo), float(hi)]}