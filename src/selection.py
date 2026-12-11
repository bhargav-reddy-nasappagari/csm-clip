"""v2 checkpoint selection and validation-threshold diagnostics (decision D026, written before any v2 run). Torch-free.

Selection rule: take the highest validation AUROC over the epochs, then the EARLIEST epoch whose validation AUROC is
within `tol` of that maximum (tol = 0.005 for v2). tol = 0 is the v1 rule (strict maximum, ties keep the earlier epoch).
Validation = one whole unseen generator + reals (splits_v2), 600 images, AUROC CI about +-0.02: the tolerance says
"do not chase differences smaller than the noise", and the curve and val loss are inspected as well.

Threshold diagnostic (secondary, never tuned on test): the threshold maximising balanced accuracy on validation
(Youden's J) is applied to the test logits. A threshold chosen on one unseen generator need not transfer to another.
"""
import numpy as np

from src.metrics import threshold_metrics


def select_epoch(history, tol=0.0):
    """history: records with 'epoch' and 'val_auroc'. Returns the selected epoch number."""
    recs = [(int(r["epoch"]), float(r["val_auroc"])) for r in history]
    assert recs, "no epochs to select from"
    top = max(a for _, a in recs)
    return min(e for e, a in recs if a >= top - tol - 1e-12)


def youden_threshold(logits, y):
    """Logit threshold maximising TPR - FPR (fake = positive; predicted fake iff logit > thr). Ties go to the
    threshold closest to 0, then the smaller one."""
    logits, y = np.asarray(logits, dtype=np.float64), np.asarray(y).astype(int)
    pos, neg = np.sort(logits[y == 1]), np.sort(logits[y == 0])
    assert len(pos) and len(neg)
    cand = np.r_[logits.min() - 1.0, np.unique(logits)]
    tpr = 1.0 - np.searchsorted(pos, cand, side="right") / len(pos)
    fpr = 1.0 - np.searchsorted(neg, cand, side="right") / len(neg)
    j = tpr - fpr
    best = np.flatnonzero(j >= j.max() - 1e-12)
    order = np.lexsort((cand[best], np.abs(cand[best])))
    return float(cand[best][order[0]])


def at_val_threshold(val_logits, val_y, test_logits, test_y):
    """Threshold from validation, applied to test. Returns test metrics plus the threshold and the validation metrics."""
    thr = youden_threshold(val_logits, val_y)
    out = threshold_metrics(test_logits, test_y, thr)
    out["threshold"] = thr
    out["val"] = threshold_metrics(val_logits, val_y, thr)
    return out