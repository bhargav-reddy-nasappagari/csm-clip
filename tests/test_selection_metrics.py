"""Torch-free tests: v2 per-epoch validation metrics, label/threshold conventions, the D026 selection rule."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.metrics import evaluate, stratified_bootstrap_auroc, threshold_metrics, val_epoch_metrics
from src.selection import at_val_threshold, select_epoch, youden_threshold


# ---- conventions: label 1 = fake = positive; predicted fake iff logit > threshold
def test_threshold_metrics_hand_computed():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    z = np.array([2.0, 0.5, -0.5, -3.0, -1.0, -2.0, 0.0, 0.3, -0.2, -4.0])
    m = threshold_metrics(z, y, 0.0)
    assert m["fake_recall"] == 2 / 4                        # 2.0 and 0.5 are called fake
    assert m["real_recall"] == 5 / 6                        # only 0.3 is called fake; exactly 0.0 counts as real
    assert m["acc"] == (2 + 5) / 10
    assert m["balanced_acc"] == pytest.approx(0.5 * (0.5 + 5 / 6))
    m2 = threshold_metrics(z, y, -0.6)                      # a lower threshold calls more things fake
    assert m2["fake_recall"] == 3 / 4 and m2["real_recall"] == 3 / 6      # reals 0.0, 0.3 and -0.2 are now called fake


def test_accuracy_at_0_agrees_with_the_test_metric():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    z = rng.normal(size=400) + 1.2 * y - 0.3
    assert threshold_metrics(z, y, 0.0)["acc"] == evaluate(y, z, n_boot=10)["acc_at_0"]


def test_acc_is_the_weighted_mean_of_recalls():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(130, int), np.zeros(470, int)]
    z = rng.normal(size=600) + 1.0 * y
    m = threshold_metrics(z, y, 0.4)
    assert m["acc"] == pytest.approx((130 * m["fake_recall"] + 470 * m["real_recall"]) / 600)


def test_sigmoid_and_logit_conventions_agree():
    z = np.array([-5.0, -0.1, 0.0, 0.1, 5.0])
    p = 1 / (1 + np.exp(-z))
    assert ((z > 0) == (p > 0.5)).tolist() == [True, True, True, True, True]   # threshold 0 on the logit is p > 0.5 (p == 0.5 is real)


# ---- AUROC and its CI
def test_val_epoch_metrics_point_estimate_is_sklearn_auroc():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 600)
    z = rng.normal(size=600) + 1.5 * y
    m = val_epoch_metrics(z, y, n_boot=200)
    assert m["auroc"] == pytest.approx(roc_auc_score(y, z))
    assert m["auroc_ci95"][0] < m["auroc"] < m["auroc_ci95"][1] and m["n"] == 600
    assert set(m) == {"auroc", "auroc_ci95", "acc_at_0", "real_recall", "fake_recall", "n"}


def test_stratified_bootstrap_is_deterministic_and_has_sensible_width():
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(300, int), np.zeros(300, int)]
    z = rng.normal(size=600) + 1.4 * y
    a, b = stratified_bootstrap_auroc(y, z, 300, seed=7), stratified_bootstrap_auroc(y, z, 300, seed=7)
    assert a == b
    assert 0.02 < (a[2] - a[1]) / 2 < 0.04                  # about +-0.02 at 300 + 300 images, as the plan assumed


def test_stratified_bootstrap_handles_tiny_sets_without_redraws():
    y = np.array([1, 0, 1, 0])
    z = np.array([1.0, -1.0, 0.5, -0.5])
    auc, lo, hi = stratified_bootstrap_auroc(y, z, 50)
    assert auc == 1.0 and lo == hi == 1.0
    with pytest.raises(AssertionError):
        stratified_bootstrap_auroc(np.ones(4, int), z, 10)


# ---- the D026 selection rule
def hist(*aucs):
    return [{"epoch": i + 1, "val_auroc": a} for i, a in enumerate(aucs)]


def test_select_epoch_rule():
    assert select_epoch(hist(0.90, 0.93, 0.95, 0.94, 0.945), tol=0.005) == 3          # clear maximum
    assert select_epoch(hist(0.90, 0.946, 0.95, 0.949, 0.947), tol=0.005) == 2        # earliest within 0.005 of 0.95
    assert select_epoch(hist(0.90, 0.944, 0.95, 0.949, 0.947), tol=0.005) == 3        # 0.944 is just outside the band
    assert select_epoch(hist(0.90, 0.95, 0.95, 0.95, 0.95), tol=0.005) == 2           # ties keep the earlier epoch
    assert select_epoch(hist(0.90, 0.93, 0.95, 0.94, 0.945), tol=0.0) == 3
    assert select_epoch(hist(0.9, 0.95, 0.95), tol=0.0) == 2                          # tol 0 = the v1 rule (strict maximum, earlier on ties)
    assert select_epoch(hist(0.97), tol=0.005) == 1
    with pytest.raises(AssertionError):
        select_epoch([], 0.005)


def test_select_epoch_does_not_look_at_the_order_of_the_records():
    h = hist(0.90, 0.946, 0.95, 0.949, 0.947)
    assert select_epoch(h[::-1], 0.005) == select_epoch(h, 0.005) == 2


# ---- the validation-derived threshold
def test_youden_threshold_separable_and_shifted():
    y = np.r_[np.ones(50, int), np.zeros(50, int)]
    z = np.r_[np.linspace(-3, 4, 50), np.linspace(-9, -4, 50)]      # fakes mostly above reals, all shifted negative
    thr = youden_threshold(z, y)
    m = threshold_metrics(z, y, thr)
    assert -4.0 <= thr < -3.0 and m["balanced_acc"] == 1.0           # perfectly separable: the threshold sits in the gap
    assert threshold_metrics(z, y, 0.0)["balanced_acc"] < 1.0        # while threshold 0 would miss many fakes


def test_youden_threshold_is_optimal_and_deterministic():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    z = rng.normal(size=300) + 0.8 * y - 1.0
    thr = youden_threshold(z, y)
    best = max(0.5 * (threshold_metrics(z, y, t)["fake_recall"] + threshold_metrics(z, y, t)["real_recall"])
               for t in np.r_[z.min() - 1, z])
    assert threshold_metrics(z, y, thr)["balanced_acc"] == pytest.approx(best)
    assert youden_threshold(z, y) == thr


def test_at_val_threshold_uses_validation_only():
    rng = np.random.default_rng(5)
    yv = rng.integers(0, 2, 200); zv = rng.normal(size=200) + 2 * yv - 3
    yt = rng.integers(0, 2, 200); zt = rng.normal(size=200) + 2 * yt - 3
    out = at_val_threshold(zv, yv, zt, yt)
    assert out["threshold"] == youden_threshold(zv, yv)             # derived from validation alone
    assert out["acc"] == threshold_metrics(zt, yt, out["threshold"])["acc"]
    assert out["val"]["balanced_acc"] >= threshold_metrics(zv, yv, 0.0)["balanced_acc"]
    zt2 = zt.copy()
    assert at_val_threshold(zv, yv, zt2 + 5, yt)["threshold"] == out["threshold"]   # changing test logits cannot move it