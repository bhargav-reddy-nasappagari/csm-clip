"""Torch-free tests for src/v2_baseline.py on synthetic run folders shaped like final_test()'s output."""
import json
import os

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import v2_baseline as B

N_TEST = 200


def make_run(root, seed, final_shift=0.0, sel_shift=0.3, epochs=5, sel_epoch=3):
    """One finished run folder: results.json, predictions.npz, val_ep*.npz."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(N_TEST // 2, int), np.zeros(N_TEST // 2, int)]
    base = np.random.default_rng(99)                              # same test images and labels for every seed
    noise = base.normal(size=N_TEST)
    final = noise + (1.0 + final_shift) * y + rng.normal(scale=0.3, size=N_TEST)
    sel = noise + (1.0 + sel_shift) * y + rng.normal(scale=0.3, size=N_TEST)
    name = f"midjourney_controlled_v2_plain_seed{seed}"
    d = os.path.join(root, name)
    os.makedirs(d)
    np.savez(os.path.join(d, "predictions.npz"), labels=y, final_logits=final, best_val_logits=sel,
             indices=np.arange(N_TEST) * 2 + 1)
    hist = []
    for e in range(1, epochs + 1):
        vy = np.r_[np.ones(30, int), np.zeros(30, int)]
        vz = rng.normal(size=60) + 0.5 * e * vy
        np.savez(os.path.join(d, f"val_ep{e}.npz"), logits=vz, labels=vy)
        hist.append({"epoch": e, "step": 100 * e, "train_loss": 1.0 / e, "val_auroc": float(roc_auc_score(vy, vz)),
                     "val_auroc_ci95": [0.5, 0.99], "val_loss": 0.5 - 0.05 * e, "val_acc_at_0": 0.6,
                     "val_real_recall": 0.9, "val_fake_recall": 0.3})
    ev = lambda z: {"auroc": float(roc_auc_score(y, z)), "auroc_ci95": [0.8, 0.95], "ap": 0.9, "acc_at_0": 0.7, "n": N_TEST}
    thr = {"threshold": -1.0, "acc": 0.8, "real_recall": 0.85, "fake_recall": 0.75, "balanced_acc": 0.8, "val": {}}
    res = {"run_id": name, "git_commit": "abc1234", "config": {"seed": seed, "arm": "plain", "split": "v2"},
           "epochs_done": epochs, "skipped_steps": 4, "nonfinite_steps": 0, "history": hist,
           "final_epoch": {"epoch": epochs, **ev(final), "at_val_threshold": thr},
           "best_val_epoch": {"epoch": sel_epoch, "val_auroc": hist[sel_epoch - 1]["val_auroc"], **ev(sel),
                              "at_val_threshold": thr},
           "selection": {"epoch": sel_epoch, "tol": 0.005}, "meta": {"split_version": "v2", "val_generator": "VQDM"}}
    with open(os.path.join(d, "results.json"), "w") as f:
        json.dump(res, f)
    return name


@pytest.fixture
def runs(tmp_path):
    names = [make_run(str(tmp_path), s, sel_epoch=e) for s, e in ((0, 3), (1, 4), (2, 2))]
    return str(tmp_path), names


def test_summarize_shapes_and_aggregates(runs):
    root, names = runs
    s = B.summarize(root, names, n_boot=100)
    assert s["seeds"] == [0, 1, 2] and s["n_test"] == N_TEST and len(s["rows"]) == 3
    fin = [r["final"]["auroc"] for r in s["rows"]]
    assert s["aggregate"]["final"]["auroc_mean"] == pytest.approx(np.mean(fin))
    assert s["aggregate"]["final"]["auroc_sd"] == pytest.approx(np.std(fin, ddof=1))
    assert s["aggregate"]["selected_epochs"] == [3, 4, 2]
    assert len(s["aggregate"]["val_auroc_by_epoch"]) == 5 and len(s["rows"][0]["curve"]) == 5
    d = s["aggregate"]["selected_minus_final"]
    assert d["mean_delta"] == pytest.approx(np.mean(d["per_seed"])) and d["ci95"][0] < d["mean_delta"] < d["ci95"][1]
    assert d["mean_delta"] > 0                                    # the synthetic selected logits are better by construction


def test_final_is_primary_and_selected_secondary_in_the_report(runs):
    root, names = runs
    text = B.format_summary(B.summarize(root, names, n_boot=50))
    assert "(primary)" in text and "(secondary)" in text and text.index("final    mean") < text.index("selected mean")
    assert "val AUROC by epoch" in text and "selected epochs: [3, 4, 2]" in text


def test_unpaired_test_sets_are_refused(runs):
    root, names = runs
    z = dict(np.load(os.path.join(root, names[0], "predictions.npz")))
    z["indices"] = z["indices"] + 1                                # a different set of test images
    np.savez(os.path.join(root, names[1], "predictions.npz"), **z)
    with pytest.raises(AssertionError, match="not be paired"):
        B.summarize(root, names, n_boot=20)


def test_log_rows_format(runs):
    root, names = runs
    rows = B.log_rows(root, names, "Midjourney", "controlled", 13, "v2: splits_v2, VQDM val, 5-gen train").split("\n")
    assert len(rows) == 3 and rows[0].startswith("| R013 |") and rows[2].startswith("| R015 |")
    assert all(r.count("|") == 13 for r in rows)                  # same 12 columns as docs/experiment_log.md
    assert "val-selected epoch 3" in rows[0] and "| plain | 0 |" in rows[0]


def test_export_copies_small_files_and_val_logits_not_checkpoints(runs, tmp_path):
    root, names = runs
    open(os.path.join(root, names[0], "ep3.pt"), "wb").write(b"x")       # a checkpoint must never be exported
    out = B.export_runs(root, str(tmp_path / "dest"), names)
    assert f"{names[0]}/results.json" in out and f"{names[0]}/val_ep5.npz" in out
    assert not any(o.endswith(".pt") for o in out)
    assert os.path.exists(tmp_path / "dest" / names[1] / "predictions.npz")


def test_selection_verdict_rule():
    assert B.selection_verdict([0.01, 0.02, 0.005], [0.002, 0.02]) == "val-selected epoch helps"
    assert B.selection_verdict([0.01, -0.001, 0.02], [0.002, 0.02]) == "no demonstrated difference"   # a seed disagrees
    assert B.selection_verdict([0.01, 0.0, 0.02], [0.002, 0.02]) == "no demonstrated difference"      # same checkpoint in one seed
    assert B.selection_verdict([0.01, 0.02, 0.005], [-0.001, 0.02]) == "no demonstrated difference"   # CI includes 0
    assert B.selection_verdict([-0.01, -0.02, -0.005], [-0.02, -0.002]) == "val-selected epoch hurts"
    assert B.selection_verdict([0.01, 0.02], [0.002, 0.02]).startswith("preliminary (2 seeds)")


def test_summary_carries_the_verdict(runs):
    root, names = runs
    d = B.summarize(root, names, n_boot=100)["aggregate"]["selected_minus_final"]
    assert d["verdict"] == "val-selected epoch helps"                     # synthetic selected logits are better in every seed
    assert d["verdict"] in B.format_summary(B.summarize(root, names, n_boot=50))

def _as_arm(root, name, arm, commit="abc1234"):
    p = os.path.join(root, name, "results.json")
    r = json.load(open(p))
    r["config"]["arm"], r["git_commit"] = arm, commit
    r["config"]["epochs"] = r["epochs_done"]
    r["meta"].update(manifest_sha256="m", test_sha256="t")
    json.dump(r, open(p, "w"))


def _pair(tmp_path, commit="abc1234"):
    base, new = str(tmp_path / "base"), str(tmp_path / "new")
    os.makedirs(base), os.makedirs(new)
    bn = [make_run(base, s) for s in range(2)]
    nn_ = [make_run(new, s) for s in range(2)]
    for n in bn:
        _as_arm(base, n, "plain")
    for n in nn_:
        _as_arm(new, n, "no_mamba", commit)
    return base, bn, new, nn_


def test_gate_passes_and_catches_problems(tmp_path):
    base, bn, new, nn_ = _pair(tmp_path)
    assert B.check_runs_against_baseline(new, nn_, base, bn)["gate"] == "PASS"
    with pytest.raises(AssertionError, match="arm"):
        B.check_runs_against_baseline(base, bn, base, bn)               # a plain run is not a no_mamba run
    p = os.path.join(new, nn_[1], "results.json")
    r = json.load(open(p))
    r["git_commit"] = "other99"
    json.dump(r, open(p, "w"))
    with pytest.raises(AssertionError, match="several commits"):
        B.check_runs_against_baseline(new, nn_, base, bn)
    r["git_commit"] = "abc1234"
    r["meta"]["manifest_sha256"] = "different"
    json.dump(r, open(p, "w"))
    with pytest.raises(AssertionError, match="manifest_sha256"):
        B.check_runs_against_baseline(new, nn_, base, bn)