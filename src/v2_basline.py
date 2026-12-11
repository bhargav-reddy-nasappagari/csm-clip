"""v2 phase 3-5 summaries: read finished run folders (results.json, predictions.npz, val_ep*.npz) and report the
validation curves, the final-epoch vs val-selected-epoch comparison, and the secondary threshold diagnostic.
Torch-free: it only reads files, so it also runs on a laptop. Run folders are named by the caller
(src.experiment.run_name(src.experiment.v2_config(...))).

Reporting rules kept (plan, 4 Dec 2026): the FINAL epoch is the primary result; the val-selected epoch is secondary;
threshold-based test metrics are secondary and the threshold comes from validation only.
"""
import datetime
import glob
import json
import os
import shutil

import numpy as np

from src.metrics import paired_auroc_delta

RUN_FILES = ("results.json", "predictions.npz", "val_diagnostics.json", "sessions.jsonl", "log.jsonl")


def _res(root, name):
    with open(os.path.join(str(root), name, "results.json")) as f:
        return json.load(f)


def curve_rows(res):
    """Per-epoch validation record of one run."""
    return [{"epoch": h["epoch"], "train_loss": h["train_loss"], "val_auroc": h["val_auroc"],
             "val_auroc_ci95": h["val_auroc_ci95"], "val_loss": h["val_loss"], "val_acc_at_0": h["val_acc_at_0"],
             "val_real_recall": h["val_real_recall"], "val_fake_recall": h["val_fake_recall"]}
            for h in res["history"] if "val_auroc" in h]


SEEDS_FOR_CLAIM = 3


def selection_verdict(per_seed, ci, n_required=SEEDS_FOR_CLAIM):
    """The D026 rule for "is the val-selected epoch better than the final epoch?", fixed before any v2 run (same
    shape as D022): helps only if the CI of the mean paired delta is above 0 AND every seed's delta is positive;
    hurts is the mirror; otherwise no demonstrated difference. A seed whose selected epoch IS the final epoch has
    delta exactly 0, so it can never count as an improvement."""
    n = len(per_seed)
    if n < n_required:
        return f"preliminary ({n} seed{'s' if n != 1 else ''}): no claim until {n_required} seeds"
    if ci[0] > 0 and all(d > 0 for d in per_seed):
        return "val-selected epoch helps"
    if ci[1] < 0 and all(d < 0 for d in per_seed):
        return "val-selected epoch hurts"
    return "no demonstrated difference"


def summarize(root, names, n_boot=1000):
    """Per-seed rows plus across-seed mean / SD (ddof=1). Final vs selected: point delta per seed and, over seeds,
    the mean paired delta with a stratified paired bootstrap on the shared test images."""
    rows, final_lg, sel_lg, y0, idx0 = [], [], [], None, None
    for name in names:
        res = _res(root, name)
        z = np.load(os.path.join(str(root), name, "predictions.npz"))
        if y0 is None:
            y0, idx0 = z["labels"], z["indices"] if "indices" in z.files else None
        assert np.array_equal(z["labels"], y0) and (idx0 is None or np.array_equal(z["indices"], idx0)), \
            f"{name}: different test images, the comparison would not be paired"
        final, sel = res["final_epoch"], res["best_val_epoch"]
        final_lg.append(z["final_logits"])
        sel_lg.append(z["best_val_logits"])
        rows.append({
            "run": name, "seed": res["config"]["seed"], "epochs": res["epochs_done"],
            "final": {k: final[k] for k in ("auroc", "auroc_ci95", "ap", "acc_at_0")},
            "selected_epoch": sel["epoch"], "selected_val_auroc": sel["val_auroc"],
            "selected": {k: sel[k] for k in ("auroc", "auroc_ci95", "ap", "acc_at_0")},
            "delta_selected_minus_final": sel["auroc"] - final["auroc"],
            "selection": res.get("selection"),
            "curve": curve_rows(res),
            "final_at_val_threshold": final.get("at_val_threshold"),
            "selected_at_val_threshold": sel.get("at_val_threshold"),
            "meta": res.get("meta")})
    agg = {}
    for key in ("final", "selected"):
        a = [r[key]["auroc"] for r in rows]
        agg[key] = {"auroc_mean": float(np.mean(a)), "auroc_sd": float(np.std(a, ddof=1)) if len(a) > 1 else None,
                    "auroc_min": float(min(a)), "auroc_max": float(max(a))}
    pooled = paired_auroc_delta(y0, np.stack(sel_lg), np.stack(final_lg), n_boot=n_boot)
    n_ep = min(len(r["curve"]) for r in rows)
    agg["val_auroc_by_epoch"] = [float(np.mean([r["curve"][e]["val_auroc"] for r in rows])) for e in range(n_ep)]
    agg["val_loss_by_epoch"] = [float(np.mean([r["curve"][e]["val_loss"] for r in rows])) for e in range(n_ep)]
    agg["selected_epochs"] = [r["selected_epoch"] for r in rows]
    agg["selected_minus_final"] = {"mean_delta": pooled["delta_auroc"], "ci95": pooled["ci95"],
                                   "per_seed": [r["delta_selected_minus_final"] for r in rows],
                                   "verdict": selection_verdict([r["delta_selected_minus_final"] for r in rows],
                                                                pooled["ci95"])}
    return {"seeds": [r["seed"] for r in rows], "n_test": int(len(y0)), "rows": rows, "aggregate": agg}


def format_summary(s):
    L = [f"n_test={s['n_test']}, seeds {s['seeds']}",
         f"{'seed':>4} {'final AUROC [95% CI]':<27}{'sel ep':>6} {'selected AUROC [95% CI]':<27}{'sel-final':>9}"]
    for r in s["rows"]:
        f, c = r["final"], r["selected"]
        L.append(f"{r['seed']:>4} {f['auroc']:.4f} [{f['auroc_ci95'][0]:.4f}, {f['auroc_ci95'][1]:.4f}]  "
                 f"{r['selected_epoch']:>6} {c['auroc']:.4f} [{c['auroc_ci95'][0]:.4f}, {c['auroc_ci95'][1]:.4f}]  "
                 f"{r['delta_selected_minus_final']:+.4f}")
    a = s["aggregate"]
    sd = lambda d: "n/a" if d["auroc_sd"] is None else f"{d['auroc_sd']:.4f}"
    L.append(f"final    mean {a['final']['auroc_mean']:.4f} sd {sd(a['final'])}  (primary)")
    L.append(f"selected mean {a['selected']['auroc_mean']:.4f} sd {sd(a['selected'])}  (secondary)")
    d = a["selected_minus_final"]
    L.append("selected minus final: mean {:+.4f} [{:+.4f}, {:+.4f}], per seed {} -> {}".format(
        d["mean_delta"], *d["ci95"], ["{:+.4f}".format(x) for x in d["per_seed"]], d["verdict"]))
    L.append("val AUROC by epoch (mean over seeds): " + ", ".join(f"{x:.4f}" for x in a["val_auroc_by_epoch"]))
    L.append("val loss  by epoch (mean over seeds): " + ", ".join(f"{x:.4f}" for x in a["val_loss_by_epoch"]))
    L.append("selected epochs: " + str(a["selected_epochs"]))
    return "\n".join(L)


def log_rows(root, names, fold, protocol, first_id, change):
    """Markdown rows for docs/experiment_log.md: final epoch is the headline; the selected epoch goes in the notes."""
    out = []
    for i, name in enumerate(names):
        r = _res(root, name)
        f, b, c = r["final_epoch"], r["best_val_epoch"], r["config"]
        date = datetime.date.fromtimestamp(os.path.getmtime(os.path.join(str(root), name, "results.json"))).isoformat()
        notes = (f"skipped {r['skipped_steps']}, nonfinite {r['nonfinite_steps']}; val-selected epoch {b['epoch']} "
                 f"(val {b['val_auroc']:.4f}): test {b['auroc']:.4f}")
        out.append(f"| R{first_id + i:03d} | {date} | {r['git_commit']} | {fold} | {protocol} | {c['arm']} | {c['seed']} "
                   f"| {r['epochs_done']} | {change} | {f['auroc']:.4f} [{f['auroc_ci95'][0]:.4f}, {f['auroc_ci95'][1]:.4f}] "
                   f"| {f['ap']:.4f} | {notes} |")
    return "\n".join(out)


def export_runs(root, dest, names):
    """Copy the small run artefacts (never checkpoints) into the repo for committing."""
    out = []
    for name in names:
        os.makedirs(os.path.join(str(dest), name), exist_ok=True)
        files = list(RUN_FILES) + [os.path.basename(p) for p in sorted(glob.glob(os.path.join(str(root), name, "val_ep*.npz")))]
        for fn in files:
            src = os.path.join(str(root), name, fn)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(str(dest), name, fn))
                out.append(f"{name}/{fn}")
    return out