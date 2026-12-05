"""v2 step 1: which seen generator should be the validation generator? (decision D024, written before any result)

Frozen-feature leave-one-generator-out (LOGO) probes, on TRAIN-SPLIT DATA ONLY. For each fold (Midjourney, BigGAN, ADM)
and each seen generator c of that fold:
    train probe on the other seen generators' fakes + an equal number of reals,
    score c's fakes + an equal number of other (unused) reals.
This is exactly the split v2 will use (src/val_generator_check.candidate_split is the one place that decides it), so
the probe AUROC measures how hard c is as an unseen-generator validation set. No test row is read: the only store
opened is the M2 train cache; the held-out test cache is never touched.

Selection rule (predeclared in D024): candidates = generators seen in ALL folds. Score = mean multilayer-probe AUROC
over the folds. Eligible if score is inside [lo, hi] (a screening heuristic, not a scientific threshold). Choose the
eligible candidate closest to `target`; candidates within `tie` of the best distance are ordered by smaller
fold-to-fold spread, then by name. No eligible candidate -> no automatic choice (stop and discuss).

Torch-free on purpose (only numpy / sklearn through src.probes), so the tests run anywhere.
"""
import numpy as np

from src.metrics import evaluate
from src.probes import design, fit_probe

# HF 'generator' column of Tiny-GenImage (src/vendor/chethan_data.py docstring): 0 = Real, then these eight.
NAMES = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
LO, HI, TARGET, TIE = 0.80, 0.95, 0.875, 0.005   # D024: screen range, its midpoint, tie tolerance
KINDS = ("univfd", "multilayer")
RULE_KIND = "multilayer"


def pool_info(manifest, store, names=NAMES):
    """All rows of the fold's train+val pool with generator id and label, after checking the pool is what the
    manifest claims: exactly the seen generators, per_gen fakes each, equal reals, labels consistent."""
    rows = np.asarray(sorted(set(map(int, manifest["train"])) | set(map(int, manifest["val"]))), dtype=np.int64)
    gen = np.asarray(store.take("gen", rows)).astype(int)
    lab = np.asarray(store.take("label", rows)).astype(int)
    seen_ids = sorted(names.index(n) for n in manifest["seen"])
    got = sorted(set(gen[gen != 0].tolist()))
    assert got == seen_ids, f"{manifest['held_out']}: pool generators {got} != manifest seen {seen_ids}"
    assert (lab[gen == 0] == 0).all() and (lab[gen != 0] == 1).all(), "labels disagree with generator ids"
    for g in seen_ids:
        assert int((gen == g).sum()) == manifest["per_gen"], f"{names[g]}: not {manifest['per_gen']} fakes in pool"
    assert int((gen == 0).sum()) == len(seen_ids) * manifest["per_gen"], "reals not balanced against fakes"
    return rows, gen, lab


def split_reals(real_rows, n_val, seed=0):
    """Deterministic real split shared with the v2 manifest derivation: (train reals, validation reals)."""
    p = np.random.default_rng(seed).permutation(np.sort(np.asarray(real_rows, dtype=np.int64)))
    return p[n_val:], p[:n_val]


def candidate_split(manifest, store, cand, names=NAMES, seed=0):
    """Candidate generator `cand` -> (train_fake, train_real, val_fake, val_real) row arrays.
    val = all of cand's fakes + as many reals; train = every other seen generator's fakes + the remaining reals."""
    rows, gen, _ = pool_info(manifest, store, names)
    cid = names.index(cand)
    assert cid in set(gen[gen != 0].tolist()), f"{cand} is not a seen generator of fold {manifest['held_out']}"
    val_fake = rows[gen == cid]
    tr_fake = rows[(gen != 0) & (gen != cid)]
    tr_real, va_real = split_reals(rows[gen == 0], len(val_fake), seed)
    assert len(tr_real) == len(tr_fake), "train classes not balanced"
    parts = (tr_fake, tr_real, val_fake, va_real)
    assert not (set(tr_fake) | set(tr_real)) & (set(val_fake) | set(va_real)), "train/val overlap"
    return parts


def _holdout(rows, frac, rng):
    rows = rng.permutation(rows)
    k = max(1, int(round(len(rows) * frac)))
    return rows[k:], rows[:k]


def probe_candidate(manifest, store, cand, kind, names=NAMES, seed=0, inner_frac=0.1, n_boot=1000):
    """One cell: train on the other generators, score `cand`. C is chosen on an in-distribution inner split of the
    training rows (same spirit as M2 / D014), never on the candidate itself."""
    tr_fake, tr_real, va_fake, va_real = candidate_split(manifest, store, cand, names, seed)
    rng = np.random.default_rng((seed, 1))
    f_tr, f_in = _holdout(tr_fake, inner_frac, rng)
    r_tr, r_in = _holdout(tr_real, inner_frac, rng)
    fit_rows, in_rows = np.concatenate([f_tr, r_tr]), np.concatenate([f_in, r_in])
    val_rows = np.concatenate([va_fake, va_real])
    lab = lambda rows: np.asarray(store.take("label", rows)).astype(int)
    pipe, C, inner_auc = fit_probe(design(store, fit_rows, kind), lab(fit_rows),
                                   design(store, in_rows, kind), lab(in_rows))
    yv = lab(val_rows)
    assert yv.sum() == len(va_fake) and (1 - yv).sum() == len(va_real)
    res = evaluate(yv, pipe.decision_function(design(store, val_rows, kind)), n_boot=n_boot)
    res.update(fold=manifest["held_out"], candidate=cand, kind=kind, C=C, inner_val_auroc=float(inner_auc),
               n_train=int(len(fit_rows)), n_val=int(len(val_rows)))
    return res


def run_check(manifests, store, kinds=KINDS, names=NAMES, seed=0, n_boot=1000, log=print):
    """Every seen generator of every fold, both probe kinds."""
    out = []
    for m in manifests:
        for cand in m["seen"]:
            for kind in kinds:
                r = probe_candidate(m, store, cand, kind, names, seed, n_boot=n_boot)
                out.append(r)
                log(f"{m['held_out']:10s} val-gen {cand:7s} {kind:10s} AUROC {r['auroc']:.4f} "
                    f"[{r['auroc_ci95'][0]:.3f}, {r['auroc_ci95'][1]:.3f}]  C={r['C']}")
    return out


def summarize(results, n_folds, kind=RULE_KIND):
    """candidate -> per-fold AUROCs, mean, min, max, spread, and whether it was seen in every fold."""
    by = {}
    for r in results:
        if r["kind"] == kind:
            by.setdefault(r["candidate"], {})[r["fold"]] = r["auroc"]
    return {c: {"folds": dict(f), "mean": float(np.mean(list(f.values()))), "min": float(min(f.values())),
                "max": float(max(f.values())), "spread": float(max(f.values()) - min(f.values())),
                "in_all_folds": len(f) == n_folds} for c, f in sorted(by.items())}


def select_generator(summary, lo=LO, hi=HI, target=TARGET, tie=TIE):
    """The D024 rule. Returns {'choice': name or None, 'eligible': [...], 'reason': str}."""
    eligible = [c for c, s in summary.items() if s["in_all_folds"] and lo <= s["mean"] <= hi]
    if not eligible:
        return {"choice": None, "eligible": [],
                "reason": f"no generator seen in all folds has a mean multilayer probe AUROC in [{lo}, {hi}]; "
                          "no automatic choice, discuss before going on"}
    dist = {c: abs(summary[c]["mean"] - target) for c in eligible}
    best = min(dist.values())
    tied = sorted((c for c in eligible if dist[c] <= best + tie), key=lambda c: (summary[c]["spread"], c))
    choice = tied[0]
    why = (f"{choice}: mean {summary[choice]['mean']:.3f} (spread {summary[choice]['spread']:.3f}) is the eligible "
           f"generator closest to {target}" + (f"; within {tie} of {tied[1:]} and has the smaller spread" if len(tied) > 1 else ""))
    return {"choice": choice, "eligible": sorted(eligible), "reason": why}