"""CPU tests for the validation-generator probe check (v2 step 1). Synthetic features, no torch, no CLIP."""
import numpy as np
import pytest

from src import val_generator_check as V

PER_GEN = 60
DIM = 12
# separability per generator: larger = easier for a probe
SEP = {"ADM": 3.0, "BigGAN": 3.0, "GLIDE": 1.0, "Midjourney": 2.0, "SD15": 2.5, "VQDM": 0.3, "Wukong": 2.0}
FOLDS = ("Midjourney", "BigGAN", "ADM")


class StubStore:
    """Same take(key, rows) contract as src.features.FeatureStore, without torch."""

    def __init__(self, idx, arrays):
        order = np.argsort(idx)
        self.idx, self.arrays = np.asarray(idx)[order], {k: np.asarray(v)[order] for k, v in arrays.items()}

    def take(self, key, rows):
        pos = np.searchsorted(self.idx, np.asarray(rows))
        assert (self.idx[pos] == np.asarray(rows)).all(), "rows missing"
        return self.arrays[key][pos]


def build(seed=0):
    """A fake HF train split: 8 generators x 3*PER_GEN rows, plus a big real pool; three fold manifests drawing
    PER_GEN fakes per seen generator and an equal number of reals (like build_logo_split)."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=DIM)
    direction /= np.linalg.norm(direction)
    idx, gen, lab, feat = [], [], [], []
    n = 0
    for g, name in enumerate(V.NAMES):
        if name == "SD14":
            continue
        count = 20 * PER_GEN if g == 0 else 3 * PER_GEN
        for _ in range(count):
            x = rng.normal(size=DIM)
            if g != 0:
                x = x + SEP[name] * direction
            idx.append(n); gen.append(g); lab.append(int(g != 0)); feat.append(x)
            n += 1
    idx, gen, lab, feat = map(np.asarray, (idx, gen, lab, feat))
    arrays = {"gen": gen, "label": lab, "pooled": feat, "cls_mid": feat[:, :DIM // 2], "cls_last": feat[:, DIM // 2:]}
    store = StubStore(idx, arrays)
    manifests = []
    for fold in FOLDS:
        seen = [nm for nm in V.NAMES[1:] if nm not in (fold, "SD14")]
        fakes = np.concatenate([rng.choice(idx[gen == V.NAMES.index(nm)], PER_GEN, replace=False) for nm in seen])
        reals = rng.choice(idx[gen == 0], len(fakes), replace=False)
        allr = rng.permutation(np.concatenate([fakes, reals]))
        manifests.append({"held_out": fold, "seen": seen, "per_gen": PER_GEN,
                          "train": allr[: -len(allr) // 10].tolist(), "val": allr[-len(allr) // 10:].tolist()})
    return store, manifests


@pytest.fixture(scope="module")
def world():
    return build()


def test_pool_info_checks_the_manifest(world):
    store, manifests = world
    rows, gen, lab = V.pool_info(manifests[0], store)
    assert len(rows) == 6 * PER_GEN * 2 and int(lab.sum()) == 6 * PER_GEN
    bad = dict(manifests[0], seen=["ADM", "BigGAN", "GLIDE", "SD15", "VQDM", "Midjourney"])   # wrong generator set
    with pytest.raises(AssertionError):
        V.pool_info(bad, store)
    bad2 = dict(manifests[0], per_gen=PER_GEN + 1)
    with pytest.raises(AssertionError):
        V.pool_info(bad2, store)


def test_candidate_split_is_a_clean_generator_holdout(world):
    store, manifests = world
    m = manifests[0]
    tf, tr, vf, vr = V.candidate_split(m, store, "GLIDE")
    gen = lambda rows: store.take("gen", rows)
    assert len(tf) == 5 * PER_GEN and len(tr) == 5 * PER_GEN          # train: 5 generators, balanced
    assert len(vf) == PER_GEN and len(vr) == PER_GEN                  # val: the whole candidate + equal reals
    assert (gen(vf) == V.NAMES.index("GLIDE")).all() and (gen(vr) == 0).all()
    assert V.NAMES.index("GLIDE") not in set(gen(tf).tolist())        # candidate absent from train
    assert V.NAMES.index("Midjourney") not in set(gen(np.concatenate([tf, tr, vf, vr])).tolist())  # held-out absent
    assert not (set(tf) | set(tr)) & (set(vf) | set(vr))
    with pytest.raises(AssertionError):
        V.candidate_split(m, store, "Midjourney")                     # the fold's own held-out is not seen


def test_split_reals_deterministic_and_disjoint():
    r = np.arange(100, 400)
    a, b = V.split_reals(r, 60, seed=3), V.split_reals(r[::-1], 60, seed=3)
    assert all((x == y).all() for x, y in zip(a, b))                  # input order does not matter
    assert len(a[0]) == 240 and len(a[1]) == 60 and not set(a[0]) & set(a[1])


def test_probe_ranks_generators_by_difficulty(world):
    store, manifests = world
    easy = V.probe_candidate(manifests[0], store, "ADM", "multilayer", n_boot=50)
    hard = V.probe_candidate(manifests[0], store, "VQDM", "multilayer", n_boot=50)
    assert easy["auroc"] > hard["auroc"] + 0.1
    assert easy["n_train"] > 0 and easy["n_val"] == 2 * PER_GEN


def test_probe_is_deterministic(world):
    store, manifests = world
    a = V.probe_candidate(manifests[1], store, "SD15", "univfd", n_boot=50)
    b = V.probe_candidate(manifests[1], store, "SD15", "univfd", n_boot=50)
    assert a == b


def test_run_check_covers_every_seen_generator_and_both_kinds(world):
    store, manifests = world
    res = V.run_check(manifests, store, n_boot=20, log=lambda *_: None)
    assert len(res) == 3 * 6 * 2
    s = V.summarize(res, n_folds=3)
    assert {c for c, v in s.items() if v["in_all_folds"]} == {"GLIDE", "SD15", "VQDM", "Wukong"}
    assert set(s["ADM"]["folds"]) == {"Midjourney", "BigGAN"}         # ADM is a test fold itself, so not in all folds


def _summary(**kw):
    return {c: {"folds": {}, "mean": m, "min": m - s / 2, "max": m + s / 2, "spread": s, "in_all_folds": ok}
            for c, (m, s, ok) in kw.items()}


def test_selection_rule():
    s = _summary(GLIDE=(0.99, 0.01, True), SD15=(0.90, 0.05, True), VQDM=(0.84, 0.04, True), Wukong=(0.70, 0.02, True))
    sel = V.select_generator(s)       # eligible: SD15 (distance 0.025) and VQDM (0.035, outside the 0.005 tie band)
    assert sel["eligible"] == ["SD15", "VQDM"] and sel["choice"] == "SD15"
    # a generator that is not in every fold is never chosen, however close
    s2 = _summary(ADM=(0.875, 0.0, False), GLIDE=(0.93, 0.02, True))
    assert V.select_generator(s2)["choice"] == "GLIDE"
    # tie within 0.005: smaller spread wins, then name
    s3 = _summary(GLIDE=(0.88, 0.06, True), SD15=(0.871, 0.02, True), Wukong=(0.871, 0.02, True))
    assert V.select_generator(s3)["choice"] == "SD15"
    # nothing eligible -> no automatic choice
    s4 = _summary(GLIDE=(0.99, 0.01, True), VQDM=(0.60, 0.1, True))
    sel4 = V.select_generator(s4)
    assert sel4["choice"] is None and "discuss" in sel4["reason"]