"""CPU tests for the v2 split derivation (generator-level validation). Synthetic stores, no torch."""
import copy
import json

import numpy as np
import pytest

from src import splits_v2 as S
from src import val_generator_check as V
from test_val_generator_check import PER_GEN, build

VAL_GEN = "VQDM"


@pytest.fixture(scope="module")
def world():
    store, manifests = build()
    rng = np.random.default_rng(5)
    for m in manifests:     # v1 manifests also carry a test list in the other index space, plus metadata
        m["test"] = sorted(int(i) for i in rng.choice(100000, 2 * 50, replace=False))
        m.update(dataset="x/y", revision="abc", index_space="train/val -> train; test -> validation", seed=0,
                 counts={"train": len(m["train"]), "val": len(m["val"]), "test": 100, "test_fake": 50, "test_real": 50})
    return store, manifests


def derive(world, i=0, val_gen=VAL_GEN):
    store, manifests = world
    return S.derive_manifest(manifests[i], store, val_gen), manifests[i], store


def test_derived_manifest_passes_all_checks(world):
    m2, m1, store = derive(world)
    rep = S.verify_manifest(m2, m1, store)
    assert (m2["counts"]["train"], m2["counts"]["val"]) == (5 * PER_GEN * 2, 2 * PER_GEN)
    assert (m2["counts"]["train_fake"], m2["counts"]["train_real"]) == (5 * PER_GEN, 5 * PER_GEN)
    assert (m2["counts"]["val_fake"], m2["counts"]["val_real"]) == (PER_GEN, PER_GEN)
    assert rep["val_by_generator"] == {"Real": PER_GEN, VAL_GEN: PER_GEN}
    assert VAL_GEN not in rep["train_by_generator"] and rep["train_by_generator"]["Real"] == 5 * PER_GEN
    assert m2["seen"] == [n for n in m1["seen"] if n != VAL_GEN] and m2["seen_v1"] == m1["seen"]
    assert m2["split_version"] == "v2" and m2["val_generator"] == VAL_GEN


def test_same_images_and_untouched_test_set(world):
    m2, m1, _ = derive(world)
    assert set(m2["train"]) | set(m2["val"]) == set(m1["train"]) | set(m1["val"])   # regrouped, not resampled
    assert m2["test"] == m1["test"] and m2["test_sha256"] == S.rows_sha256(m1["test"])
    assert m2["train"] == sorted(m2["train"]) and m2["val"] == sorted(m2["val"])


def test_matches_the_probe_check_split(world):
    m2, m1, store = derive(world)
    _, _, vf, vr = V.candidate_split(m1, store, VAL_GEN)
    assert set(m2["val"]) == set(map(int, vf)) | set(map(int, vr))


def test_deterministic(world):
    a, _, _ = derive(world)
    b, _, _ = derive(world)
    assert a == b


def test_works_for_every_fold_and_common_generator(world):
    store, manifests = world
    for i, m in enumerate(manifests):
        for g in ("GLIDE", "SD15", "VQDM", "Wukong"):
            m2 = S.derive_manifest(m, store, g)
            S.verify_manifest(m2, m, store)
    with pytest.raises(AssertionError):                       # a fold's own held-out generator cannot be the val generator
        S.derive_manifest(manifests[0], store, "Midjourney")


@pytest.mark.parametrize("what", ["overlap", "dropped_row", "added_row", "test_changed", "test_hash", "leak_val_gen",
                                  "unbalanced", "wrong_generator_in_val", "counts"])
def test_verification_catches_tampering(world, what):
    m2, m1, store = derive(world)
    m2 = copy.deepcopy(m2)
    gen = lambda r: int(store.take("gen", [r])[0])
    if what == "overlap":
        m2["val"].append(m2["train"][0])
    elif what == "dropped_row":
        m2["train"].pop()
    elif what == "added_row":
        extra = next(r for r in store.idx if r not in set(m1["train"]) | set(m1["val"]))
        m2["train"].append(int(extra))
    elif what == "test_changed":
        m2["test"][0] += 1
    elif what == "test_hash":
        m2["test_sha256"] = "0" * 64
    elif what == "leak_val_gen":                               # swap one val-generator fake into train, a real into val
        fake = next(r for r in m2["val"] if gen(r) == V.NAMES.index(VAL_GEN))
        real = next(r for r in m2["train"] if gen(r) == 0)
        m2["val"].remove(fake); m2["train"].remove(real)
        m2["train"].append(fake); m2["val"].append(real)
    elif what == "unbalanced":                                 # move one train real to val (images unchanged)
        real = next(r for r in m2["train"] if gen(r) == 0)
        m2["train"].remove(real); m2["val"].append(real)
    elif what == "wrong_generator_in_val":                     # swap a train fake of another generator with a val real
        fake = next(r for r in m2["train"] if gen(r) not in (0, V.NAMES.index(VAL_GEN)))
        real = next(r for r in m2["val"] if gen(r) == 0)
        m2["train"].remove(fake); m2["val"].remove(real)
        m2["val"].append(fake); m2["train"].append(real)
    elif what == "counts":
        m2["counts"]["val"] += 1
    with pytest.raises(AssertionError):
        S.verify_manifest(m2, m1, store)


def test_write_is_byte_stable_and_round_trips(world, tmp_path):
    m2, m1, store = derive(world)
    p1, h1 = S.write_manifest(m2, tmp_path / "a")
    p2, h2 = S.write_manifest(m2, tmp_path / "b")
    assert h1 == h2 and p1.endswith("midjourney.json") and S.file_sha256(p1) == h1
    back = json.load(open(p1))
    assert back == m2
    S.verify_manifest(back, m1, store)
    assert open(p1).read().endswith("\n")


def test_records_where_it_came_from(world, tmp_path):
    store, manifests = world
    src = tmp_path / "midjourney.json"
    src.write_text(json.dumps(manifests[0], sort_keys=True))
    m2 = S.derive_manifest(manifests[0], store, VAL_GEN, source=str(src))
    assert m2["derived_from"]["sha256"] == S.file_sha256(str(src))
    assert m2["derived_from"]["train_val_sha256"] == S.rows_sha256(
        sorted(set(manifests[0]["train"]) | set(manifests[0]["val"])))