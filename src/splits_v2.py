"""v2 step 2: splits_v2/<fold>.json, the generator-level validation split (decisions D024, D025).

The v1 manifests (splits/*.json) pool the six seen generators and carve a random 10% validation set, so validation
contains the same generators as training. v2 keeps the SAME images and regroups them: one whole seen generator
(the validation generator, VQDM per D025) plus an equal number of reals becomes validation; everything else is train.

    train = the other seen generators' 300 fakes each + an equal number of reals   (5 x 300 + 1500 = 3000)
    val   = all 300 fakes of the validation generator + 300 reals                   (600)
    test  = copied unchanged from v1 (same list, same order; its hash is recorded and checked)

Nothing is re-sampled: the split comes from src.val_generator_check.candidate_split, the same function the probe check
used, and train+val of v2 must equal train+val of v1 as sets. Torch-free: only a feature store with
take('gen'|'label', rows) is needed (the M2 train cache on Colab), so the HF dataset is not re-downloaded.
"""
import hashlib
import json
import os

import numpy as np

from src.val_generator_check import NAMES, candidate_split, pool_info

VERSION = "v2"
COPIED_KEYS = ("dataset", "revision", "index_space", "seed", "per_gen", "held_out")


def rows_sha256(rows):
    """Hash of an index list (order matters), for the test-set identity check."""
    return hashlib.sha256(json.dumps([int(i) for i in rows]).encode()).hexdigest()


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def derive_manifest(m1, store, val_generator, seed=0, names=NAMES, source=None):
    """v1 manifest -> v2 manifest. `source` = path of the v1 file (its sha256 is recorded)."""
    tr_fake, tr_real, va_fake, va_real = candidate_split(m1, store, val_generator, names, seed)
    train = sorted(int(i) for i in np.concatenate([tr_fake, tr_real]))
    val = sorted(int(i) for i in np.concatenate([va_fake, va_real]))
    m2 = {k: m1[k] for k in COPIED_KEYS if k in m1}
    m2["test"] = [int(i) for i in m1["test"]]
    m2.update({
        "split_version": VERSION,
        "val_generator": val_generator,
        "seen": [n for n in m1["seen"] if n != val_generator],        # generators the model trains on
        "seen_v1": list(m1["seen"]),
        "real_split_seed": int(seed),
        "train": train,
        "val": val,
        "test_sha256": rows_sha256(m1["test"]),
        "derived_from": {"file": source, "sha256": file_sha256(source) if source else None,
                         "train_val_sha256": rows_sha256(sorted(set(m1["train"]) | set(m1["val"])))},
        "counts": {"train": len(train), "val": len(val), "test": len(m2["test"]),
                   "train_fake": int(len(tr_fake)), "train_real": int(len(tr_real)),
                   "val_fake": int(len(va_fake)), "val_real": int(len(va_real)),
                   "test_fake": m1.get("counts", {}).get("test_fake"),
                   "test_real": m1.get("counts", {}).get("test_real")},
    })
    return m2


def verify_manifest(m2, m1, store, names=NAMES):
    """Every split-integrity check from the v2 plan. Raises AssertionError on the first failure; returns a summary.
    Test rows live in the HF 'validation' index space, train/val rows in the HF 'train' space, so test indices are
    never compared with train/val indices (that comparison would be meaningless)."""
    tr, va = [int(i) for i in m2["train"]], [int(i) for i in m2["val"]]
    assert len(set(tr)) == len(tr) and len(set(va)) == len(va), "duplicate rows inside a split"
    assert not set(tr) & set(va), "train/val overlap"
    # same images as v1: nothing re-sampled, nothing dropped, nothing added
    assert set(tr) | set(va) == set(map(int, m1["train"])) | set(map(int, m1["val"])), "image set differs from v1"
    # the final test set is untouched
    assert m2["test"] == [int(i) for i in m1["test"]], "test list differs from v1"
    assert m2["test_sha256"] == rows_sha256(m1["test"]) == rows_sha256(m2["test"]), "test hash mismatch"
    for k in ("held_out", "dataset", "revision", "index_space"):
        assert m2.get(k) == m1.get(k), f"{k} differs from v1"
    # generators
    vg = names.index(m2["val_generator"])
    held = names.index(m2["held_out"])
    gt, gv = (np.asarray(store.take("gen", r)).astype(int) for r in (tr, va))
    lt, lv = (np.asarray(store.take("label", r)).astype(int) for r in (tr, va))
    assert vg in set(gv.tolist()) and vg != 0, "validation generator missing from validation"
    assert vg not in set(gt.tolist()), "validation generator leaked into train"
    assert held not in set(gt.tolist()) | set(gv.tolist()), "held-out generator leaked into train/val"
    assert set(gv.tolist()) == {0, vg}, "validation holds anything other than reals and the validation generator"
    train_ids = sorted(names.index(n) for n in m2["seen"])
    assert sorted(set(gt[gt != 0].tolist())) == train_ids, "train generators differ from manifest 'seen'"
    assert (lt[gt == 0] == 0).all() and (lt[gt != 0] == 1).all() and (lv[gv == 0] == 0).all() and (lv[gv != 0] == 1).all()
    # balance and sizes
    n = m2["per_gen"]
    assert int(lt.sum()) == len(train_ids) * n and int((1 - lt).sum()) == len(train_ids) * n, "train not balanced"
    assert int(lv.sum()) == n and int((1 - lv).sum()) == n, "val not 300/300"
    assert int((gv == vg).sum()) == n, "not all of the validation generator's fakes are in validation"
    for g in train_ids:
        assert int((gt == g).sum()) == n, f"{names[g]}: not {n} fakes in train"
    c = m2["counts"]
    assert c["train"] == len(tr) and c["val"] == len(va) and c["test"] == len(m2["test"]), "counts disagree"
    assert (c["train_fake"], c["train_real"], c["val_fake"], c["val_real"]) == (int(lt.sum()), int((1 - lt).sum()),
                                                                                int(lv.sum()), int((1 - lv).sum()))
    return {"fold": m2["held_out"], "val_generator": m2["val_generator"], "train": len(tr), "val": len(va),
            "test": len(m2["test"]), "test_sha256": m2["test_sha256"],
            "train_by_generator": {names[g]: int((gt == g).sum()) for g in sorted(set(gt.tolist()))},
            "val_by_generator": {names[g]: int((gv == g).sum()) for g in sorted(set(gv.tolist()))}}


def write_manifest(manifest, out_dir):
    """Byte-stable like splits/*.json: sorted keys, indent 1, trailing newline. Returns (path, sha256)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{manifest['held_out'].lower()}.json")
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    with open(path, "w") as f:
        f.write(text)
    return path, hashlib.sha256(text.encode()).hexdigest()