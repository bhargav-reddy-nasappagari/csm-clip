"""Training augmentation (D029): training only, deterministic, off by default, and it cannot silently go missing."""
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from src import experiment as E
from src import v2_baseline as B
from src.augment import augment
from src.data import ManifestDataset, preprocess
from src.train import TrainConfig, Trainer, with_defaults
from tests.test_train import Fake, cfg, model_for
from tests.test_v2_baseline import make_run


def image(seed=0, size=400):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size, size + 40, 3), dtype=np.uint8))


def rng(s):
    return np.random.default_rng(s)


def test_off_by_default_and_old_configs_read_as_none():
    assert TrainConfig().augment == "none"
    assert with_defaults({"arm": "plain"})["augment"] == "none"
    img = image()
    assert torch.equal(preprocess(img, "controlled", True, rng(1)), preprocess(img, "controlled", True, rng(1), "none"))


def test_never_applied_outside_training():
    img = image()
    assert torch.equal(preprocess(img, "controlled", False, rng(1), "aug1"), preprocess(img, "controlled", False))
    hf = [{"image": img, "label": 1, "generator": 1}]
    with pytest.raises(AssertionError):
        ManifestDataset({"val": [0]}, "val", hf, hf, augment="aug1")


def test_deterministic_keeps_size_and_changes_most_images():
    img = image()
    for s in range(10):
        a, b = augment(img, "aug1", rng(s)), augment(img, "aug1", rng(s))
        assert a.size == img.size and a.mode == "RGB" and np.array_equal(np.asarray(a), np.asarray(b))
    changed = sum(not np.array_equal(np.asarray(augment(img, "aug1", rng(s))), np.asarray(img)) for s in range(80))
    assert 0.75 < changed / 80 < 0.98          # expected 1 - 0.5**3 = 0.875


def test_flip_choice_is_the_same_with_and_without_augmentation():
    """Left half black, right half white: the brighter side shows whether an image was flipped."""
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[:, 128:] = 255
    img = Image.fromarray(arr)
    side = lambda t: bool(t[:, :, :100].mean() > t[:, :, -100:].mean())
    seen = set()
    for s in range(30):
        u, v = side(preprocess(img, "controlled", True, rng(s))), side(preprocess(img, "controlled", True, rng(s), "aug1"))
        assert u == v
        seen.add(u)
    assert seen == {True, False}


def test_trainer_refuses_a_dataset_that_does_not_match_the_config(tmp_path):
    c = cfg(augment="aug1")
    with pytest.raises(AssertionError, match="augment"):
        Trainer(model_for(c), Fake(), Fake(), c, tmp_path, device="cpu", log=lambda *_: None)


def test_run_names_do_not_collide_and_old_names_are_unchanged():
    assert E.run_name(E.m9_config("plain", 0)) == "midjourney_controlled_plain_seed0"
    assert E.run_name(E.v2_config("plain", 1)) == "midjourney_controlled_v2_plain_seed1"
    assert E.run_name(E.v2_config("plain", 1, augment="aug1")) == "midjourney_controlled_v2_aug1_plain_seed1"


def test_recipe_verdict_rule():
    assert B.recipe_verdict([0.01, 0.02, 0.01], [0.002, 0.02]) == "change helps"
    assert B.recipe_verdict([-0.01, -0.02, -0.01], [-0.02, -0.002]) == "change hurts"
    assert B.recipe_verdict([0.03, -0.001, 0.02], [0.002, 0.02]) == "no demonstrated difference"
    assert B.recipe_verdict([0.01, 0.02, 0.01], [-0.001, 0.02]) == "no demonstrated difference"
    assert B.recipe_verdict([0.05], [0.04, 0.06]).startswith("preliminary")


def test_compare_recipe_pairs_the_same_test_images(tmp_path):
    a, b = str(tmp_path / "base"), str(tmp_path / "new")
    base = [make_run(a, s) for s in range(3)]
    new = [make_run(b, s, final_shift=1.5) for s in range(3)]
    c = B.compare_recipe(a, base, b, new, n_boot=100)
    assert c["verdict"] == "change helps" and c["mean_delta"] > 0 and all(d > 0 for d in c["per_seed_delta"])
    assert c["mean_delta"] == pytest.approx(np.mean(c["per_seed_delta"]))
    assert c["means"]["change"]["acc_at_val_threshold"] == pytest.approx(0.8)
    assert "change helps" in B.format_recipe(c)
    z = dict(np.load(os.path.join(b, new[0], "predictions.npz")))
    z["indices"] = z["indices"] + 2
    np.savez(os.path.join(b, new[0], "predictions.npz"), **z)
    with pytest.raises(AssertionError, match="other test images"):
        B.compare_recipe(a, base, b, new, n_boot=10)