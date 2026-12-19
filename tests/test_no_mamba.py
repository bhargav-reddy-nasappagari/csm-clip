"""The no_mamba arm through the shared machinery: Trainer, run_one (with stop and resume), val_diagnostics."""
import json
import os

import numpy as np
import pytest
import torch

from src import experiment as E
from src.no_mamba import NoMambaDetector
from src.train import param_groups
from test_train import D, D_IN, Fake, tiny_clip

SMALL = dict(epochs=2, batch_size=4, lr_lora=1e-3, lr_new=3e-3, num_workers=0, ckpt_every=2, log_every=1,
             diag_every=3, amp=False)


def build(cfg):
    return NoMambaDetector(tiny_clip(), taps=(2, 4), lora_r=cfg.lora_r, lora_alpha=cfg.lora_alpha, d_in=D_IN, d=D,
                           seed=cfg.seed)


def data():
    return Fake(16), Fake(8, seed=1, flip=False), Fake(12, seed=2, flip=False)


def run(cfg, root, **kw):
    return E.run_one(cfg, build, *data(), root, device="cpu", n_boot=30, log=lambda *_: None, **kw)


def small_cfg(seed=0):
    return E.no_mamba_config(seed, **SMALL)


def test_config_is_the_v2_baseline_with_one_arm_change():
    n, p = E.no_mamba_config(0), E.v2_config("plain", 0)
    assert n.arm == "no_mamba" and E.run_name(n) != E.run_name(p)
    diff = {k for k in vars(n) if getattr(n, k) != getattr(p, k)}
    assert diff == {"arm"}


def test_param_groups_cover_every_trainable_parameter_once():
    m = build(small_cfg())
    groups = param_groups(m, small_cfg())
    ids = [id(q) for g in groups for q in g["params"]]
    assert len(ids) == len(set(ids)) == sum(1 for q in m.parameters() if q.requires_grad)
    assert {g["name"] for g in groups} <= {"lora", "new_decay", "new_nodecay"}


def test_run_one_writes_results_and_diagnostics(tmp_path):
    cfg = small_cfg()
    res = run(cfg, tmp_path)
    rdir = tmp_path / E.run_name(cfg)
    for fn in E.RUN_FILES:
        assert os.path.exists(rdir / fn), fn
    assert res["config"]["arm"] == "no_mamba" and res["epochs_done"] == 2
    diag = json.load(open(rdir / "val_diagnostics.json"))
    assert diag["arm"] == "no_mamba" and len(diag["fusion_weights"]) == 2
    train_diag = [json.loads(line).get("diag") for line in open(rdir / "log.jsonl")]
    assert any(d and d["architecture"] == "no_mamba" for d in train_diag)


def test_interrupted_run_resumes_to_the_same_result(tmp_path):
    cfg = small_cfg()
    a = run(cfg, tmp_path / "full")
    assert run(cfg, tmp_path / "part", stop_after_steps=5) is None
    assert not os.path.exists(tmp_path / "part" / E.run_name(cfg) / "predictions.npz")
    b = run(cfg, tmp_path / "part")
    assert a["final_epoch"] == b["final_epoch"]


def test_checkpoint_excludes_frozen_clip_and_restores_logits(tmp_path):
    m = build(small_cfg())
    sd = m.trainable_state_dict()
    assert all(("lora_" in k) or not k.startswith("backbone.m.") for k in sd)
    r = build(small_cfg(1))
    r.load_trainable_state_dict(sd)
    x = torch.randn(3, 3, 32, 32)
    m.eval(), r.eval()
    with torch.no_grad():
        assert torch.equal(m(x)["logit"], r(x)["logit"])


def test_same_seed_gives_same_shared_weights_as_the_plain_arm():
    from src.train import make_model
    from test_train import text_embeds
    plain = make_model(tiny_clip(), text_embeds(), E.v2_config("plain", 0), taps=(2, 4), d_in=D_IN, d=D, d_state=4)
    nm = build(small_cfg(0))
    a, b = plain.state_dict(), nm.state_dict()
    shared = [k for k in b if k.startswith(("backbone.", "fusion."))]
    assert shared
    for k in shared:
        pk = k.replace("fusion.", "front.fusion.", 1) if k.startswith("fusion.") else k
        assert torch.equal(a[pk], b[k]), k