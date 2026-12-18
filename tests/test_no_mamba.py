import torch

from src.no_mamba import NoMambaDetector
from test_train import tiny_clip

def build_model():
    return NoMambaDetector(
        tiny_clip(),
        taps=(2, 4),
        d_in=32,
        d=24,
        seed=0,
    )

def test_output_shape():
    model = build_model()
    x = torch.randn(2, 3, 32, 32)

    out = model(x)

    assert out["logit"].shape == (2,)
    assert out["pooled"].shape == (2, 24)

def test_no_mamba_or_concept_modules():
    model = build_model()

    assert not hasattr(model, "mamba")
    assert not hasattr(model, "front")
    assert not hasattr(model, "head")

    assert not any(
        "mamba" in name.lower()
        or "concept" in name.lower()
        for name, _ in model.named_parameters()
    )

def test_only_trainable_parameters_are_saved():
    model = build_model()
    state = model.trainable_state_dict()

    assert state
    assert all(
        "lora_" in key or not key.startswith("backbone.m.")
        for key in state
    )

def test_checkpoint_round_trip():
    model = build_model()
    state = model.trainable_state_dict()

    restored = build_model()
    restored.load_trainable_state_dict(state)

    x = torch.randn(2, 3, 32, 32)

    model.eval()
    restored.eval()

    with torch.no_grad():
        a = model(x)["logit"]
        b = restored(x)["logit"]

    assert torch.equal(a, b)

def test_frozen_clip_stays_frozen():
    model = build_model()

     for name, p in model.backbone.m.named_parameters():
        if "lora_" in name:
            assert p.requires_grad, f"LoRA parameter unexpectedly frozen: {name}"
        else:
            assert not p.requires_grad, f"Base CLIP parameter unexpectedly trainable: {name}"

    assert all(
            p.requires_grad
            for p in model.fusion.parameters()
        )

    assert all(
            p.requires_grad
            for p in model.classifier.parameters()
        )

def test_parameter_report():
    model = build_model()
    report = model.param_report()

    assert report["mamba"] == 0
    assert report["gates"] == 0
    assert report["concepts"] == 0
    assert report["trainable"] == (
        report["lora"]
        + report["fusion"]
        + report["classifier"]
    )