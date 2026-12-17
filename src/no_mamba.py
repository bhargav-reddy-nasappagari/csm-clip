
"""M10: No-Mamba visual baseline.

CLIP ViT-L/14 + LoRA
    -> block-16/24 LayerFusion
    -> global average pooling over patch tokens
    -> linear binary classifier

Intentionally excludes:
    - text/concept embeddings
    - concept affinity
    - Mamba / steering
    - concept-wise readout
"""

import torch
import torch.nn as nn

from src.backbone import ClipLoRABackbone
from src.fusion import LayerFusion


_CLIP_PREFIX = "backbone.m."


def _is_checkpointed(key):
    return ("lora_" in key) or not key.startswith(_CLIP_PREFIX)


class NoMambaDetector(nn.Module):
    def __init__(
        self,
        vision_model,
        taps=(16, 24),
        lora_r=8,
        lora_alpha=16.0,
        d_in=1024,
        d=384,
        seed=0,
    ):
        super().__init__()

        torch.manual_seed(seed)

        self.arm = "no_mamba"

        self.backbone = ClipLoRABackbone(
            vision_model,
            taps=taps,
            r=lora_r,
            alpha=lora_alpha,
        )

        self.fusion = LayerFusion(
            n_taps=len(taps),
            d_in=d_in,
            d_out=d,
        )

        self.classifier = nn.Linear(d, 1)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.m.eval()
        return self

    def forward(self, x):
        # Extract CLIP intermediate patch-token representations.
        taps = self.backbone(x)

        # Fuse block-16 and block-24 representations.
        X = self.fusion(taps)

        # Aggregate all spatial tokens into one image representation.
        pooled = X.mean(dim=1)

        # Binary classification.
        with torch.autocast(
            device_type=x.device.type,
            enabled=False,
        ):
            logit = self.classifier(pooled.float()).squeeze(-1)

        return {
            "logit": logit,
            "pooled": pooled,
        }

    def trainable_state_dict(self):
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if _is_checkpointed(k)
        }

    def load_trainable_state_dict(self, sd):
        result = self.load_state_dict(sd, strict=False)

        assert not result.unexpected_keys, (
            f"Unexpected checkpoint keys: {result.unexpected_keys[:3]}"
        )

        missing = [
            k for k in result.missing_keys
            if _is_checkpointed(k)
        ]

        assert not missing, (
            f"Missing checkpoint keys: {missing[:3]}"
        )

    def param_report(self):
        def count(prefix=None):
            return sum(
                p.numel()
                for name, p in self.named_parameters()
                if p.requires_grad
                and (prefix is None or name.startswith(prefix))
            )

        return {
            "trainable": count(),
            "lora": count("backbone."),
            "fusion": count("fusion."),
            "classifier": count("classifier."),
            "mamba": 0,
            "gates": 0,
            "concepts": 0,
        }
