# M10: No-Mamba arm (D031, D032)

Run 17-18 Dec 2026, analysed 19 Dec 2026. Colab T4, runs at 90394bb (training) and 92f12ef (diagnostics and test), 202 tests passed, gate PASS (`runs/v2_no_mamba_gate.json`, `runs/v2_no_mamba_results.zip`). Log rows R019-R021.

## Setup
- Arm `no_mamba`: CLIP ViT-L/14 + LoRA (r 8), block-16/24 LayerFusion, mean over the 576 patch tokens, Linear(384, 1). No concept affinity, Mamba, steering or concept readout.
- Config identical to the v2 baseline (D026) except `arm`: Midjourney fold, controlled protocol, splits_v2 (5 seen generators train, VQDM validation, 1,000 test images identical to v1), 5 epochs, batch 8, seeds 0-2, no augmentation.
- Trainable parameters: 1,184,515 (LoRA 786,432, fusion 397,698, classifier 385). Shared weights (LoRA, fusion) start identical to the plain arm for the same seed.
- Full-stack ablation: it removes affinity, Mamba and readout together. It cannot attribute an effect to Mamba alone.

## Results (Midjourney test AUROC, final epoch)
| Seed | No-mamba | 95% CI | Plain (R013-R015) | No-mamba minus plain |
|---|---|---|---|---|
| 0 | 0.9107 | [0.8930, 0.9280] | 0.9217 | -0.0110 |
| 1 | 0.9138 | [0.8958, 0.9317] | 0.9201 | -0.0063 |
| 2 | 0.9073 | [0.8890, 0.9254] | 0.9159 | -0.0086 |
| Mean | **0.9106** | | 0.9192 | **-0.0086 [-0.0166, -0.0002]** |

- Verdict (D031 rule, as written): no-mamba hurts. The upper CI bound is -0.0002, so the evidence is weak. Per-seed paired CIs of seeds 1 and 2 include 0. The CI covers test-image sampling, not training-seed variance.
- The D031 rule was fixed after the point estimates had been seen; it is not pre-registered.
- Secondary, same direction: accuracy at the validation threshold 0.830 vs 0.846; AP 0.898 vs 0.912 (mean); accuracy at logit 0 0.733 vs 0.748.

## Validation and selection
| | Epoch 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Val AUROC (mean over seeds) | .9433 | .9463 | .9519 | .9511 | .9516 |
| Val loss (mean over seeds) | .755 | .918 | 1.006 | 1.302 | 1.412 |

- Selected epochs by D026: [2, 3, 1]. Selected minus final: -0.0058, +0.0002, -0.0254, mean -0.0103 [-0.0145, -0.0057]. By the rule, no demonstrated difference (one seed positive); in practice selection did not help. Final epoch stays primary.
- Validation and test disagree on architecture: no-mamba has the higher VQDM validation AUROC (0.9516 vs 0.9391) and the lower Midjourney test AUROC. Same pattern as aug1 (D030). VQDM validation cannot rank architectures.
- Overfitting is not specific to the Mamba stack. No-mamba train loss reaches 0.000 and validation loss rises from epoch 1. Validation AUROC is flat after epoch 1 to 2.
- Calibration matches the baseline: val-derived thresholds are about -10 to -12.5, so logit 0 is not usable. Accuracy claims use the validation threshold.

## Process notes
- Seed 0 started at 90394bb; a missing `predict` import in `src/experiment.py` crashed the post-training diagnostics. It was fixed in 4805bdb and the runs were evaluated at 92f12ef. That import line is the only `src/` difference between the two commits.
- The post-run gate (`B.check_runs_against_baseline`) checks arm, epochs, non-finite steps, manifest and test hashes, test indices against the baseline, and a single commit. The commit check failed as expected and the span was accepted with the note above.

## What this does and does not show
- GAP + linear on the same fused CLIP features scores within about 0.009 AUROC of the full plain stack (affinity + 2 Mamba layers + concept readout). The stack's added value is small on this fold.
- Not attributed to Mamba: capacity (the plain arm has more trainable parameters) and the concept readout are confounded. In the plain arm one concept takes 71-75% of the affinity mass (entropy 0.81 of 2.77), so the concept structure is largely collapsed.
- M9 already found no steered-vs-plain difference. Neither steering nor, so far, the concept structure has been shown to help.
- One fold, one test set (1,000 images), three seeds.