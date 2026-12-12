# M10 phases 3-5: v2 baseline (D027)

Records the v1 to v2 transition. Run 11 Dec 2026, commit 2ce0399, Colab T4, 188 tests passed, gate PASS (`runs/v2_baseline_gate.json`, `runs/v2_baseline_results.zip`). Log rows R013-R015.

## Setup
- Midjourney fold, plain arm, seeds 0-2, 5 epochs, `splits_v2` (train: ADM, BigGAN, GLIDE, SD15, Wukong; validation: VQDM, 600 images; test: 1,000 images, identical to v1).
- v2 config differs from the frozen M9 config only in `split` (v1 to v2) and `select_tol` (None to 0.005).
- The manifest hash is identical across the three runs. Skipped fp16 scaler steps: 4 per run. Non-finite steps: 0.

## Results (Midjourney test AUROC)
| Seed | Final epoch | 95% CI | Val-selected epoch | Selected test | Selected minus final |
|---|---|---|---|---|---|
| 0 | 0.9217 | [0.9062, 0.9373] | 2 | 0.9204 | -0.0013 |
| 1 | 0.9201 | [0.9037, 0.9366] | 3 | 0.9208 | +0.0007 |
| 2 | 0.9159 | [0.8994, 0.9328] | 2 | 0.9074 | -0.0085 |
| Mean | **0.9192** | | | 0.9162 | -0.0030 |

- M9 plain (v1 split) mean: 0.8823. v2 minus M9: +0.037. Every v2 seed (0.916 to 0.922) is above every M9 plain seed (0.875 to 0.890).
- The gain is confounded with the split change: VQDM left training and became validation. v2 is the new baseline; it is not evidence that the model improved.
- D026 selection rule (earliest epoch within 0.005 of the maximum val AUROC) worked as declared. Selection gave no demonstrated benefit. Final epoch stays primary.

## Per-epoch validation (VQDM, n=600)
| Seed | Val AUROC, epochs 1-5 | Val loss, epochs 1-5 |
|---|---|---|
| 0 | .9269 .9331 .9336 .9314 .9325 | .76 1.88 1.58 2.04 1.80 |
| 1 | .9251 .9304 .9428 .9375 .9380 | 2.11 1.69 1.19 2.07 2.02 |
| 2 | .9274 .9505 .9447 .9441 .9468 | 1.21 0.80 1.53 1.71 1.68 |

- Val AUROC is flat within noise (CI about +-0.018). It cannot pick an epoch. Seed 2 had the highest val AUROC (epoch 2) and the worst selected test result.
- Train loss falls to about 1e-4 by epoch 4-5 while val loss stays at 1-2. Overfitting persists.

## Calibration finding
Ranking transfers to the unseen generator; the logit-0 threshold does not.
| Seed | Test acc at logit 0 | Real recall | Fake recall | Test acc at val-derived threshold |
|---|---|---|---|---|
| 0 | 0.769 | 0.958 | 0.580 | 0.857 |
| 1 | 0.755 | 0.968 | 0.542 | 0.850 |
| 2 | 0.719 | 0.964 | 0.474 | 0.831 |

- Test logits average -7 to -9.5, so most unseen-generator fakes are scored as real.
- A threshold set on VQDM validation recovers balanced recall (test accuracy 0.83 to 0.86).
- Decision: accuracy claims use a validation-set threshold, not logit 0. AUROC remains the primary metric.

## Concept routing (plain arm, val diagnostics)
- Alpha entropy 0.71 to 0.81 (uniform 2.77, init 2.744). One concept takes 71 to 75% of usage; the least-used takes under 0.1%.
- Not compared with the M9 diagnostics, so it is unknown whether this is new. It matters for the steered arm, which needs the concepts to differ. To check before any steering work.

## Next (phase 6)
- Document (this file), then retrain on all six generators.
- Epoch count: keep 5. Nothing here supports changing it. Three epochs would save about 40% of compute and would be a separate one-factor test.