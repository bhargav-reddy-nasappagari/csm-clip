# M10 plan and the validation generator (D024, D025, D026)

Why: the v1 validation set holds the same generators as training, so val AUROC is 0.996 after epoch 1 and cannot see unseen-generator generalisation (M9 review). v2 uses one whole seen generator as validation.

## Status (11 Dec 2026)
- Phase 1 probe check: done, VQDM chosen (D025).
- Phase 2 `splits_v2`: done and committed. Midjourney fold: train 3,000 (ADM, BigGAN, GLIDE, SD15, Wukong + 1,500 reals), val 600 (VQDM + 300 reals), test 1,000 identical to v1 (hash recorded). Same for the BigGAN and ADM folds.
- Phases 3-4 code written (notebook 11, per-epoch validation metrics, D026 selection rule). Not yet run. Colab runs the full pytest first because the new `train.py` / `experiment.py` tests need torch.
- Next: run notebook 11 (plain arm, 3 seeds, about 35 min each), then phase 5 reads straight from those runs.

## Agreed plan (4 Dec 2026)
Phases in order, one factor changed at a time, plain arm only, final epoch stays the primary result:
1. Probe check to choose the validation generator (done, below).
2. `splits_v2`: same images regrouped; test list byte-identical to v1; integrity assertions (done).
3. Five-generator baseline: v1 config, plain arm, 3 seeds.
4. Per-epoch metrics (val AUROC with CI, loss, accuracy at logit 0, real and fake recall) and the predeclared checkpoint rule: highest val AUROC, earliest epoch within 0.005 of the maximum (D026).
5. Compare final-epoch and val-selected checkpoints over 3 seeds on the untouched test set. The same runs as phase 3 supply this, because each run keeps every epoch's weights.
6. Document, then retrain on all six generators with the chosen epoch count.

## Probe check (run 5 Dec 2026, train-split data only, test cache never opened)
Frozen multilayer probe (CLS of layers 16 and 24), train on the other generators, score the candidate generator's 300 fakes + 300 reals. AUROC per fold:

| Candidate | ADM fold | BigGAN fold | Midjourney fold | Mean |
|---|---|---|---|---|
| GLIDE | 0.999 | 0.996 | 0.996 | 0.997 |
| SD15 | 0.992 | 0.991 | 0.984 | 0.989 |
| Wukong | 0.980 | 0.980 | 0.986 | 0.982 |
| **VQDM** | 0.774 | 0.838 | 0.935 | **0.849** |

Not candidates (they are test folds): ADM 0.962-0.973, BigGAN 0.982-0.998, Midjourney 0.883-0.894. UnivFD probe on VQDM: 0.877 / 0.903 / 0.942.

Rule (D024): candidates seen in all folds; eligible if mean multilayer AUROC is in [0.80, 0.95]; choose the one closest to 0.875. Only VQDM is eligible, so **VQDM is the validation generator** (D025). GLIDE, which I had proposed as a default, would have saturated at about 0.997 like the v1 val set.

## Caveats
- VQDM difficulty depends on the fold (0.774 to 0.935), so val AUROC is not comparable across folds. It is for choosing epochs and comparing recipes within a fold. In the Midjourney fold (0.935, CI [0.916, 0.952]) there is headroom but less than at the other folds.
- 600 validation images give an AUROC CI of about +-0.018, so epoch differences under about 0.02 are not resolvable. Judge by the whole curve and val loss, not one AUROC value.
- A frozen probe may not predict full-model behaviour.
- On VQDM the multilayer probe is worse than the UnivFD probe in the BigGAN and ADM folds (0.838 vs 0.903, 0.774 vs 0.877). Possibly mid-layer features carry generator-specific cues that do not transfer; a hypothesis to keep in mind for the 16/24 fusion.
- Removing VQDM from training changes the data as well as the validation; the baseline is compared with M9 plain on the same test images to measure that effect.