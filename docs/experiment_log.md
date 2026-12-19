# Experiment Log

One row per run. Never delete failed runs.

| Run ID | Date | Git commit | Fold | Protocol | Arm | Seed | Epochs | Config changes vs v1 | Test AUROC [95% CI] | AP | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R001 | 2026-11-14 | c6a2cc6 | Midjourney | controlled | frozen-probe-univfd | n/a (deterministic) | n/a | v1 probe, C=0.01 (chosen on val) | 0.829 [0.802, 0.853] | n/a | ref 0.826; M2 gate run |
| R002 | 2026-11-14 | c6a2cc6 | Midjourney | controlled | frozen-probe-multilayer | n/a (deterministic) | n/a | v1 probe, C=0.01 (chosen on val) | 0.868 [0.846, 0.891] | n/a | ref 0.875; M2 gate run |
| R003 | 2026-11-14 | c6a2cc6 | BigGAN | controlled | frozen-probe-univfd | n/a (deterministic) | n/a | v1 probe, C=0.01 (chosen on val) | 0.974 [0.965, 0.981] | n/a | ref 0.960; M2 gate run |
| R004 | 2026-11-14 | c6a2cc6 | BigGAN | controlled | frozen-probe-multilayer | n/a (deterministic) | n/a | v1 probe, C=0.10 (chosen on val) | 0.979 [0.971, 0.987] | n/a | ref 0.976; M2 gate run |
| R005 | 2026-11-14 | c6a2cc6 | ADM | controlled | frozen-probe-univfd | n/a (deterministic) | n/a | v1 probe, C=0.01 (chosen on val) | 0.899 [0.880, 0.916] | n/a | ref 0.889; M2 gate run |
| R006 | 2026-11-14 | c6a2cc6 | ADM | controlled | frozen-probe-multilayer | n/a (deterministic) | n/a | v1 probe, C=0.10 (chosen on val) | 0.963 [0.952, 0.972] | n/a | ref 0.977; M2 gate run |
| R007 | 2026-11-29 | f06a745 | Midjourney | controlled | steered | 0 | 5 | none (M9 frozen config) | 0.8873 [0.8669, 0.9072] | 0.8661 | skipped 4, nonfinite 0; best-val epoch 3 (val 0.9984): test 0.8851 |
| R008 | 2026-11-29 | f06a745 | Midjourney | controlled | plain | 0 | 5 | none (M9 frozen config) | 0.8896 [0.8689, 0.9088] | 0.8793 | skipped 4, nonfinite 0; best-val epoch 4 (val 0.9975): test 0.8907 |
| R009 | 2026-12-02 | 78c20d0 | Midjourney | controlled | steered | 1 | 5 | none (M9 frozen config) | 0.8795 [0.8585, 0.9000] | 0.8557 | skipped 4, nonfinite 0; best-val epoch 5 (val 0.9976): test 0.8795 |
| R010 | 2026-12-02 | 78c20d0 | Midjourney | controlled | plain | 1 | 5 | none (M9 frozen config) | 0.8752 [0.8541, 0.8952] | 0.8556 | skipped 4, nonfinite 0; best-val epoch 3 (val 0.9980): test 0.8811 |
| R011 | 2026-12-02 | 78c20d0 | Midjourney | controlled | steered | 2 | 5 | none (M9 frozen config) | 0.8756 [0.8544, 0.8965] | 0.8598 | skipped 4, nonfinite 0; best-val epoch 3 (val 0.9973): test 0.8799 |
| R012 | 2026-12-02 | 78c20d0 | Midjourney | controlled | plain | 2 | 5 | none (M9 frozen config) | 0.8822 [0.8620, 0.9022] | 0.8597 | skipped 4, nonfinite 0; best-val epoch 2 (val 0.9968): test 0.8769 |
| R013 | 2026-12-11 | 2ce0399 | Midjourney | controlled | plain | 0 | 5 | v2 split: 5-gen train, VQDM val (splits_v2); plain arm; select_tol 0.005 | 0.9217 [0.9062, 0.9373] | 0.9153 | skipped 4, nonfinite 0; val-selected epoch 2 (val 0.9331): test 0.9204 |
| R014 | 2026-12-11 | 2ce0399 | Midjourney | controlled | plain | 1 | 5 | v2 split: 5-gen train, VQDM val (splits_v2); plain arm; select_tol 0.005 | 0.9201 [0.9037, 0.9366] | 0.9131 | skipped 4, nonfinite 0; val-selected epoch 3 (val 0.9428): test 0.9208 |
| R015 | 2026-12-11 | 2ce0399 | Midjourney | controlled | plain | 2 | 5 | v2 split: 5-gen train, VQDM val (splits_v2); plain arm; select_tol 0.005 | 0.9159 [0.8994, 0.9328] | 0.9094 | skipped 4, nonfinite 0; val-selected epoch 2 (val 0.9505): test 0.9074 |
| R016 | 2026-12-14 | 33d7dfa | Midjourney | controlled | plain | 0 | 5 | v2 baseline + aug1 training augmentation (D029); plain arm | 0.9063 [0.8878, 0.9238] | 0.8975 | skipped 4, nonfinite 0; val-selected epoch 3 (val 0.9844): test 0.8866 |
| R017 | 2026-12-14 | 33d7dfa | Midjourney | controlled | plain | 1 | 5 | v2 baseline + aug1 training augmentation (D029); plain arm | 0.8962 [0.8758, 0.9146] | 0.8881 | skipped 4, nonfinite 0; val-selected epoch 3 (val 0.9817): test 0.8843 |
| R018 | 2026-12-14 | 33d7dfa | Midjourney | controlled | plain | 2 | 5 | v2 baseline + aug1 training augmentation (D029); plain arm | 0.8976 [0.8786, 0.9167] | 0.8935 | skipped 5, nonfinite 0; val-selected epoch 3 (val 0.9775): test 0.8934 |
| R019 | 2026-12-18 | 92f12ef | Midjourney | controlled | no_mamba | 0 | 5 | No-Mamba full-stack ablation: CLIP+LoRA, block-16/24 fusion, GAP+linear; v2 split; no augmentation | 0.9107 [0.8930, 0.9280] | 0.8939 | skipped 5, nonfinite 0; val-selected epoch 2 (val 0.9592): test 0.9049 |
| R020 | 2026-12-18 | 92f12ef | Midjourney | controlled | no_mamba | 1 | 5 | No-Mamba full-stack ablation: CLIP+LoRA, block-16/24 fusion, GAP+linear; v2 split; no augmentation | 0.9138 [0.8958, 0.9317] | 0.9041 | skipped 4, nonfinite 0; val-selected epoch 3 (val 0.9517): test 0.9140 |
| R021 | 2026-12-18 | 92f12ef | Midjourney | controlled | no_mamba | 2 | 5 | No-Mamba full-stack ablation: CLIP+LoRA, block-16/24 fusion, GAP+linear; v2 split; no augmentation | 0.9073 [0.8890, 0.9254] | 0.8965 | skipped 5, nonfinite 0; val-selected epoch 1 (val 0.9479): test 0.8819 |