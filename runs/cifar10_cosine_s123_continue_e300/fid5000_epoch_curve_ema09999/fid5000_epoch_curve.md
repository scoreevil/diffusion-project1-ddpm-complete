# EMA 0.9999 FID-5000 across continuation checkpoints

- Fixed sample seed: `314159`
- Fixed real seed: `271828`
- Real subset SHA-256: `c919f96d2474440910df617de0e3392af1fe106cc88016c360bed7a188e105ad`

| Epoch | Global step | FID-5000 | Status |
|---:|---:|---:|---|
| 225 | 87750 | 14.8550 | formal_preselected |
| 250 | 97500 | 14.3369 | posthoc |
| 275 | 107250 | 14.4423 | posthoc |
| 300 | 117000 | 14.8098 | posthoc |

> Epoch 225 remains the predeclared formal result. Epochs 250/275/300 are post-hoc measurements used only to describe the continuation trajectory.
