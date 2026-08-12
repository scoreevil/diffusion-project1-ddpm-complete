# CIFAR-10 FID-5000 summary

- Sample seed: `314159`
- Real subset seed: `271828`
- Real subset SHA-256: `c919f96d2474440910df617de0e3392af1fe106cc88016c360bed7a188e105ad`
- Sampler: `ddpm_clip_x0` (`clip_x0=True`)
- Standard deviation: sample std across 3 training seeds (`ddof=1`)

| Schedule | Weights | FID-5000 mean ± std | Min | Max |
|---|---|---:|---:|---:|
| linear | raw | 27.1876 ± 2.2892 | 25.4391 | 29.7787 |
| linear | ema | 18.1788 ± 0.1395 | 18.0673 | 18.3353 |
| cosine | raw | 29.3622 ± 1.5276 | 28.4464 | 31.1257 |
| cosine | ema | 15.8441 ± 0.1749 | 15.6964 | 16.0373 |

## Per-run results

| Run | Schedule | Training seed | Raw FID | EMA FID | Raw - EMA |
|---|---|---:|---:|---:|---:|
| cifar10_linear_s42 | linear | 42 | 29.7787 | 18.1337 | 11.6449 |
| cifar10_cosine_s42 | cosine | 42 | 28.5145 | 16.0373 | 12.4772 |
| cifar10_linear_s123 | linear | 123 | 26.3452 | 18.3353 | 8.0099 |
| cifar10_cosine_s123 | cosine | 123 | 28.4464 | 15.7985 | 12.6479 |
| cifar10_linear_s2026 | linear | 2026 | 25.4391 | 18.0673 | 7.3718 |
| cifar10_cosine_s2026 | cosine | 2026 | 31.1257 | 15.6964 | 15.4293 |
