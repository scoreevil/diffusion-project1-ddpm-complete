# CIFAR-10 FID-5000 summary

- Sample seed: `314159`
- Real subset seed: `271828`
- Real subset SHA-256: `c919f96d2474440910df617de0e3392af1fe106cc88016c360bed7a188e105ad`
- Standard deviation: sample std across 3 training seeds (`ddof=1`)

| Schedule | Weights | FID-5000 mean ± std | Min | Max |
|---|---|---:|---:|---:|
| linear | raw | 27.2353 ± 2.2603 | 25.5432 | 29.8022 |
| linear | ema | 18.1821 ± 0.1610 | 18.0567 | 18.3636 |
| cosine | raw | 491.0445 ± 136.9583 | 340.2022 | 607.6061 |
| cosine | ema | 217.4063 ± 89.0184 | 159.1435 | 319.8750 |

## Per-run results

| Run | Schedule | Training seed | Raw FID | EMA FID | Raw - EMA |
|---|---|---:|---:|---:|---:|
| cifar10_linear_s42 | linear | 42 | 29.8022 | 18.1259 | 11.6763 |
| cifar10_cosine_s42 | cosine | 42 | 340.2022 | 173.2005 | 167.0018 |
| cifar10_linear_s123 | linear | 123 | 26.3604 | 18.3636 | 7.9968 |
| cifar10_cosine_s123 | cosine | 123 | 525.3251 | 159.1435 | 366.1817 |
| cifar10_linear_s2026 | linear | 2026 | 25.5432 | 18.0567 | 7.4866 |
| cifar10_cosine_s2026 | cosine | 2026 | 607.6061 | 319.8750 | 287.7310 |
