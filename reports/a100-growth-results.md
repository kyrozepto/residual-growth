# Starting at rank 12 beat progressive growth on Qwen2.5-7B

## Capacity and timing

| Method | PPL at 96 updates | Mean seconds | WikiText PPL change vs base | PPL at 32 s | Mean seconds at cutoff | Updates |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 4 | 5.00349 | 36.27 | −2.75% | 5.00911 | 32.12 | 85 |
| Fixed 12 | 4.97227 | 37.28 | −4.16% | 4.98442 | 32.23 | 83 |
| Growth 4 → 8 → 12 | 4.99475 | 36.79 | −3.16% | 5.00381 | 32.13 | 84 |

## Paired results

| Budget | Control | Seed 88 | Seed 89 | Seed 90 | Pooled | 95% interval |
|---|---|---:|---:|---:|---:|---:|
| 96 updates | Fixed 12 | −0.456 | −0.492 | −0.408 | −0.452 | [−0.574, −0.340] |
| 96 updates | Fixed 4 | +0.217 | +0.140 | +0.167 | +0.175 | [+0.114, +0.234] |
| 32 s | Fixed 12 | −0.390 | −0.426 | −0.352 | −0.389 | [−0.492, −0.297] |
| 32 s | Fixed 4 | +0.133 | +0.078 | +0.106 | +0.106 | [+0.065, +0.149] |
