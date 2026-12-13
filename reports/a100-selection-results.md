# Residual selection at fixed rank 12 lost to shuffle at equal time

## Main results

| Policy | PPL at 48 s | Mean elapsed s | Steps | WikiText PPL change vs base at cutoff | PPL at 96 steps | Seconds for 96 | Selection seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shuffle | 4.94458 | 48.18 | 127 | −5.26% | 4.97231 | 36.43 | 0.001 |
| High loss | 4.96421 | 48.21 | 106 | −4.64% | 4.97306 | 44.42 | 7.97 |
| Residual | 4.98330 | 48.25 | 85 | −3.90% | 4.97305 | 52.42 | 15.95 |

## Paired changes

| Budget | Control | Seed 91 | Seed 92 | Seed 93 | Pooled | 95% interval |
|---|---|---:|---:|---:|---:|---:|
| 48 seconds | Shuffle | −0.752 | −0.767 | −0.830 | −0.783 | [−1.012, −0.578] |
| 48 seconds | High loss | −0.330 | −0.390 | −0.434 | −0.385 | [−0.508, −0.287] |
| 96 updates | Shuffle | −0.035 | +0.032 | −0.041 | −0.015 | [−0.079, +0.043] |
| 96 updates | High loss | −0.023 | +0.042 | −0.018 | +0.0002 | [−0.043, +0.043] |
