# Three rounds of residual learning and adapter composition

## Experiment A — full boosting

| Round-three comparison | OpenWebMath | arXiv |
|---|---:|---:|
| Boost vs continuous rank 4 with shuffle | −1.443% [−18.34, −11.05] | −4.725% [−52.50, −39.76] |
| Boost vs continuous rank 4 with selection | −1.639% [−20.09, −12.96] | −6.057% [−67.23, −50.32] |
| Boost vs sequential merge with shuffle | +0.401% [2.43, 5.95] | +1.040% [7.94, 13.24] |
| Boost vs fixed rank 12 with shuffle | −2.243% [−29.05, −16.90] | −10.161% [−108.80, −85.07] |
| Continuous selection vs continuous shuffle | +0.193% [0.18, 3.60] | +1.256% [9.84, 15.48] |
| Sequential merge with shuffle vs continuous shuffle | −1.851% [−21.98, −15.02] | −5.826% [−63.37, −49.79] |
| Fixed rank 12 vs continuous rank 4, both shuffled | +0.782% [4.83, 11.83] | +4.934% [44.21, 56.95] |

## Experiment B — composition with identical shuffled schedules

| Round-three gain over full merge-and-freeze | OpenWebMath | arXiv |
|---|---:|---:|
| Frozen additive branches | −0.021% [−0.88, 0.43] | +0.032% [−0.27, 0.94] |
| Joint expansion | +1.963% [15.47, 24.31] | +7.510% [67.46, 88.24] |
| Half-weight merge | −1.509% [−18.34, −12.08] | −3.691% [−39.36, −33.11] |
| Independent averaging | −2.106% [−25.23, −17.03] | −5.327% [−55.91, −47.97] |
