# WP3 report: continual MinAtar

Criteria: proposal/PREREG_WP3.md (written before the runs).

Normaliser (ReLU cycle-1 mean return): breakout 4.97, space_invaders 14.10, asterix 0.60, freeway 1.05, seaquest 0.38

| arm | n | cycle 1 | cycle 2 | c2 per game (normalised) |
|---|---|---|---|---|
| ReLU | 5 | 1.000 | 1.840 ± 1.245 | break 0.88, space 1.05, aster 0.89, freew 5.05, seaqu 1.33 |
| ReLU-ReDo | 5 | 1.064 | 0.877 ± 0.136 | break 0.93, space 0.82, aster 1.01, freew 0.67, seaqu 0.96 |
| LReLU-0.3 | 5 | 0.921 | 0.799 ± 0.056 | break 0.96, space 0.99, aster 1.02, freew 0.10, seaqu 0.92 |
| DARL-B-tuned | 5 | 0.827 | 0.728 ± 0.070 | break 0.89, space 0.76, aster 0.93, freew 0.29, seaqu 0.78 |

1. ReLU cycle-2 score 1.840 (cycle 1 = 1.0), lower on 2/5 games -> plasticity loss NOT PRESENT

**WP3: regime shows no plasticity loss; no claim about DARL is made.**

- DARL-B-tuned: cycle-2 0.728, Δ vs ReLU -1.113, one-sided Wilcoxon p 0.969 (n 5)
- ReLU-ReDo: cycle-2 0.877, Δ vs ReLU -0.964, one-sided Wilcoxon p 0.906 (n 5)
- LReLU-0.3: cycle-2 0.799, Δ vs ReLU -1.041, one-sided Wilcoxon p 0.938 (n 5)
