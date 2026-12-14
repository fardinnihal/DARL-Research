# Step-3 report

Criteria: proposal/PREREG_STEP3.md (written before the runs). Nothing re-tuned.

## Pooled seeds 10-23 (primary)

### Continual ImageNet

| arm | n | last_acc mean | sd |
|---|---|---|---|
| DARL-L2Init | 14 | 0.8772 | 0.0073 |
| DARL-B-tuned | 14 | 0.7985 | 0.0091 |
| ReLU | 14 | 0.5136 | 0.0375 |
| LReLU-0.3 | 14 | 0.8564 | 0.0081 |
| ReLU-ReDo-tuned | 14 | 0.8671 | 0.0084 |
| ReLU-CBP-tuned | 14 | 0.8608 | 0.0085 |
| ReLU-SnP | 14 | 0.8598 | 0.0092 |
| ReLU-L2Init | 14 | 0.8624 | 0.0095 |

| competitor | diff (DARL-L2Init - it) | seeds won | two-sided p | Holm p |
|---|---|---|---|---|
| ReLU | +0.3636 | 14/14 | 0.00012 | 0.00073 |
| LReLU-0.3 | +0.0208 | 14/14 | 0.00012 | 0.00073 |
| ReLU-ReDo-tuned | +0.0101 | 14/14 | 0.00012 | 0.00073 |
| ReLU-CBP-tuned | +0.0164 | 14/14 | 0.00012 | 0.00073 |
| ReLU-SnP | +0.0174 | 14/14 | 0.00098 | 0.00098 |
| ReLU-L2Init | +0.0148 | 14/14 | 0.00012 | 0.00073 |

**Q1** (all Holm p < 0.05, all diffs > 0): **MET**

**Q2**: vs DARL-B-tuned diff +0.0788, wins 14/14, one-sided p 6.1e-05; weight growth 1.00 vs 2.97, lower on 14/14 seeds -> **MET**

### DQN replay ratio 16 (normalised by ReLU rr4 of the same seed pool)

| arm | n | score | sd |
|---|---|---|---|
| DARL-L2Init | 14 | 0.992 | 0.045 |
| DARL-B-tuned | 14 | 0.833 | 0.040 |
| ReLU | 14 | 0.755 | 0.041 |
| ReLU-ReDo | 14 | 0.843 | 0.053 |

- vs DARL-B-tuned: diff +0.159, wins 14/14, two-sided p 0.00012, Holm p 0.00024
- vs ReLU-ReDo: diff +0.149, wins 14/14, two-sided p 0.00012, Holm p 0.00024
- half-recovery bar 0.877: met

**Q3**: **MET**

## New seeds 16-23 only (replication)

### Continual ImageNet

| arm | n | last_acc mean | sd |
|---|---|---|---|
| DARL-L2Init | 8 | 0.8772 | 0.0050 |
| DARL-B-tuned | 8 | 0.7957 | 0.0071 |
| ReLU | 8 | 0.5000 | 0.0000 |
| LReLU-0.3 | 8 | 0.8550 | 0.0049 |
| ReLU-ReDo-tuned | 8 | 0.8672 | 0.0052 |
| ReLU-CBP-tuned | 8 | 0.8601 | 0.0070 |
| ReLU-SnP | 8 | 0.8573 | 0.0074 |
| ReLU-L2Init | 8 | 0.8618 | 0.0080 |

| competitor | diff (DARL-L2Init - it) | seeds won | two-sided p | Holm p |
|---|---|---|---|---|
| ReLU | +0.3772 | 8/8 | 0.0078 | 0.047 |
| LReLU-0.3 | +0.0222 | 8/8 | 0.0078 | 0.047 |
| ReLU-ReDo-tuned | +0.0100 | 8/8 | 0.0078 | 0.047 |
| ReLU-CBP-tuned | +0.0171 | 8/8 | 0.0078 | 0.047 |
| ReLU-SnP | +0.0199 | 8/8 | 0.0078 | 0.047 |
| ReLU-L2Init | +0.0153 | 8/8 | 0.0078 | 0.047 |

**Q1** (all Holm p < 0.05, all diffs > 0): **MET**

**Q2**: vs DARL-B-tuned diff +0.0815, wins 8/8, one-sided p 0.0039; weight growth 1.00 vs 2.98, lower on 8/8 seeds -> **MET**

### DQN replay ratio 16 (normalised by ReLU rr4 of the same seed pool)

| arm | n | score | sd |
|---|---|---|---|
| DARL-L2Init | 8 | 1.000 | 0.038 |
| DARL-B-tuned | 8 | 0.814 | 0.037 |
| ReLU | 8 | 0.762 | 0.045 |
| ReLU-ReDo | 8 | 0.837 | 0.040 |

- vs DARL-B-tuned: diff +0.186, wins 8/8, two-sided p 0.0078, Holm p 0.016
- vs ReLU-ReDo: diff +0.162, wins 8/8, two-sided p 0.0078, Holm p 0.016
- half-recovery bar 0.881: met

**Q3**: **MET**

## Replication check (signs on seeds 16-23 match step 2): **YES**

