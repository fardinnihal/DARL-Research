# Step-2 report (fresh seeds)

Criteria: proposal/PREREG_STEP2.md (written before the runs).
Tuned c: {'mlp': {'l2init': 1e-05, 'scores': {'1e-05': 0.8054138872358535, '0.0001': 0.7337277770042419, '0.001': 0.11732777795857853}}, 'ci': {'l2init': 0.0001, 'scores': {'1e-05': 0.8453749999403953, '0.0001': 0.8582499995827675, '0.001': 0.8554999962449074}}, 'rl': {'l2init': 0.0001, 'scores': {'1e-05': 0.826726944541806, '0.0001': 0.9491713522640663, '0.001': 0.8031885565701213}}}

## E1 Continual ImageNet (seeds 10-15)

| arm | n | last_acc mean | sd | plasticity drop | dead frac |
|---|---|---|---|---|---|
| DARL-L2Init | 6 | 0.8773 | 0.0101 | 0.017 | 0.042 |
| DARL-B-tuned | 6 | 0.8022 | 0.0107 | 0.070 | 0.003 |
| ReLU | 6 | 0.5318 | 0.0545 | 0.306 | 0.753 |
| LReLU-0.3 | 6 | 0.8583 | 0.0114 | 0.031 | 0.075 |
| ReLU-ReDo-tuned | 6 | 0.8669 | 0.0121 | 0.018 | 0.008 |
| ReLU-CBP-tuned | 6 | 0.8619 | 0.0108 | 0.017 | 0.027 |
| ReLU-SnP | 6 | 0.8633 | 0.0109 | 0.017 | 0.380 |
| ReLU-L2Init | 6 | 0.8632 | 0.0120 | 0.020 | 0.082 |

**P1**: DARL-L2Init vs DARL-B-tuned: diff +0.0750, wins 6/6, one-sided p 0.0156; gap to best competitor (ReLU-ReDo-tuned) +0.0103 (need >= -0.01) -> **MET**

| competitor | diff (DARL-L2Init - it) | seeds won | two-sided p | Holm p |
|---|---|---|---|---|
| ReLU | +0.3455 | 6/6 | 0.0312 | 0.1875 |
| LReLU-0.3 | +0.0190 | 6/6 | 0.0312 | 0.1875 |
| ReLU-ReDo-tuned | +0.0103 | 6/6 | 0.0312 | 0.1875 |
| ReLU-CBP-tuned | +0.0154 | 6/6 | 0.0312 | 0.1875 |
| ReLU-SnP | +0.0140 | 6/6 | 0.0312 | 0.1875 |
| ReLU-L2Init | +0.0141 | 6/6 | 0.0312 | 0.1875 |

**P2**: parameter-norm growth (late/early) DARL-L2Init 1.00 vs DARL-B-tuned 2.95; lower on 6/6 seeds -> **MET**

## E2 MLP width 1024 (seeds 10-19)

### randlabel_hard

| arm | n | last_acc mean | diff (DARL-L2Init - arm) | seeds won | p | Holm p |
|---|---|---|---|---|---|---|
| DARL-L2Init | 10 | 0.8724 | - | - | - | - |
| DARL-B-tuned | 10 | 0.8842 | -0.0118 | 3/10 | 0.0488 | 0.0488 |
| ReLU | 10 | 0.1077 | +0.7647 | 10/10 | 0.0020 | 0.0117 |
| ReLU-ReDo-tuned-w | 10 | 0.7337 | +0.1387 | 10/10 | 0.0020 | 0.0117 |
| ReLU-SnP-w | 10 | 0.9117 | -0.0393 | 0/10 | 0.0020 | 0.0117 |
| ReLU-L2Init-w | 10 | 0.4685 | +0.4038 | 10/10 | 0.0020 | 0.0117 |
| ReLU-CBP-w | 10 | 0.1808 | +0.6916 | 10/10 | 0.0020 | 0.0117 |

No-break check (DARL-L2Init >= DARL-B-tuned - 0.01): NO

### cifar_randlabel

| arm | n | last_acc mean | diff (DARL-L2Init - arm) | seeds won | p | Holm p |
|---|---|---|---|---|---|---|
| DARL-L2Init | 10 | 0.7404 | - | - | - | - |
| DARL-B-tuned | 10 | 0.7370 | +0.0035 | 7/10 | 0.5566 | 0.5566 |
| ReLU | 10 | 0.1084 | +0.6320 | 10/10 | 0.0020 | 0.0117 |
| ReLU-ReDo-tuned-w | 10 | 0.2474 | +0.4930 | 10/10 | 0.0020 | 0.0117 |
| ReLU-SnP-w | 10 | 0.1085 | +0.6319 | 10/10 | 0.0020 | 0.0117 |
| ReLU-L2Init-w | 10 | 0.1084 | +0.6320 | 10/10 | 0.0020 | 0.0117 |
| ReLU-CBP-w | 10 | 0.1084 | +0.6320 | 10/10 | 0.0020 | 0.0117 |

No-break check (DARL-L2Init >= DARL-B-tuned - 0.01): yes

## E3 DQN replay ratio 16 (seeds 10-15), normalised by ReLU rr4 on the same seeds

rr4 ReLU raw final return: breakout 6.09, space_invaders 23.11

| arm | n | normalised score | sd |
|---|---|---|---|
| DARL-L2Init | 6 | 0.982 | 0.050 |
| DARL-B-tuned | 6 | 0.859 | 0.040 |
| ReLU | 6 | 0.746 | 0.033 |
| ReLU-ReDo | 6 | 0.851 | 0.071 |

**S2**: vs DARL-B-tuned: diff +0.123, wins 6/6, one-sided p 0.0156; vs ReDo: diff +0.131, wins 6/6, two-sided p 0.0312; half-recovery bar 0.873: MET (0.982)

