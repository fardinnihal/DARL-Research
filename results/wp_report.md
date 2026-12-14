# WP1 / WP2 report

Criteria: proposal/PREREG_WP1_WP2.md (written before the runs).

## WP1: DARL under LayerNorm

### LayerNorm

| task | arm | n | last_acc (mean ± s.d.) | final dead | final dormant |
|---|---|---|---|---|---|
| randlabel_hard | ReLU | 10 | 0.145 ± 0.019 | 0.407 | 0.631 |
| randlabel_hard | ReLU-ReDo | 10 | 0.414 ± 0.044 | 0.374 | 0.398 |
| randlabel_hard | DARL-B-tuned | 10 | 0.342 ± 0.013 | 0.002 | 0.021 |
| randlabel_hard | DARL-S-tuned | 10 | 0.328 ± 0.018 | 0.002 | 0.013 |
| randlabel_hard | DARL-S | 10 | 0.262 ± 0.016 | 0.002 | 0.099 |
| randlabel_hard | DARL-ReDo-tuned | 10 | 0.333 ± 0.016 | 0.003 | 0.018 |
| randlabel_hard | LReLU-0.3 | 10 | 0.159 ± 0.006 | 0.002 | 0.122 |

| cifar_randlabel | ReLU | 10 | 0.442 ± 0.044 | 0.077 | 0.270 |
| cifar_randlabel | ReLU-ReDo | 10 | 0.714 ± 0.037 | 0.186 | 0.200 |
| cifar_randlabel | DARL-B-tuned | 10 | 0.517 ± 0.016 | 0.000 | 0.006 |
| cifar_randlabel | DARL-S-tuned | 10 | 0.521 ± 0.014 | 0.000 | 0.005 |
| cifar_randlabel | DARL-S | 10 | 0.552 ± 0.012 | 0.001 | 0.033 |
| cifar_randlabel | DARL-ReDo-tuned | 10 | 0.531 ± 0.016 | 0.001 | 0.008 |
| cifar_randlabel | LReLU-0.3 | 10 | 0.260 ± 0.014 | 0.003 | 0.006 |

Paired tests, reference **ReLU-ReDo** (Δ = arm − ref; Holm over arms within task):

| task | arm | n | Δ mean | p (Holm) |
|---|---|---|---|---|
| randlabel_hard | DARL-S-tuned | 10 | -0.086 | 0.00586 |
| randlabel_hard | DARL-S | 10 | -0.152 | 0.00586 |
| randlabel_hard | DARL-ReDo-tuned | 10 | -0.081 | 0.00586 |
| cifar_randlabel | DARL-S-tuned | 10 | -0.193 | 0.00586 |
| cifar_randlabel | DARL-S | 10 | -0.163 | 0.00586 |
| cifar_randlabel | DARL-ReDo-tuned | 10 | -0.183 | 0.00586 |

### no norm

| task | arm | n | last_acc (mean ± s.d.) | final dead | final dormant |
|---|---|---|---|---|---|
| randlabel_hard | ReLU | 10 | 0.113 ± 0.018 | 0.803 | 0.889 |
| randlabel_hard | ReLU-ReDo | 10 | 0.323 ± 0.072 | 0.002 | 0.051 |
| randlabel_hard | DARL-B-tuned | 10 | 0.611 ± 0.012 | 0.000 | 0.000 |
| randlabel_hard | DARL-S-tuned | 10 | 0.621 ± 0.008 | 0.000 | 0.000 |
| randlabel_hard | DARL-S | 10 | 0.417 ± 0.006 | 0.001 | 0.002 |
| randlabel_hard | DARL-ReDo-tuned | 10 | 0.611 ± 0.012 | 0.000 | 0.000 |
| randlabel_hard | LReLU-0.3 | 10 | 0.493 ± 0.011 | 0.000 | 0.001 |

| cifar_randlabel | ReLU | 10 | 0.108 ± 0.001 | 0.443 | 0.614 |
| cifar_randlabel | ReLU-ReDo | 10 | 0.167 ± 0.026 | 0.002 | 0.107 |
| cifar_randlabel | DARL-B-tuned | 10 | 0.773 ± 0.008 | 0.000 | 0.000 |
| cifar_randlabel | DARL-S-tuned | 10 | 0.782 ± 0.009 | 0.000 | 0.000 |
| cifar_randlabel | DARL-S | 10 | 0.548 ± 0.008 | 0.000 | 0.001 |
| cifar_randlabel | DARL-ReDo-tuned | 10 | 0.773 ± 0.008 | 0.000 | 0.000 |
| cifar_randlabel | LReLU-0.3 | 10 | 0.658 ± 0.011 | 0.001 | 0.004 |

Paired tests, reference **DARL-B-tuned** (Δ = arm − ref; Holm over arms within task):

| task | arm | n | Δ mean | p (Holm) |
|---|---|---|---|---|
| randlabel_hard | DARL-S-tuned | 10 | +0.010 | 0.0977 |
| randlabel_hard | DARL-S | 10 | -0.194 | 0.00586 |
| randlabel_hard | DARL-ReDo-tuned | 10 | +0.000 | 1 |
| cifar_randlabel | DARL-S-tuned | 10 | +0.009 | 0.0391 |
| cifar_randlabel | DARL-S | 10 | -0.225 | 0.00586 |
| cifar_randlabel | DARL-ReDo-tuned | 10 | +0.000 | 1 |

- randlabel_hard: LN Δ vs ReDo -0.086 (p 0.00586); no-norm Δ vs DARL-B-tuned +0.010 (p 0.0977) -> primary NOT MET
- cifar_randlabel: LN Δ vs ReDo -0.193 (p 0.00586); no-norm Δ vs DARL-B-tuned +0.009 (p 0.0391) -> primary NOT MET

**WP1 primary criterion: NOT MET**

## WP2: what predicts plasticity loss?

For each diagnostic: Spearman ρ across arms (arm means) between plasticity_drop and (a) the value at the end of the sequence, (b) its change from task 1. Then the fraction of seeds in which it separates DARL-B from DARL-B-tuned in the direction of the across-arm correlation.

### randlabel_hard

| diagnostic | ρ (end) | ρ (change) | DARL-B vs tuned, seeds in direction |
|---|---|---|---|
| srank | -0.62 | -0.60 | 10/10 (end) |
| srank_last | -0.62 | -0.48 | 10/10 (end) |
| wnorm | -0.15 | -0.18 | 0/10 (chg) |
| lin_frac | +0.85 | +0.55 | 10/10 (end) |
| neg_frac | +0.62 | +0.63 | 10/10 (chg) |
| pre_mean | -0.85 | -0.85 | 10/10 (end) |
| pre_std | +0.70 | +0.70 | 10/10 (end) |
| grad_norm | -0.88 | -0.92 | 10/10 (chg) |
| dead_frac | +0.89 | +0.90 | 3/10 (chg) |
| dormant_frac | +0.77 | +0.55 | 4/10 (end) |

### cifar_randlabel

| diagnostic | ρ (end) | ρ (change) | DARL-B vs tuned, seeds in direction |
|---|---|---|---|
| srank | -0.87 | -0.73 | 10/10 (end) |
| srank_last | -0.22 | -0.10 | 10/10 (end) |
| wnorm | -0.58 | -0.65 | 0/10 (chg) |
| lin_frac | +0.85 | +0.62 | 6/10 (end) |
| neg_frac | +0.30 | +0.45 | 10/10 (chg) |
| pre_mean | -0.65 | -0.62 | 10/10 (end) |
| pre_std | +0.62 | +0.62 | 10/10 (end) |
| grad_norm | -0.70 | -0.68 | 10/10 (end) |
| dead_frac | +0.86 | +0.86 | 6/10 (chg) |
| dormant_frac | +0.88 | +0.67 | 5/10 (end) |

**WP2 diagnostics meeting the criterion on both tasks: grad_norm**
