# Hypothesis re-tests (H2, H4, H5)

Criteria fixed before the runs finished; see the docstring of scripts/hypotheses_report.py.

## H4: sparsity after DARL-anneal (Tier A, seeds 100-149, 2000 + 200 anneal epochs)

| setting | arm | n | sparsity (exact zeros) | live-unit sparsity | dead | median MSE | sparsity before anneal | MSE before anneal | |Δ sparsity vs ReLU| | dead vs ReLU p | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1-abs-L10-W2 | ReLU-He | 50 | 0.773 | 0.430 | 0.619 | 2.6e-01 | 0.773 | 2.6e-01 | 0.000 | – |  |
| S1-abs-L10-W2 | LReLU-0.01 | 50 | 0.000 | 0.000 | 0.250 | 2.5e-07 | 0.000 | 5.9e-07 | 0.773 | – |  |
| S1-abs-L10-W2 | DARL-B | 50 | 0.196 | 0.227 | 0.149 | 3.5e-04 | 0.000 | 6.2e-06 | 0.577 | 1.1e-09 | NOT SUPPORTED |
| S1-abs-L10-W2 | DARL-B-tuned | 50 | 0.210 | 0.235 | 0.116 | 4.1e-06 | 0.000 | 1.1e-06 | 0.563 | 7.7e-10 | NOT SUPPORTED |
| S1-abs-L10-W2 | Noise-0.05 | 50 | 0.244 | 0.251 | 0.030 | 8.3e-07 | 0.000 | 1.3e-04 | 0.529 | 7.6e-10 | NOT SUPPORTED |
| S2-abs-L20-W4 | ReLU-He | 50 | 0.709 | 0.287 | 0.607 | 2.6e-01 | 0.708 | 2.6e-01 | 0.000 | – |  |
| S2-abs-L20-W4 | LReLU-0.01 | 50 | 0.000 | 0.000 | 0.276 | 5.3e-07 | 0.000 | 7.0e-07 | 0.709 | – |  |
| S2-abs-L20-W4 | DARL-B | 50 | 0.226 | 0.274 | 0.190 | 1.5e-05 | 0.000 | 8.5e-06 | 0.483 | 7.8e-10 | NOT SUPPORTED |
| S2-abs-L20-W4 | DARL-B-tuned | 50 | 0.320 | 0.364 | 0.126 | 3.5e-05 | 0.000 | 1.4e-05 | 0.389 | 7.8e-10 | NOT SUPPORTED |
| S2-abs-L20-W4 | Noise-0.05 | 50 | 0.336 | 0.342 | 0.019 | 1.6e-06 | 0.000 | 2.8e-05 | 0.373 | 7.8e-10 | NOT SUPPORTED |
| S3-abs2d-L20-W4 | ReLU-He | 50 | 0.694 | 0.350 | 0.545 | 6.6e-01 | 0.693 | 6.6e-01 | 0.000 | – |  |
| S3-abs2d-L20-W4 | LReLU-0.01 | 50 | 0.000 | 0.000 | 0.225 | 8.0e-02 | 0.000 | 8.1e-02 | 0.694 | – |  |
| S3-abs2d-L20-W4 | DARL-B | 50 | 0.187 | 0.218 | 0.167 | 6.1e-02 | 0.000 | 3.3e-02 | 0.507 | 8.5e-10 | NOT SUPPORTED |
| S3-abs2d-L20-W4 | DARL-B-tuned | 50 | 0.252 | 0.275 | 0.084 | 1.1e-02 | 0.000 | 4.0e-03 | 0.442 | 7.8e-10 | NOT SUPPORTED |
| S3-abs2d-L20-W4 | Noise-0.05 | 50 | 0.215 | 0.216 | 0.003 | 1.2e-04 | 0.000 | 1.5e-03 | 0.478 | 7.8e-10 | NOT SUPPORTED |

## H2: placement vs causal controls in continual learning (Tier C, 10 seeds)

Δ = DARL − control in last-task accuracy; Holm over the three controls.

| task | DARL | DARL acc | control | control acc | Δ | p (Holm) | DARL better? |
|---|---|---|---|---|---|---|---|
| randlabel_hard | DARL-B | 0.403 | slope-matched | 0.255 | +0.149 | 0.006 | yes |
| randlabel_hard | DARL-B | 0.403 | frozen | 0.200 | +0.203 | 0.006 | yes |
| randlabel_hard | DARL-B | 0.403 | shuffled | 0.391 | +0.012 | 0.020 | yes |
| | **DARL-B: H2 SUPPORTED** | | | | | | |
| randlabel_hard | DARL-B-tuned | 0.611 | slope-matched | 0.225 | +0.386 | 0.006 | yes |
| randlabel_hard | DARL-B-tuned | 0.611 | frozen | 0.206 | +0.405 | 0.006 | yes |
| randlabel_hard | DARL-B-tuned | 0.611 | shuffled | 0.551 | +0.060 | 0.006 | yes |
| | **DARL-B-tuned: H2 SUPPORTED** | | | | | | |
| cifar_randlabel | DARL-B | 0.540 | slope-matched | 0.284 | +0.255 | 0.004 | yes |
| cifar_randlabel | DARL-B | 0.540 | frozen | 0.271 | +0.269 | 0.004 | yes |
| | **DARL-B: H2 NOT SUPPORTED** | | | | | | |
| cifar_randlabel | DARL-B-tuned | 0.773 | slope-matched | 0.273 | +0.499 | 0.006 | yes |
| cifar_randlabel | DARL-B-tuned | 0.773 | frozen | 0.261 | +0.512 | 0.006 | yes |
| cifar_randlabel | DARL-B-tuned | 0.773 | shuffled | 0.712 | +0.060 | 0.006 | yes |
| | **DARL-B-tuned: H2 SUPPORTED** | | | | | | |

## H5: does LayerNorm shrink DARL's effect? (Tier C, 10 seeds)

effect = DARL − ReLU in last-task accuracy, paired by seed.

| task | DARL arm | effect, no norm | effect, LayerNorm | shrink (no norm − LN) | p | verdict |
|---|---|---|---|---|---|---|
| cifar_randlabel | DARL-B | +0.432 | +0.100 | +0.332 | 0.002 | SUPPORTED |
| cifar_randlabel | DARL-B-tuned | +0.665 | +0.075 | +0.590 | 0.002 | SUPPORTED |
| randlabel_hard | DARL-B | +0.290 | +0.119 | +0.170 | 0.002 | SUPPORTED |
| randlabel_hard | DARL-B-tuned | +0.498 | +0.197 | +0.301 | 0.002 | SUPPORTED |

Full LayerNorm results (last-task accuracy, mean over seeds; dead fraction):

| task | arm | no norm | LayerNorm |
|---|---|---|---|
| cifar_randlabel | ReLU-ReDo | 0.167 (0.00) | 0.714 (0.19) |
| cifar_randlabel | DARL-B | 0.540 (0.00) | 0.542 (0.00) |
| cifar_randlabel | LReLU-0.3 | 0.658 (0.00) | 0.260 (0.00) |
| cifar_randlabel | DARL-B-tuned | 0.773 (0.00) | 0.517 (0.00) |
| cifar_randlabel | ReLU | 0.108 (0.44) | 0.442 (0.08) |
| randlabel_hard | RReLU | 0.451 (0.00) | 0.173 (0.00) |
| randlabel_hard | Inverse | 0.124 (0.46) | 0.157 (0.05) |
| randlabel_hard | ReLU-ReDo | 0.323 (0.00) | 0.414 (0.37) |
| randlabel_hard | DARL-B | 0.403 (0.00) | 0.265 (0.00) |
| randlabel_hard | LReLU-0.3 | 0.493 (0.00) | 0.159 (0.00) |
| randlabel_hard | DARL-N-tuned | 0.605 (0.00) | 0.328 (0.00) |
| randlabel_hard | Shuffle-tuned | 0.551 (0.00) | 0.233 (0.00) |
| randlabel_hard | DARL-B-tuned | 0.611 (0.00) | 0.342 (0.00) |
| randlabel_hard | ReLU | 0.113 (0.80) | 0.145 (0.41) |
