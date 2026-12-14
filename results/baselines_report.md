# Baseline extension report (B1-B3)

Criteria: proposal/PREREG_BASELINES.md (written before the runs).

Hyperparameters selected on held-out seeds 100-102: `{  "ReLU-SnP": {   "snp": [    0.7,    0.1   ]  },  "ReLU-L2Init": {   "l2init": 0.001  },  "ReLU-ReDo-tuned": {   "redo_tuned": [    0.1,    100   ]  } }`
(CBP rate 3e-3, selected earlier with the same rule.)

Reproducibility check (modified code vs stored runs): EXACT MATCH ReLU s0: 0.1071/0.1071, ReLU s1: 0.1070/0.1070, DARL-B-tuned s0: 0.7697/0.7697, DARL-B-tuned s1: 0.7704/0.7704

## B1: tuned baselines (width 256), last_acc, reference DARL-B-tuned

#### randlabel_hard

| arm | n | last_acc mean [95% CI] | Δ vs DARL-B-tuned | p (Holm) |
|---|---|---|---|---|
| DARL-B-tuned | 10 | 0.611 [0.604, 0.618] | – |  |
| ReLU | 10 | 0.113 [0.108, 0.125] | -0.498 | 0.0137 |
| ReLU-CBP-tuned | 10 | 0.618 [0.611, 0.628] | +0.007 | 0.375 |
| ReLU-ReDo-tuned | 10 | 0.710 [0.686, 0.735] | +0.099 | 0.0137 |
| ReLU-SnP | 10 | 0.424 [0.398, 0.454] | -0.187 | 0.0137 |
| ReLU-L2Init | 10 | 0.434 [0.423, 0.444] | -0.178 | 0.0137 |
| CReLU | 10 | 0.999 [0.999, 0.999] | +0.388 | 0.0137 |
| ReLU-SnP-ext | 10 | 0.640 [0.631, 0.648] | +0.029 | 0.0137 |

#### cifar_randlabel

| arm | n | last_acc mean [95% CI] | Δ vs DARL-B-tuned | p (Holm) |
|---|---|---|---|---|
| DARL-B-tuned | 10 | 0.773 [0.768, 0.777] | – |  |
| ReLU | 10 | 0.108 [0.107, 0.108] | -0.665 | 0.0137 |
| ReLU-CBP-tuned | 10 | 0.111 [0.109, 0.113] | -0.662 | 0.0137 |
| ReLU-ReDo-tuned | 10 | 0.500 [0.466, 0.535] | -0.272 | 0.0137 |
| ReLU-SnP | 10 | 0.410 [0.393, 0.427] | -0.362 | 0.0137 |
| ReLU-L2Init | 10 | 0.108 [0.107, 0.109] | -0.665 | 0.0137 |
| CReLU | 10 | 0.576 [0.564, 0.587] | -0.197 | 0.0137 |
| ReLU-SnP-ext | 10 | 0.630 [0.619, 0.643] | -0.143 | 0.0137 |

- DARL-B-tuned vs ReLU-CBP-tuned: NOT significantly better on both tasks
- DARL-B-tuned vs ReLU-ReDo-tuned: NOT significantly better on both tasks
- DARL-B-tuned vs ReLU-SnP-ext: NOT significantly better on both tasks
- DARL-B-tuned vs ReLU-L2Init: significantly better on both tasks
- DARL-B-tuned vs CReLU: NOT significantly better on both tasks

**B1 criterion: NOT MET**

## B2: width 1024

#### randlabel_hard

| arm | n | last_acc mean [95% CI] | Δ vs DARL-B-tuned | p (Holm) |
|---|---|---|---|---|
| DARL-B-tuned | 10 | 0.886 [0.880, 0.891] | – |  |
| ReLU | 10 | 0.108 [0.107, 0.108] | -0.778 | 0.0176 |
| LReLU-0.3 | 10 | 0.635 [0.628, 0.642] | -0.251 | 0.0176 |
| ReLU-ReDo | 10 | 0.586 [0.497, 0.672] | -0.300 | 0.0176 |
| ReLU-CBP-tuned | 10 | 0.156 [0.135, 0.179] | -0.730 | 0.0176 |
| ReLU-ReDo-tuned | 10 | 0.108 [0.107, 0.109] | -0.778 | 0.0176 |
| ReLU-SnP | 10 | 0.613 [0.578, 0.647] | -0.273 | 0.0176 |
| ReLU-L2Init | 10 | 0.209 [0.186, 0.229] | -0.677 | 0.0176 |
| CReLU | 10 | 0.760 [0.680, 0.828] | -0.126 | 0.0176 |
| ReLU-SnP-ext | 10 | 0.729 [0.715, 0.741] | -0.157 | 0.0176 |

#### cifar_randlabel

| arm | n | last_acc mean [95% CI] | Δ vs DARL-B-tuned | p (Holm) |
|---|---|---|---|---|
| DARL-B-tuned | 10 | 0.745 [0.735, 0.752] | – |  |
| ReLU | 10 | 0.108 [0.107, 0.108] | -0.637 | 0.0176 |
| LReLU-0.3 | 10 | 0.492 [0.482, 0.503] | -0.253 | 0.0176 |
| ReLU-ReDo | 10 | 0.164 [0.155, 0.173] | -0.580 | 0.0176 |
| ReLU-CBP-tuned | 10 | 0.104 [0.102, 0.106] | -0.641 | 0.0176 |
| ReLU-ReDo-tuned | 10 | 0.138 [0.117, 0.166] | -0.606 | 0.0176 |
| ReLU-SnP | 10 | 0.109 [0.108, 0.110] | -0.636 | 0.0176 |
| ReLU-L2Init | 10 | 0.106 [0.104, 0.108] | -0.638 | 0.0176 |
| CReLU | 10 | 0.347 [0.317, 0.378] | -0.398 | 0.0176 |
| ReLU-SnP-ext | 10 | 0.146 [0.134, 0.158] | -0.599 | 0.0176 |

(i) ReLU plasticity_drop: randlabel_hard 0.608, cifar_randlabel 0.134 -> loss persists
(ii) DARL-B-tuned significantly better than all: yes

**B2 criterion: MET**

## B4: baselines re-tuned at width 1024, reference DARL-B-tuned (not re-tuned)

Selected on seeds 100-102: `{  "ReLU-ReDo-tuned-w": {   "redo_tuned": [    0.2,    625   ],   "width": 1024  },  "ReLU-SnP-w": {   "snp": [    0.7,    1.0   ],   "width": 1024  },  "ReLU-L2Init-w": {   "l2init": 0.0001,   "width": 1024  },  "ReLU-CBP-w": {   "cbp_rate": 0.0001,   "width": 1024  } }`

#### randlabel_hard

| arm | n | last_acc mean [95% CI] | Δ vs DARL-B-tuned | p (Holm) |
|---|---|---|---|---|
| DARL-B-tuned | 10 | 0.886 [0.880, 0.891] | – |  |
| ReLU-ReDo-tuned-w | 10 | 0.746 [0.685, 0.807] | -0.139 | 0.00781 |
| ReLU-SnP-w | 10 | 0.907 [0.904, 0.911] | +0.021 | 0.00781 |
| ReLU-L2Init-w | 10 | 0.466 [0.430, 0.498] | -0.420 | 0.00781 |
| ReLU-CBP-w | 10 | 0.204 [0.172, 0.242] | -0.682 | 0.00781 |

#### cifar_randlabel

| arm | n | last_acc mean [95% CI] | Δ vs DARL-B-tuned | p (Holm) |
|---|---|---|---|---|
| DARL-B-tuned | 10 | 0.745 [0.735, 0.752] | – |  |
| ReLU-ReDo-tuned-w | 10 | 0.253 [0.247, 0.261] | -0.491 | 0.00781 |
| ReLU-SnP-w | 10 | 0.108 [0.107, 0.108] | -0.637 | 0.00781 |
| ReLU-L2Init-w | 10 | 0.107 [0.106, 0.108] | -0.637 | 0.00781 |
| ReLU-CBP-w | 10 | 0.107 [0.106, 0.108] | -0.637 | 0.00781 |

- DARL-B-tuned vs ReLU-ReDo-tuned-w: significantly better on both tasks
- DARL-B-tuned vs ReLU-SnP-w: NOT significantly better on both tasks (width claim withdrawn for this baseline)
- DARL-B-tuned vs ReLU-L2Init-w: significantly better on both tasks
- DARL-B-tuned vs ReLU-CBP-w: significantly better on both tasks

**B4 criterion: NOT MET (ReLU-SnP-w)**

## B3: Tier B CNN (CIFAR-10), test accuracy, reference ReLU

#### plain

| arm | n | test_acc mean [95% CI] | Δ vs ReLU | p (Holm) |
|---|---|---|---|---|
| ReLU | 10 | 0.860 [0.859, 0.861] | – |  |
| LReLU-0.01 | 10 | 0.860 [0.859, 0.862] | +0.000 | 1 |
| PReLU | 10 | 0.880 [0.880, 0.881] | +0.020 | 0.053 |
| ReLU-ReDo | 10 | 0.860 [0.859, 0.861] | +0.000 | 1 |
| DARL-B | 10 | 0.861 [0.860, 0.863] | +0.001 | 0.63 |
| DARL-B-tuned | 10 | 0.861 [0.860, 0.862] | +0.001 | 0.63 |
| GELU | 5 | 0.876 [0.874, 0.877] | +0.016 | 0.5 |
| RReLU | 5 | 0.880 [0.878, 0.881] | +0.020 | 0.5 |
| Shuffle | 5 | 0.860 [0.858, 0.862] | -0.000 | 1 |
| Random-iid | 5 | 0.869 [0.867, 0.871] | +0.009 | 0.5 |

#### bn

| arm | n | test_acc mean [95% CI] | Δ vs ReLU | p (Holm) |
|---|---|---|---|---|
| ReLU | 5 | 0.889 [0.887, 0.891] | – |  |
| LReLU-0.01 | 5 | 0.891 [0.890, 0.891] | +0.001 | 0.938 |
| PReLU | 5 | 0.889 [0.888, 0.890] | -0.000 | 1 |
| DARL-B-tuned | 5 | 0.889 [0.888, 0.891] | -0.000 | 1 |

Dead fraction (plain):

#### plain

| arm | n | dead_frac mean [95% CI] | Δ vs ReLU | p (Holm) |
|---|---|---|---|---|
| ReLU | 10 | 0.000 [0.000, 0.000] | – |  |
| LReLU-0.01 | 10 | 0.000 [0.000, 0.000] | +0.000 | 1 |
| PReLU | 10 | 0.000 [0.000, 0.000] | +0.000 | 1 |
| ReLU-ReDo | 10 | 0.000 [0.000, 0.000] | +0.000 | 1 |
| DARL-B | 10 | 0.000 [0.000, 0.000] | +0.000 | 1 |
| DARL-B-tuned | 10 | 0.000 [0.000, 0.000] | +0.000 | 1 |
