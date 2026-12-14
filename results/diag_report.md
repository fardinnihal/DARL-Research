# Step-1 diagnosis report

Criteria: proposal/PREREG_DIAG.md (written before the runs).

Runs per arm: {'ReLU': 2, 'DARL-B-tuned': 2, 'LReLU-0.3': 2, 'ReLU-ReDo-tuned': 2, 'ReLU-CBP-tuned': 2, 'ReLU-SnP': 2, 'ReLU-L2Init': 2}

## Early (tasks 10-50) vs late (tasks 360-400), mean over seeds

| arm | param norm | srank/width | max frac slope>0.3 | mean grad norm |
|---|---|---|---|---|
| ReLU | 49.8 -> 77.9 | 0.538 -> 0.237 | 0 -> 0 | 0.0655 -> 0 |
| DARL-B-tuned | 49.7 -> 144 | 0.854 -> 0.867 | 0.1 -> 0.00781 | 0.0038 -> 0.0079 |
| LReLU-0.3 | 42.9 -> 96.5 | 0.911 -> 0.908 | 0 -> 0 | 0.00104 -> 0.0013 |
| ReLU-ReDo-tuned | 30.2 -> 34.4 | 0.871 -> 0.891 | 0 -> 0 | 0.0469 -> 0.0793 |
| ReLU-CBP-tuned | 37.8 -> 40.4 | 0.786 -> 0.794 | 0 -> 0 | 0.0773 -> 0.454 |
| ReLU-SnP | 18.6 -> 16.9 | 0.589 -> 0.534 | 0 -> 0 | 0.000418 -> 0.000408 |
| ReLU-L2Init | 35.2 -> 35.6 | 0.701 -> 0.675 | 0 -> 0 | 0.00146 -> 0.00148 |

## Mechanisms

- M1: MET (rho -0.85) {"growth": {"ReLU": 1.5653804281964934, "DARL-B-tuned": 2.9065688881041503, "LReLU-0.3": 2.2491687758503147, "ReLU-ReDo-tuned": 1.1394784756770517, "ReLU-CBP-tuned": 1.0675275994692348, "ReLU-SnP": 0.9099523776738728, "ReLU-L2Init": 1.0128433697619683}}
- M2: not met (rho -0.21) {"fall": {"ReLU": 0.3007812500000001, "DARL-B-tuned": -0.012968749999999973, "LReLU-0.3": 0.0034374999999999822, "ReLU-ReDo-tuned": -0.020312499999999956, "ReLU-CBP-tuned": -0.008437500000000098, "ReLU-SnP": 0.05546875000000007, "ReLU-L2Init": 0.026093749999999916}}
- M3: not met (rho +0.62) {"early": 0.1, "late": 0.0078125}
- M4: not met (rho -0.40) {"fall": {"ReLU": 0.06545414057036394, "DARL-B-tuned": -0.004101214880356565, "LReLU-0.3": -0.00025339719606563425, "ReLU-ReDo-tuned": -0.03238033042580356, "ReLU-CBP-tuned": -0.37702728855513606, "ReLU-SnP": 1.0774795518955196e-05, "ReLU-L2Init": -2.3747993400320515e-05}}

**Step-2 variant: V-b** (deciding mechanism: M1)
