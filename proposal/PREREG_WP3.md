# Pre-registration: WP3, continual RL (written 3 Dec 2026, before any full run)

Setup: `src/darl_study/tier_rl/continual.py`, task `continual`. One DQN plays the five MinAtar games
(breakout, space_invaders, asterix, freeway, seaquest) for 60k steps each, then the same sequence again
(2 cycles, 600k steps, replay ratio 4). No network/optimiser reset; replay buffer emptied and epsilon
restarted at each switch. Segment score = mean return of episodes in the last 20% of the segment.
Arms: ReLU, ReLU-ReDo, LReLU-0.3, DARL-B-tuned. Seeds 0-4 (paired).

Normalised score of a segment: return / (mean over seeds of ReLU's cycle-1 return on that game).
Cycle score = mean of the five normalised segment scores.

1. Plasticity loss exists in this regime if ReLU's cycle-2 score < its cycle-1 score (= 1.0 by
   construction) by >= 10% and cycle-2 < cycle-1 on >= 3 of 5 games. If not, WP3 is reported as
   "regime shows no plasticity loss" and no claim about DARL is made.
2. DARL success: DARL-B-tuned's cycle-2 score >= ReLU_c2 + 0.5 * (1 - ReLU_c2), i.e. it recovers at
   least half of ReLU's loss, and it is higher than ReLU in a paired one-sided test across seeds
   (Wilcoxon, n = 5; note the minimum attainable p is 0.031).
Secondary: same comparison against ReLU-ReDo and LReLU-0.3 (reported, no claim threshold).
