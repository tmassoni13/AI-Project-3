# Connect Four Results Report

We wanted to see how much a Q-learning agent could improve by playing Connect Four against itself. After 50,000 training games, it won 71.8% of its games against the random agent and 16.8% against the tactical agent. It won only 3 out of 5,400 games against depth-2 alpha-beta.

## How We Ran the Experiment

We trained 27 Q-learning models on a standard 6 × 7 Connect Four board. We tested three learning rates (`0.05`, `0.10`, and `0.20`) and three schedules for lowering epsilon (`25%`, `60%`, and `100%` of training). We ran each combination with three seeds (`7`, `21`, and `42`). Epsilon started at `1.00` and dropped to `0.05`. We kept the discount factor at `0.95` for every run.

We tested each model before training and after 10,000, 25,000, and 50,000 self-play games. At each checkpoint, it played 200 games against each of the three opponents, going first in half of them. During these games, the learner picked moves with the highest Q-value and broke ties randomly. Before training, every move had a Q-value of zero, so it picked randomly among the legal moves.

## How Did the Learner Do Against Each Opponent?

| Opponent | Before training | After 50,000 games | Final win rate going first | Final win rate going second | Final wins / draws / losses |
|---|---:|---:|---:|---:|---:|
| Random | 51.8% | 71.8% | 83.1% | 60.4% | 3,876 / 14 / 1,510 |
| Tactical | 3.3% | 16.8% | 26.9% | 6.7% | 907 / 7 / 4,486 |
| Alpha-beta (depth 2) | 0.00% | 0.06% | 0.11% | 0.00% | 3 / 1 / 5,396 |

The table combines all 27 models. Each opponent played 5,400 games at the final checkpoint, for a total of 16,200 games. The learner won more often when it went first against all three opponents. Against the tactical agent, it won about one in four games going first and about one in fifteen going second.

## Did It Keep Getting Better During Training?

| Self-play games completed | Random | Tactical | Alpha-beta (depth 2) |
|---:|---:|---:|---:|
| 0 | 51.8% | 3.3% | 0.00% |
| 10,000 | 66.2% | 13.0% | 0.00% |
| 25,000 | 71.9% | 18.9% | 0.04% |
| 50,000 | 71.8% | 16.8% | 0.06% |

Most of the improvement we measured against the random agent happened by 25,000 games. The win rate against the tactical agent peaked at 18.9% at that checkpoint and dropped to 16.8% by the end. The learner rarely beat alpha-beta at any checkpoint.

## Which Settings Worked Best?

| Learning rate | Epsilon decay fraction | Random | Tactical | Alpha-beta (depth 2) | Average Q-table entries |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 25% | 72.7% | 17.5% | 0.00% | 391,171 |
| 0.05 | 60% | 70.5% | 15.8% | 0.00% | 501,627 |
| 0.05 | 100% | 73.0% | 18.7% | 0.17% | 606,540 |
| 0.10 | 25% | 74.0% | 24.5% | 0.00% | 396,265 |
| 0.10 | 60% | 67.2% | 16.0% | 0.00% | 533,761 |
| 0.10 | 100% | 75.0% | 20.2% | 0.00% | 619,727 |
| 0.20 | 25% | 66.3% | 7.3% | 0.17% | 446,849 |
| 0.20 | 60% | 72.5% | 15.7% | 0.00% | 550,901 |
| 0.20 | 100% | 74.8% | 15.5% | 0.17% | 636,023 |

Each row averages the final results from three seeds. A learning rate of `0.10` gave the best average win rate against both the random and tactical agents, but the best decay schedule depended on the opponent. The learner did best against the random agent when epsilon dropped over all 50,000 games. It did best against the tactical agent when epsilon reached its minimum after the first 12,500 games. Even that tactical setting ranged from 18.5% to 29.0% across the three seeds.

We expected slower decay to help against stronger opponents. It did give us larger Q-tables at every learning rate we tested, but the best tactical result came from the shortest decay schedule.

## Why Did the Learner Miss an Easy Block?

We replayed 200 games against the tactical agent using one model with a learning rate of `0.10`, a decay fraction of `60%`, and seed `7`. There were 154 turns where the learner had no immediate win and exactly one move that could block an immediate loss. It missed the block on 128 of those turns.

In one game, the learner played column 1 when column 7 would have stopped the opponent from getting four in a row vertically. Both moves had a Q-value of zero. Since the learner broke ties randomly, it could pick column 1 even with an immediate threat on the board.

## Conclusion and Limitations

Self-play helped the learner beat random play more often and gave it some improvement against tactical play. Depth-2 alpha-beta still won almost every game. The missed block was one example of how the learner could make an obvious mistake when its Q-values did not give it a reason to choose the safer move.

We tested three seeds per setting, used one search depth, and looked at missed blocks for one model. If we continued the project, we would test the same learner with and without a simple check for immediate wins and blocks, using fresh evaluation seeds.