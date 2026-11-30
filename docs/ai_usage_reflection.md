# AI Usage and Reflection

## Tool Used

We used Codex to assist us with most of the changes we made from the project template.

## How Codex Helped

Codex helped us write and revise the Connect Four game code, the opponent agents, and the Q-learning training loop. We also used it to run the experiments, summarize the results, and put together the report and slides. One change we made with Codex was to test the learner against the same three opponents at different points in training. That gave us a way to see how its win rate changed as it played more games. We also had Codex generate the learning-curve graph from our experiment CSV from our checkpoint CSV. It averaged the win rates across all 27 runs at each checkpoint so we could see how the learner improved against each opponent during training.

## What We Independently Verified or Modified

Tyler Massoni checked the tactical matchup by comparing the experiment CSV with the results report and slides. The learner won 907 out of 5,400 games, which works out to 16.8% when rounded to one decimal place. That matched the win rate in both places.

Andy ran the project’s unit tests in Codespaces, and all 10 passed. The tests checked things like whether pieces fall into the lowest open spot, whether the game rejects moves in full columns, and whether it detects four in a row.