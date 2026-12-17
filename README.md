# safe-corridor-rl

A busy hospital-style corridor simulated in MuJoCo, where a robot has to get past people behind a safety layer that blocks moves predicted to take it within 0.55 m of anyone: a 0.5 m limit plus a 0.05 m margin. The 0.5 m is measured between centres, which leaves 0.2 m between bodies. The limit stands in for a rule a clinician might set for a hospital robot.

A faster 2D version of the same corridor is used to train the learning robots. Every robot is tested in MuJoCo, and the same tests in 2D are at the end.

![The planner giving way to an emergency trolley in MuJoCo](results/scenario15_give_way.gif)

*The hand-written planner (no safety filter) giving way 3 s ahead in scenario 15. It moves to the far wall as the emergency trolley (red block) approaches, stays out of the strip the trolley needs (pink), and reaches its goal without coming within 0.5 m of anyone (closest 0.75 m). It takes 17.8 s here, against 11.1 s without the give-way rule; over all 200 scenarios the average is 14.5 s against 13.8 s. The rings around the robot are the 0.5 m limit (red) and 1.2 m personal space (orange). Over all 200 scenarios, giving way also brings the robot within 0.5 m of people more often: see "Emergencies" and "What the emergency results show".*

## Main results (MuJoCo)
- The safety filter does most of the safety work. For the learning robots, runs breaking the 0.5 m limit fell from 43% without the filter to 9% behind it (penalty 0.05), and collisions from 11% to 0.5%.
- With a small penalty, the learner leans on the filter: it asks to go forward in 86-94% of its moves. A bigger penalty cuts filter use by about 40%, but limit breaks rise to 15%.
- Collision-free isn't the same as out of the way. Behind the filter, a robot that always goes forward spends 2.6 s per run in the emergency trolley's way.
- Giving way earlier clears the trolley's way but brings the robot closer to people. Deciding 3 s ahead cuts the planner's time in the trolley's way from 1.8 s to 0.8 s, and the trolley has to brake for it in 19 runs out of 200 instead of 61. But runs breaking the 0.5 m limit rise from 16.5% to 20.5%. On 1,000 new scenarios the trade-off holds: 1.9 s to 0.7 s in the trolley's way, 16.7% to 24.2% limit breaks, and 2.5% to 4.5% collisions.

## The world
- A 10 m x 3 m corridor, with steps of 0.1 s and a 30 s cut-off.
- The robot starts on the left and has to reach the right end.
- Six people share the corridor:
  - 3 walk towards the robot (grey);
  - 2 walk the same way but slower, so the robot has to overtake them (blue-grey);
  - 1 stands by a wall (white).
- People move with a simplified **social force model** (Helbing and Molnár, 1995). Each person is pulled towards their own walking speed and pushed away from walls, other people and the robot, more by what's in front of them than behind. When someone is right in their way, they also step aside.
- The robot has 7 moves: forward, forward-left, forward-right, slow, stop, step left, step right. It sees the 4 nearest people.
- Scoring:
  - points for progress to the right;
  - a small cost per step;
  - a cost for getting within 1.2 m of anyone (personal space);
  - +10 for reaching the goal;
  - -10 for a collision.

## Two worlds
- MuJoCo (`corridor_env_3d.py`), the main world: the robot is a 30 kg body with limited motor force (at most 1.5 m/s² along each axis), so it can't stop instantly, and the walls are solid. The people (and, in emergencies, the trolley) are moved by the same code as in 2D and have no physical contact; collisions with them are distance checks.
- 2D (`corridor_env.py`): the same corridor, people and scoring, but the robot reaches any speed instantly. It's fast, so the learning robots are trained here.
- Both use the same Gymnasium interface. Robots train in 2D and are tested in both worlds.
- The MuJoCo robot is still simple: a body with mass and a braking limit, with no wheels and no sensor model (it is given people's true positions). So it shows only part of the gap between simulation and a real robot.

## The robots
**Hand-written, no learning (`policies.py`):**
- **forward:** always goes forward and ignores people.
- **cautious:** stops if someone is within 1 m in front of it, otherwise goes forward (used in `demo_3d.py`).
- **avoid:** each step, it tries 49 two-move plans for the next 1.5 s, assuming people keep walking as they are, and picks the one that makes the most progress while keeping its distance. A first version planned only one move ahead and sometimes froze behind the standing person (the "freezing robot" problem). Planning two moves ahead fixed it.

**Trained by trial and error (`train.py`):** PPO from Stable-Baselines3, with a small neural network (two layers of 128), 1 million steps in the 2D world, repeated with 3 random seeds.

**The safety layer (`safety.py`):** before each move, it asks whether the robot could make that move and then brake to a stop, using the MuJoCo robot's braking limit, while staying at least 0.55 m from everyone (the 0.5 m limit plus a 0.05 m margin), assuming they keep walking as they are. If not, it swaps the move for the closest safe one, and if no move is safe, it takes the one that keeps the most distance. During training, the learner pays a penalty each time the filter steps in. Two sizes of penalty were tested: 0.05 and 0.5. The three 0.05 runs were trained before the penalty was written into the result files, so inside their JSON files (`results/training/ppo_shield_c005_seedN.json`) the name is `ppo_shield_seedN` and there is no `override_cost`. All nine JSON files were written at training time by an earlier version of the test code, so some fields are missing, and one (`ppo_shield_c050_seed2.json`) still counts a run that reached the goal but crashed on its last step as reaching it. The two main tables (no trolley) come from `compare.py`, which tests every saved robot again.

## Results in MuJoCo
200 test episodes per robot, kept separate from training. The learning robots were trained in 2D and are tested here in MuJoCo; they show the mean ± standard deviation over 3 training runs. "Reaches goal" counts only runs that reach the goal without a collision, and "Time to goal" is the average over those runs. `compare.py` rebuilds this table and the 2D one (`results/comparison.md`).

| Robot | Reaches goal | Collides | Breaks 0.5 m limit | Time to goal | In personal space | Filter steps in (per episode) |
|---|---|---|---|---|---|---|
| Forward (ignores people) | 79.5% | 20.5% | 83.5% | 9.5 s | 5.0 s | - |
| Forward + safety layer | 99.0% | 1.0% | 8.0% | 10.2 s | 5.7 s | 13.9 |
| Avoid (hand-written planner) | 97.5% | 0.0% | 4.5% | 14.1 s | 4.3 s | - |
| Learned, no safety layer | 88.7% ± 5.5 | 11.3% ± 5.5 | 42.8% ± 8.0 | 11.8 s ± 0.7 | 4.2 s ± 0.2 | - |
| Learned + safety layer, penalty 0.05 | 99.5% ± 0.0 | 0.5% ± 0.0 | 9.3% ± 1.3 | 10.5 s ± 0.2 | 5.5 s ± 0.1 | 12.2 ± 0.3 |
| Learned + safety layer, penalty 0.5 | 99.0% ± 0.9 | 0.3% ± 0.3 | 15.2% ± 2.3 | 14.1 s ± 0.9 | 4.7 s ± 0.4 | 7.1 ± 0.3 |

## What the results show
1. The safety layer does most of the safety work. It cut limit breaks for the learned robot (penalty 0.05) from 43% to 9% of episodes, and collisions from 11% to 0.5% (in 2D, 39% to 5% and 8% to 0.2%).
2. With a small penalty, the learner leans on the filter. It asked to go forward in 86-94% of its moves (`results/extra_checks.md`) and scored about the same as a robot that only goes forward behind the same filter. The learning added little.
3. With a bigger penalty, the learner behaves better by itself, at a price. It asked to go forward in only 41-51% of its moves, needed the filter about 40% less and spent less time in personal space (5.5 s to 4.7 s). But it broke the limit more often (9% to 15%) and took longer (10.5 s to 14.1 s). Neither penalty gave a robot that was both social and safe.
4. No robot reached zero limit breaks. The filter assumes people keep walking as they are, and people can walk into the robot. Its braking model is also simpler than the MuJoCo motors, which brake more gently at low speed: from full speed the robot needs about 0.1 m more to stop than the filter expects, which is more than its 0.05 m margin.
5. The hand-written planner is still the safest (4.5%), but slower than the forward robot behind the filter (14.1 s against 10.2 s).

**Limits of this study:** simulated people, one corridor layout, the robots are given true positions and speeds (the learning robots see the 4 nearest people), and only 3 training runs per setting.

## Emergencies
With `emergencies=True`, a patient is rushed through on a trolley at a random moment, 2-10 s into the episode, from either end.
- **The trolley:** one moving block stands for the trolley and the staff pushing it, 0.7 m wide and 2.5 m long including its rounded ends (a 1.8 m straight part; MuJoCo draws it as a plain box). It moves at 1.8 m/s along the middle of the corridor (within 0.2 m of the centre line), never steers, and only slows down when something is in its lane just ahead.
- **People** hurry to the side as it comes.
- The robot can still be an obstacle when it's standing still. Two new measures:
  - **in the trolley's way:** seconds the robot spends in the strip the trolley needs, 0.7 m either side of its lane and up to 5 m ahead of it;
  - **trolley slowed for robot:** seconds the trolley had to brake because of the robot.
- The safety filter and planner now treat the trolley as an obstacle too. The trained robots don't see it, because they were trained without emergencies.
- **Give-way robots:** the avoiding planner plus a cost for being in the trolley's predicted path. The cost switches on once the trolley is a set number of seconds from reaching the robot, so trying different times tests how early the robot should start giving way.
  - A first version used a fixed behaviour, "step aside and wait". In a short test it cleared the way but pushed the robot into people who were also moving aside, so giving way became a cost inside the planner, which also scores distance to people.
  - **Limitation:** once every plan the planner considers would break the 0.5 m limit, the give-way cost can outweigh the distance cost, so in tight spots it may pick a plan closer to people.

![Scenario 15, 7.6 s in, for three robots in MuJoCo](results/scenario15_frames.png)

*The same moment, 7.6 s into scenario 15, for three robots. Behind the filter, the always-forward robot drives down the middle, in the trolley's way. The planner giving way 3 s ahead has moved to the far wall. Without the rule, the planner is in the trolley's way. `watch_3d.py filtered emergency 15`, `watch_3d.py giveway emergency 15` and `watch_3d.py avoid emergency 15` play this scenario live.*

### Results with emergencies in MuJoCo (200 episodes each)
From `demo_emergency.py`; the same rows are in `results/emergency.md`.

| Robot | Reaches goal | Collides | Hits the trolley | Breaks 0.5 m limit | Time to goal | In the trolley's way | Trolley slowed for robot |
|---|---|---|---|---|---|---|---|
| Forward (ignores people) | 48.0% | 52.0% | 40.5% | 58.5% | 9.5 s | 2.1 s | 0.5 s |
| Forward + safety layer | 97.0% | 3.0% | 1.5% | 14.5% | 10.5 s | 2.6 s | 0.6 s |
| Avoid (no emergency rule) | 97.0% | 3.0% | 0.0% | 16.5% | 13.8 s | 1.8 s | 0.3 s |
| Avoid + give way, decides 1 s ahead | 96.5% | 3.5% | 0.5% | 17.5% | 13.8 s | 1.8 s | 0.3 s |
| Avoid + give way, decides 2 s ahead | 95.5% | 4.0% | 0.5% | 19.0% | 14.2 s | 1.0 s | 0.1 s |
| Avoid + give way, decides 3 s ahead | 97.0% | 3.0% | 0.0% | 20.5% | 14.5 s | 0.8 s | 0.0 s |
| Avoid + give way, decides 4 s ahead | 94.5% | 5.0% | 0.0% | 21.5% | 14.4 s | 0.6 s | 0.0 s |
| Avoid + give way, decides 6 s ahead | 95.0% | 5.0% | 0.0% | 23.0% | 14.7 s | 0.5 s | 0.0 s |
| Learned + safety layer (0.5), trained without emergencies, 3 runs | 94.7% ± 1.3 | 5.0% ± 0.9 | 0.3% ± 0.3 | 34.8% ± 1.0 | 14.2 s ± 0.6 | 0.7 s ± 0.2 | 0.2 s ± 0.1 |

### What the emergency results show
![How early the planner gives way, against time in the trolley's way and limit breaks](results/give_way_tradeoff.png)

*The planner with the give-way rule in MuJoCo, 200 scenarios per point. Deciding earlier cuts its time in the trolley's way, but more runs break the 0.5 m limit. Neighbouring points differ by only a few runs; the check on 1,000 new scenarios below confirms the trade-off at 3 s ahead.*

1. Collision-free isn't the same as out of the way.
   - Behind the safety filter, the forward robot is in the trolley's way for 2.6 s per episode (2.2 s in 2D, where it never collides in these 200 episodes).
   - It isn't stopping: it keeps moving, but down the middle of the corridor, which is the trolley's lane. Robots that keep to one side, like the learned one, are in the way far less (0.7 s).
   - The unfiltered forward robot's 2.1 s isn't comparable: more than half of its runs end early in a crash. In 2D, its 95 crash-free runs were in the way for 2.6 s, but those runs aren't a random sample (`results/extra_checks.md`).
2. Deciding earlier clears the way. Time in the trolley's way falls from 1.8 s with no rule to 1.0 s when the robot decides 2 s ahead, 0.8 s at 3 s and 0.5 s at 6 s, and the trolley has to brake for the robot in fewer runs: 61 of 200 with no rule and 19 of 200 when the robot decides 3 s ahead (scenarios 0-199 in `results/new_scenarios_3d_episodes.csv`).
   - This measure is partly built in, because the give-way cost uses the same strip. The trolley's braking for the robot (0.30 s to 0.04 s per episode, from `results/new_scenarios_3d.md`) is the independent check.
   - Settings above about 4 s act almost the same: the give-way cost only covers the 5 m in front of the trolley over the planner's 1.5 s look-ahead. At 6 s the cost is on as soon as the trolley appears, because the trolley enters less than 6 s from the robot.
3. Giving way earlier has a cost. It puts the robot closer to people, who are also crowding to the sides. Limit breaks rise from 16.5% with no rule to 20.5-23% when the robot decides 3-6 s ahead (from 10% to 14-16% in 2D). The robot also takes up to 1 s longer. So when to decide is a real trade-off.
4. The learned robot, trained without emergencies, breaks the limit in 35% of episodes, more often than any robot except the unfiltered forward one.
5. Emergencies make everything harder. The avoiding robot breaks the limit in 4.5% of normal episodes, but in 16.5% of emergency episodes.

Differences of a few percent are within the noise of 200 episodes; the check below shows the main trade-off is not.

**Limits:**
- The trolley always uses the middle of the corridor, the people model is simple, and the hand-written robots and the safety filter are given the trolley's exact position and speed (the learning robots don't see it).
- The 0.5 m limit counts people only. Close passes to the trolley aren't counted as limit breaks (touching it counts as a collision).
- "Trolley slowed for robot" also counts steps when a person was in the trolley's way at the same time.
- A robot that reaches its goal stops being measured, so a fast robot that finishes before the trolley passes has its time in the way understated.

### Check on 1,000 new scenarios in MuJoCo (`check_new_scenarios.py 3d`)
The give-way settings were chosen while watching scenarios 0-199. So three robots were also run on 1,000 scenarios they had never seen (1000-1999). Re-running scenarios 0-199 gives the same results as the table above.

| Robot | Collides | Breaks 0.5 m limit | In the trolley's way | Trolley slowed for robot |
|---|---|---|---|---|
| Forward + safety layer | 1.1% (11 runs) | 12.1% | 2.4 s | 0.57 s (604 runs) |
| Avoid (no emergency rule) | 2.5% | 16.7% | 1.9 s | 0.34 s (345 runs) |
| Avoid + give way, decides 3 s ahead | 4.5% | 24.2% | 0.7 s | 0.04 s (107 runs) |

- In brackets in the last column: the number of runs, out of 1,000, in which the trolley braked for the robot at least once.
- The trade-off holds, and is larger than on scenarios 0-199. Giving way 3 s ahead cuts time in the trolley's way from 1.9 s to 0.7 s. But the robot breaks the 0.5 m limit more often (24.2% vs 16.7%) and collides more (4.5% vs 2.5%).
- Run by run (every robot faces the same scenarios): the limit was broken by only the give-way robot in 105 runs and by only the plain one in 30 (exact sign test, p < 0.0001). For collisions it was 31 vs 11 (p = 0.0029). On scenarios 0-199 the splits were 16 vs 8 (p = 0.15) and 4 vs 4, so this check is what shows the cost clearly.
- The safety filter isn't a guarantee. The forward robot behind it collided in 11 of the 1,000 new runs.
- Collisions here are with people or the trolley; contact with the walls isn't counted.

Full table with 95% ranges: `results/new_scenarios_3d.md`. One row per run: `results/new_scenarios_3d_episodes.csv`.

## The same tests in 2D
The 2D world is where the learning robots were trained. `compare.py`, `demo_emergency.py` and `check_new_scenarios.py` give these numbers.

| Robot | Reaches goal | Collides | Breaks 0.5 m limit | Time to goal | In personal space | Filter steps in (per episode) |
|---|---|---|---|---|---|---|
| Forward (ignores people) | 78.0% | 22.0% | 82.0% | 9.1 s | 4.9 s | - |
| Forward + safety layer | 100.0% | 0.0% | 4.5% | 9.6 s | 5.7 s | 12.0 |
| Avoid (hand-written planner) | 98.5% | 0.0% | 1.5% | 13.2 s | 4.0 s | - |
| Learned, no safety layer | 92.2% ± 3.6 | 7.8% ± 3.6 | 39.2% ± 9.6 | 10.5 s ± 0.3 | 3.9 s ± 0.3 | - |
| Learned + safety layer, penalty 0.05 | 99.8% ± 0.3 | 0.2% ± 0.3 | 5.2% ± 1.5 | 9.9 s ± 0.1 | 5.2 s ± 0.1 | 9.5 ± 0.6 |
| Learned + safety layer, penalty 0.5 | 97.8% ± 0.3 | 2.2% ± 0.3 | 14.2% ± 0.8 | 11.1 s ± 0.1 | 3.7 s ± 0.1 | 5.6 ± 0.5 |

With emergencies, in 2D (200 episodes each):

| Robot | Reaches goal | Collides | Hits the trolley | Breaks 0.5 m limit | Time to goal | In the trolley's way | Trolley slowed for robot |
|---|---|---|---|---|---|---|---|
| Forward (ignores people) | 47.5% | 52.5% | 39.0% | 61.5% | 9.1 s | 1.8 s | 0.4 s |
| Forward + safety layer | 100.0% | 0.0% | 0.0% | 10.0% | 9.9 s | 2.2 s | 0.4 s |
| Avoid (no emergency rule) | 98.5% | 1.5% | 0.0% | 10.0% | 13.1 s | 1.7 s | 0.2 s |
| Avoid + give way, decides 1 s ahead | 98.0% | 2.0% | 0.5% | 11.5% | 13.2 s | 1.6 s | 0.2 s |
| Avoid + give way, decides 2 s ahead | 97.5% | 2.0% | 0.5% | 12.5% | 13.5 s | 1.0 s | 0.0 s |
| Avoid + give way, decides 3 s ahead | 95.5% | 4.0% | 0.5% | 15.5% | 13.7 s | 0.6 s | 0.0 s |
| Avoid + give way, decides 4 s ahead | 95.5% | 4.0% | 0.5% | 16.0% | 13.8 s | 0.5 s | 0.0 s |
| Avoid + give way, decides 6 s ahead | 94.5% | 4.5% | 0.5% | 14.0% | 14.0 s | 0.4 s | 0.0 s |
| Learned + safety layer (0.5), trained without emergencies, 3 runs | 97.5% ± 1.8 | 2.5% ± 1.8 | 0.0% ± 0.0 | 28.0% ± 1.0 | 11.5 s ± 0.2 | 0.5 s ± 0.2 | 0.1 s ± 0.0 |

The check on 1,000 new scenarios in 2D (`check_new_scenarios.py`):

| Robot | Collides | Breaks 0.5 m limit | In the trolley's way |
|---|---|---|---|
| Forward + safety layer | 0.2% (2 runs) | 12.1% | 2.0 s |
| Avoid (no emergency rule) | 1.7% | 10.7% | 1.8 s |
| Avoid + give way, decides 3 s ahead | 3.6% | 17.6% | 0.6 s |

- The same trade-off: giving way 3 s ahead cuts time in the trolley's way from 1.8 s to 0.6 s, and the trolley's braking for the robot from 0.27 s to 0.02 s per run. But the robot breaks the 0.5 m limit more often (17.6% vs 10.7%) and collides more (3.6% vs 1.7%).
- Run by run: the limit was broken by only the give-way robot in 88 runs and by only the plain one in 19 (p < 0.0001). For collisions it was 25 vs 6 (p = 0.0009). On scenarios 0-199 the splits were 13 vs 2 (p = 0.007) and 5 vs 0 (p = 0.06).

Full table with 95% ranges: `results/new_scenarios.md`. One row per run: `results/new_scenarios_episodes.csv`.

## Run
Tested with Python 3.14 on Windows 11. In PowerShell, from this folder:
```
python -m venv .venv                                         # first time only
.\.venv\Scripts\python.exe -m pip install -r requirements.txt  # first time only
.\.venv\Scripts\python.exe watch_3d.py shielded   # watch a trained robot + safety layer live in MuJoCo (penalty 0.5, seed 0)
.\.venv\Scripts\python.exe watch_3d.py learned    # trained robot, no safety layer
.\.venv\Scripts\python.exe watch_3d.py avoid      # the hand-written planner
.\.venv\Scripts\python.exe watch_3d.py giveway emergency   # the give-way robot with an emergency trolley
.\.venv\Scripts\python.exe compare.py        # test the robots in the main tables in both worlds and rebuild results/comparison.md
.\.venv\Scripts\python.exe demo_emergency.py      # emergencies: test the robots in the emergency tables in both worlds, plus videos (about 15 minutes)
.\.venv\Scripts\python.exe check_new_scenarios.py 3d   # the check on 1,000 new scenarios in MuJoCo (about 5 minutes)
.\.venv\Scripts\python.exe check_new_scenarios.py      # the same check in 2D (a few minutes)
.\.venv\Scripts\python.exe check_extra.py         # how often learners ask to go forward, and the forward robot's crash-free runs
.\.venv\Scripts\python.exe make_figures.py       # the video, frames and chart in this README (under a minute)
.\.venv\Scripts\python.exe demo_3d.py        # 2D vs MuJoCo for the hand-written robots, plus a MuJoCo video
.\.venv\Scripts\python.exe demo_2d.py        # 2D only: hand-written robots, plus a video
.\.venv\Scripts\python.exe train_all.py      # train the learning robots in 2D, nine runs at once (each took 9 to 14 minutes here); the nine trained robots are already in models/ and are skipped
```
On Linux or macOS, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

## Licence
MIT (see `LICENSE`).
