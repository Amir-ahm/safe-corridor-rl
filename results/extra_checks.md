# Extra checks

## 1. How often the learned robots ask to go straight forward

Share of steps where the robot asks for the 'forward' move, before the safety layer acts. Same 200 test episodes as `compare.py`. One value per training run (seeds 0, 1, 2).

| Robot | World | Asks for 'forward' |
|---|---|---|
| Learned + safety layer, penalty 0.05 | 2D | 85.7%, 91.4%, 87.1% |
| Learned + safety layer, penalty 0.05 | 3D | 86.2%, 94.1%, 90.7% |
| Learned + safety layer, penalty 0.5 | 2D | 42.7%, 47.4%, 52.2% |
| Learned + safety layer, penalty 0.5 | 3D | 41.4%, 46.3%, 51.2% |

## 2. The unfiltered forward robot in the 2D emergency test

Scenarios 0-199, as in `demo_emergency.py`. A collision ends the run.

- In the trolley's way, all 200 runs: 1.84 s.
- In the trolley's way, the 95 runs without a collision: 2.57 s.
