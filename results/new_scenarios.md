# Emergency results on new scenarios (2D world)

Same robots and trolley as `demo_emergency.py`. The 95% range for time in the trolley's way is a rough interval for the mean (mean ± 1.96 standard errors).

## Scenarios 0-199 (as in demo_emergency.py): 200 runs per robot

| Robot | Reaches goal | Collides | Breaks 0.5 m limit | In the trolley's way (95% range) | Trolley slowed for robot |
|---|---|---|---|---|---|
| Forward + safety layer | 100.0% | 0 (0.0%) | 20 (10.0%) | 2.24 s (1.95 to 2.53) | 0.40 s |
| Avoid (no emergency rule) | 98.5% | 3 (1.5%) | 20 (10.0%) | 1.72 s (1.43 to 2.01) | 0.24 s |
| Avoid + give way, decides 3 s ahead | 95.5% | 8 (4.0%) | 31 (15.5%) | 0.59 s (0.49 to 0.70) | 0.02 s |

Give way (3 s) against avoid (no rule), run by run:
- 0.5 m limit broken by only the give-way robot in 13 runs, by only the plain one in 2 runs (exact sign test, p = 0.0074).
- Collided: only the give-way robot in 5 runs, only the plain one in 0 runs (p = 0.0625).

## Scenarios 1000-1999 (new): 1000 runs per robot

| Robot | Reaches goal | Collides | Breaks 0.5 m limit | In the trolley's way (95% range) | Trolley slowed for robot |
|---|---|---|---|---|---|
| Forward + safety layer | 99.8% | 2 (0.2%) | 121 (12.1%) | 2.03 s (1.90 to 2.15) | 0.35 s |
| Avoid (no emergency rule) | 97.4% | 17 (1.7%) | 107 (10.7%) | 1.78 s (1.65 to 1.92) | 0.27 s |
| Avoid + give way, decides 3 s ahead | 95.0% | 36 (3.6%) | 176 (17.6%) | 0.59 s (0.54 to 0.64) | 0.02 s |

Give way (3 s) against avoid (no rule), run by run:
- 0.5 m limit broken by only the give-way robot in 88 runs, by only the plain one in 19 runs (exact sign test, p < 0.0001).
- Collided: only the give-way robot in 25 runs, only the plain one in 6 runs (p = 0.0009).
