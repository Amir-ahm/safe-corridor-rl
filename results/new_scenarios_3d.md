# Emergency results on new scenarios (MuJoCo (3D) world)

Same robots and trolley as `demo_emergency.py`. The 95% range for time in the trolley's way is a rough interval for the mean (mean ± 1.96 standard errors).

## Scenarios 0-199 (as in demo_emergency.py): 200 runs per robot

| Robot | Reaches goal | Collides | Breaks 0.5 m limit | In the trolley's way (95% range) | Trolley slowed for robot |
|---|---|---|---|---|---|
| Forward + safety layer | 97.0% | 6 (3.0%) | 29 (14.5%) | 2.60 s (2.29 to 2.90) | 0.60 s |
| Avoid (no emergency rule) | 97.0% | 6 (3.0%) | 33 (16.5%) | 1.85 s (1.53 to 2.16) | 0.30 s |
| Avoid + give way, decides 3 s ahead | 97.0% | 6 (3.0%) | 41 (20.5%) | 0.77 s (0.65 to 0.89) | 0.04 s |

Give way (3 s) against avoid (no rule), run by run:
- 0.5 m limit broken by only the give-way robot in 16 runs, by only the plain one in 8 runs (exact sign test, p = 0.1516).
- Collided: only the give-way robot in 4 runs, only the plain one in 4 runs (p = 1.0000).

## Scenarios 1000-1999 (new): 1000 runs per robot

| Robot | Reaches goal | Collides | Breaks 0.5 m limit | In the trolley's way (95% range) | Trolley slowed for robot |
|---|---|---|---|---|---|
| Forward + safety layer | 98.9% | 11 (1.1%) | 121 (12.1%) | 2.43 s (2.29 to 2.56) | 0.57 s |
| Avoid (no emergency rule) | 96.9% | 25 (2.5%) | 167 (16.7%) | 1.89 s (1.74 to 2.03) | 0.34 s |
| Avoid + give way, decides 3 s ahead | 94.2% | 45 (4.5%) | 242 (24.2%) | 0.71 s (0.66 to 0.76) | 0.04 s |

Give way (3 s) against avoid (no rule), run by run:
- 0.5 m limit broken by only the give-way robot in 105 runs, by only the plain one in 30 runs (exact sign test, p < 0.0001).
- Collided: only the give-way robot in 31 runs, only the plain one in 11 runs (p = 0.0029).
