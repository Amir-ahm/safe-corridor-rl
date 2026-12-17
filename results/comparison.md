| Robot | World | Reaches goal | Collides | Breaks 0.5 m limit | Time to goal | In personal space | Filter steps in (per episode) |
|---|---|---|---|---|---|---|---|
| Forward (ignores people) | 2D | 78.0% | 22.0% | 82.0% | 9.1 s | 4.9 s | - |
| Forward (ignores people) | 3D | 79.5% | 20.5% | 83.5% | 9.5 s | 5.0 s | - |
| Forward + safety layer | 2D | 100.0% | 0.0% | 4.5% | 9.6 s | 5.7 s | 12.0 |
| Forward + safety layer | 3D | 99.0% | 1.0% | 8.0% | 10.2 s | 5.7 s | 13.9 |
| Avoid (hand-written planner) | 2D | 98.5% | 0.0% | 1.5% | 13.2 s | 4.0 s | - |
| Avoid (hand-written planner) | 3D | 97.5% | 0.0% | 4.5% | 14.1 s | 4.3 s | - |
| Learned, no safety layer, 3 runs | 2D | 92.2% ± 3.6 | 7.8% ± 3.6 | 39.2% ± 9.6 | 10.5 s ± 0.3 | 3.9 s ± 0.3 | - |
| Learned, no safety layer, 3 runs | 3D | 88.7% ± 5.5 | 11.3% ± 5.5 | 42.8% ± 8.0 | 11.8 s ± 0.7 | 4.2 s ± 0.2 | - |
| Learned + safety layer, penalty 0.05, 3 runs | 2D | 99.8% ± 0.3 | 0.2% ± 0.3 | 5.2% ± 1.5 | 9.9 s ± 0.1 | 5.2 s ± 0.1 | 9.5 ± 0.6 |
| Learned + safety layer, penalty 0.05, 3 runs | 3D | 99.5% ± 0.0 | 0.5% ± 0.0 | 9.3% ± 1.3 | 10.5 s ± 0.2 | 5.5 s ± 0.1 | 12.2 ± 0.3 |
| Learned + safety layer, penalty 0.5, 3 runs | 2D | 97.8% ± 0.3 | 2.2% ± 0.3 | 14.2% ± 0.8 | 11.1 s ± 0.1 | 3.7 s ± 0.1 | 5.6 ± 0.5 |
| Learned + safety layer, penalty 0.5, 3 runs | 3D | 99.0% ± 0.9 | 0.3% ± 0.3 | 15.2% ± 2.3 | 14.1 s ± 0.9 | 4.7 s ± 0.4 | 7.1 ± 0.3 |
