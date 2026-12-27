# Silent_Process — Slow process

A case-study trace with an added process that has one local event after every `k`
events of the other processes. Each cell shows the original rule followed by the
augmented configuration. The limit, a process that never reports, is the standby
scenario in [results.md](results.md).

Traces of 10k events, ε = 0.5, reporting slack D = 0.5, one run per configuration. arm64, Python 3.11.15. _Generated 2026-12-27_

Verdict check: 6 settings; in 6 both runs finished and were compared; 0 disagreement(s), 0 error(s).

| Case | k | Verdict | Peak retained | Nodes created | Time (s) | Mem (MB) |
|------|---|---------|---------------|---------------|----------|----------|
| uav | 10 | SAT → SAT | 63 → 6 | 12,820 → 12,820 | 1.65 → 1.54 | 50.8 → 50.5 |
| uav | 100 | SAT → SAT | 103 → 6 | 10,271 → 10,271 | 1.57 → 1.39 | 48.4 → 48.6 |
| uav | 1,000 | SAT → SAT | 1,003 → 4 | 10,017 → 10,017 | 2.67 → 1.29 | 52.5 → 47.7 |
| 2pc | 10 | SAT → SAT | 93 → 32 | 41,705 → 41,705 | 3.4 → 3.5 | 44.5 → 44.5 |
| 2pc | 100 | SAT → SAT | 319 → 32 | 29,025 → 29,025 | 2.84 → 2.26 | 44.3 → 42.4 |
| 2pc | 1,000 | SAT → SAT | 2,802 → 24 | 27,748 → 27,748 | 7.15 → 2.05 | 61.4 → 42.3 |
