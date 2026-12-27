# Silent_Process — Delayed reports

2PC with a standby participant, reports delivered with delays of 0 to 500 ms (seed 1).
Each cell shows the original rule followed by the augmented configuration, both on
the delayed trace. `In order` is the augmented configuration on the undelayed trace
with the same options. `T/O` means the run exceeded the timeout.

Latency bound L = 0.5, reporting slack D = L + ε, timeout 600s per run, one run per configuration, whole-process time and memory (GNU time). arm64, Python 3.11.15. _Generated 2026-12-27_

Verdict check: 9 settings; in 9 at least two runs finished and were compared; 0 disagreement(s), 0 error(s).

| Events | ε | Verdict | Peak retained | Peak live | Time (s) | Mem (MB) | In order: retained / live / time |
|--------|---|---------|---------------|-----------|----------|----------|-----------------------------------|
| 1k | 0 | VIOL → VIOL | 997 → 3 | 997 → 6 | 0.31 → 0.12 | 30.3 → 26.6 | 3 / 5 / 0.13 |
| 1k | 0.5 | SAT → SAT | 2,858 → 18 | 2,858 → 36 | 0.74 → 0.27 | 44.6 → 26.8 | 18 / 30 / 0.27 |
| 1k | 1 | SAT → SAT | 6,170 → 48 | 6,170 → 88 | 1.89 → 0.56 | 66.9 → 27.1 | 48 / 64 / 0.55 |
| 10k | 0 | VIOL → VIOL | 9,997 → 5 | 9,997 → 6 | 22.91 → 0.66 | 79.8 → 39.9 | 5 / 6 / 0.67 |
| 10k | 0.5 | SAT → SAT | 27,622 → 24 | 27,622 → 37 | 103.73 → 2.14 | 209.3 → 40.5 | 24 / 34 / 2.09 |
| 10k | 1 | SAT → SAT | 59,855 → 48 | 59,855 → 96 | 215.21 → 5.00 | 411.5 → 40.7 | 48 / 80 / 4.99 |
| 100k | 0 | T/O → VIOL | T/O → 3 | T/O → 7 | T/O → 6.28 | T/O → 190.4 | 3 / 7 / 6.37 |
| 100k | 0.5 | T/O → SAT | T/O → 18 | T/O → 40 | T/O → 20.60 | T/O → 191.5 | 18 / 34 / 20.65 |
| 100k | 1 | T/O → SAT | T/O → 48 | T/O → 96 | T/O → 51.24 | T/O → 191.8 | 48 / 80 / 51.60 |
