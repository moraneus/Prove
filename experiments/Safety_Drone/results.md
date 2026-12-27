# Safety_Drone — Sweep Results

**Property**: `relative_confirmed -> (TRUE S velocity_sent)`

**Sweep**: 15 explicit runs over trace sizes {1k, 10k, 100k} × ε ∈ {0.0, 0.5, 1.0, 5.0, inf}
**Timeout**: 1000s per run (TIMEOUT entries indicate the run was killed)

| Exp | Trace | ε | Verdict | Nodes | Removed | MaxSum | Events | Time (s) | Mem (MB) | CPU |
|-----|-------|---|---------|-------|---------|--------|--------|----------|----------|-----|
| drone | 1k | 0.0 | SAT | 41 | 950 | 1 | 990 | 0.20 | 27.0 | 94% |
| drone | 1k | 0.5 | SAT | 41 | 950 | 1 | 990 | 0.18 | 27.0 | 98% |
| drone | 1k | 1.0 | SAT | 41 | 950 | 1 | 990 | 0.19 | 26.9 | 98% |
| drone | 1k | 5.0 | SAT | 41 | 950 | 1 | 990 | 0.18 | 26.9 | 98% |
| drone | 1k | inf | SAT | 41 | 950 | 1 | 990 | 0.19 | 26.9 | 97% |
| drone | 10k | 0.0 | SAT | 40 | 9951 | 1 | 9990 | 1.34 | 44.3 | 99% |
| drone | 10k | 0.5 | SAT | 40 | 9951 | 1 | 9990 | 1.32 | 44.3 | 99% |
| drone | 10k | 1.0 | SAT | 40 | 9951 | 1 | 9990 | 1.38 | 44.2 | 98% |
| drone | 10k | 5.0 | SAT | 40 | 9951 | 1 | 9990 | 1.37 | 44.3 | 99% |
| drone | 10k | inf | SAT | 40 | 9951 | 1 | 9990 | 1.32 | 44.2 | 99% |
| drone | 100k | 0.0 | SAT | 44 | 99947 | 1 | 99990 | 12.92 | 238.0 | 99% |
| drone | 100k | 0.5 | SAT | 44 | 99947 | 1 | 99990 | 13.44 | 238.0 | 99% |
| drone | 100k | 1.0 | SAT | 44 | 99947 | 1 | 99990 | 13.50 | 238.0 | 99% |
| drone | 100k | 5.0 | SAT | 44 | 99947 | 1 | 99990 | 13.40 | 238.0 | 99% |
| drone | 100k | inf | SAT | 44 | 99947 | 1 | 99990 | 12.94 | 236.5 | 99% |

_Generated 2026-12-26 23:41:49_
