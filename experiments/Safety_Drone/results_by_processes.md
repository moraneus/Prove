# Safety_Drone (by drone count) — Sweep Results

**Property**: `relative_confirmed -> (TRUE S velocity_sent)`

**Sweep**: 15 explicit runs over drone counts K ∈ {2, 4, 6, 8, 10} × trace sizes {1k, 10k, 100k}, all at fixed ε = 1.0.
**Timeout**: 1000s per run (TIMEOUT entries indicate the run was killed)

| Exp | K (drones) | Trace | ε | Verdict | Nodes | Removed | MaxSum | Events | Time (s) | Mem (MB) | CPU |
|-----|------------|-------|---|---------|-------|---------|--------|--------|----------|----------|-----|
| drone | 2 | 1k | 1.0 | SAT | 4 | 995 | 1 | 998 | 0.10 | 26.3 | 90% |
| drone | 2 | 10k | 1.0 | SAT | 4 | 9995 | 1 | 9998 | 0.38 | 37.6 | 98% |
| drone | 2 | 100k | 1.0 | SAT | 4 | 99995 | 1 | 99998 | 3.59 | 167.6 | 99% |
| drone | 4 | 1k | 1.0 | SAT | 11 | 986 | 1 | 996 | 0.11 | 26.5 | 94% |
| drone | 4 | 10k | 1.0 | SAT | 14 | 9983 | 1 | 9996 | 0.55 | 39.1 | 99% |
| drone | 4 | 100k | 1.0 | SAT | 14 | 99983 | 1 | 99996 | 5.23 | 179.8 | 99% |
| drone | 6 | 1k | 1.0 | SAT | 23 | 972 | 1 | 994 | 0.13 | 26.9 | 96% |
| drone | 6 | 10k | 1.0 | SAT | 22 | 9973 | 1 | 9994 | 0.76 | 43.1 | 99% |
| drone | 6 | 100k | 1.0 | SAT | 20 | 99975 | 1 | 99994 | 7.27 | 225.9 | 99% |
| drone | 8 | 1k | 1.0 | SAT | 32 | 961 | 1 | 992 | 0.16 | 26.8 | 97% |
| drone | 8 | 10k | 1.0 | SAT | 32 | 9961 | 1 | 9992 | 1.04 | 43.8 | 99% |
| drone | 8 | 100k | 1.0 | SAT | 32 | 99961 | 1 | 99992 | 10.10 | 230.9 | 99% |
| drone | 10 | 1k | 1.0 | SAT | 41 | 950 | 1 | 990 | 0.19 | 26.9 | 97% |
| drone | 10 | 10k | 1.0 | SAT | 40 | 9951 | 1 | 9990 | 1.32 | 44.3 | 99% |
| drone | 10 | 100k | 1.0 | SAT | 44 | 99947 | 1 | 99990 | 13.60 | 237.8 | 99% |

_Generated 2026-12-26 23:42:35_
