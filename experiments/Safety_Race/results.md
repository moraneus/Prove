# Safety_Race — Sweep Results

**Property**: `!(TRUE S unsafe_A1A2) & !(TRUE S unsafe_A1A3) & !(TRUE S unsafe_A2A3)`

**Sweep**: 15 explicit runs over trace sizes {1k, 10k, 100k} × ε ∈ {0.0, 0.5, 1.0, 5.0, inf}
**Timeout**: 1000s per run (TIMEOUT entries indicate the run was killed)

| Exp | Trace | ε | Verdict | Nodes | Removed | MaxSum | Events | Time (s) | Mem (MB) | CPU |
|-----|-------|---|---------|-------|---------|--------|--------|----------|----------|-----|
| race | 1k | 0.0 | SAT | 31 | 6139 | 1 | 995 | 2.42 | 27.5 | 99% |
| race | 1k | 0.5 | SAT | 31 | 6139 | 1 | 995 | 2.42 | 27.5 | 99% |
| race | 1k | 1.0 | SAT | 211 | 41599 | 1 | 995 | 21.91 | 30.7 | 99% |
| race | 1k | 5.0 | TIMEOUT | - | - | - | - | >1000 | 191.8 | 99% |
| race | 1k | inf | TIMEOUT | - | - | - | - | >1000 | 3611.9 | 99% |
| race | 10k | 0.0 | SAT | 31 | 61939 | 1 | 9995 | 23.53 | 44.9 | 99% |
| race | 10k | 0.5 | SAT | 31 | 61939 | 1 | 9995 | 23.58 | 45.0 | 99% |
| race | 10k | 1.0 | SAT | 211 | 421399 | 1 | 9995 | 223.12 | 48.2 | 99% |
| race | 10k | 5.0 | TIMEOUT | - | - | - | - | >1000 | 209.4 | 99% |
| race | 10k | inf | TIMEOUT | - | - | - | - | >1000 | 3377.8 | 99% |
| race | 100k | 0.0 | SAT | 31 | 619939 | 1 | 99995 | 235.25 | 233.5 | 99% |
| race | 100k | 0.5 | SAT | 31 | 619939 | 1 | 99995 | 234.65 | 233.2 | 99% |
| race | 100k | 1.0 | TIMEOUT | - | - | - | - | >1000 | 236.9 | 99% |
| race | 100k | 5.0 | TIMEOUT | - | - | - | - | >1000 | 389.9 | 99% |
| race | 100k | inf | TIMEOUT | - | - | - | - | >1000 | 3528.4 | 99% |

_Generated 2026-12-27 03:02:24_
