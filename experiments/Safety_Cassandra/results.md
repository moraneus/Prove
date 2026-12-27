# Safety_Cassandra — Sweep Results

**Property**: `write_enrollment -> (TRUE S write_student)`

**Sweep**: 15 explicit runs over trace sizes {1k, 10k, 100k} × ε ∈ {0.0, 0.5, 1.0, 5.0, inf}
**Timeout**: 1000s per run (TIMEOUT entries indicate the run was killed)

| Exp | Trace | ε | Verdict | Nodes | Removed | MaxSum | Events | Time (s) | Mem (MB) | CPU |
|-----|-------|---|---------|-------|---------|--------|--------|----------|----------|-----|
| cassandra | 1k | 0.0 | SAT | 5 | 991 | 1 | 995 | 0.12 | 26.6 | 96% |
| cassandra | 1k | 0.5 | SAT | 10 | 994 | 1 | 995 | 0.12 | 26.5 | 98% |
| cassandra | 1k | 1.0 | SAT | 20 | 998 | 1 | 995 | 0.12 | 26.6 | 97% |
| cassandra | 1k | 5.0 | SAT | 154 | 1018 | 1 | 995 | 0.13 | 27.0 | 94% |
| cassandra | 1k | inf | SAT | 332 | 1056 | 1 | 995 | 0.14 | 27.7 | 97% |
| cassandra | 10k | 0.0 | SAT | 5 | 9991 | 1 | 9995 | 0.64 | 39.7 | 99% |
| cassandra | 10k | 0.5 | SAT | 10 | 10001 | 1 | 9995 | 0.63 | 39.8 | 99% |
| cassandra | 10k | 1.0 | SAT | 20 | 10019 | 1 | 9995 | 0.64 | 39.8 | 99% |
| cassandra | 10k | 5.0 | SAT | 684 | 10327 | 1 | 9995 | 0.72 | 42.6 | 99% |
| cassandra | 10k | inf | SAT | 1478 | 10597 | 1 | 9995 | 0.76 | 46.3 | 99% |
| cassandra | 100k | 0.0 | SAT | 14 | 99982 | 1 | 99995 | 6.04 | 189.8 | 99% |
| cassandra | 100k | 0.5 | SAT | 14 | 99982 | 1 | 99995 | 6.14 | 190.1 | 99% |
| cassandra | 100k | 1.0 | SAT | 14 | 99982 | 1 | 99995 | 6.11 | 190.1 | 99% |
| cassandra | 100k | 5.0 | SAT | 14 | 99982 | 1 | 99995 | 6.11 | 190.1 | 99% |
| cassandra | 100k | inf | SAT | 14 | 99982 | 1 | 99995 | 6.09 | 189.2 | 99% |

_Generated 2026-12-26 23:43:10_
