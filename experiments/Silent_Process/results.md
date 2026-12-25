# Silent_Process — Results

Each cell shows the original rule followed by the augmented configuration
(coverage rule, then coverage rule + timestamp pruning). `T/O` means the run
exceeded the timeout. `Reference` is the verdict of the source trace, without
the standby process, with the default options (`n/a` where the scenario
removes events, so the source trace is not a reference).

Reporting slack D = 0.5, timeout 600s per run, one run per configuration. arm, Python 3.11.15. _Generated 2026-12-25_

Verdict check: 45 configurations; in 41 at least two runs finished and were compared, in 2 only one run finished, in 2 none did. 40 SAT, 3 VIOL, 0 disagreement(s) or error(s).

| Scenario | Events | ε | Verdict | Reference | Peak retained | Nodes created | Time (s) | Mem (MB) |
|----------|--------|---|---------|-----------|---------------|---------------|----------|----------|
| 2pc_standby | 1k | 0 | VIOL → VIOL | VIOL | 997 → 3 | 997 → 997 | 0.16 → 0.05 | 31.8 → 28.2 |
| 2pc_standby | 1k | 0.5 | SAT → SAT | SAT | 2,858 → 12 | 2,858 → 2,858 | 0.65 → 0.2 | 45.8 → 27.9 |
| 2pc_standby | 1k | 1 | SAT → SAT | SAT | 6,170 → 48 | 6,170 → 6,170 | 1.82 → 0.48 | 68.5 → 28.1 |
| cassandra_standby | 1k | 0 | SAT → SAT | SAT | 996 → 3 | 996 → 996 | 0.17 → 0.06 | 32.1 → 28.1 |
| cassandra_standby | 1k | 0.5 | SAT → SAT | SAT | 1,004 → 6 | 1,004 → 1,004 | 0.18 → 0.06 | 31.6 → 27.6 |
| cassandra_standby | 1k | 1 | SAT → SAT | SAT | 1,018 → 12 | 1,018 → 1,018 | 0.18 → 0.06 | 31.6 → 27.7 |
| race_silent | 1k | 0 | SAT → SAT | n/a | 1,516 → 16 | 4,570 → 4,570 | 1.65 → 1.57 | 47.9 → 28.8 |
| race_silent | 1k | 0.5 | SAT → SAT | n/a | 1,516 → 31 | 4,570 → 4,570 | 1.72 → 1.61 | 47.4 → 28.5 |
| race_silent | 1k | 1 | SAT → SAT | n/a | 6,646 → 81 | 27,275 → 27,275 | 14.22 → 13.62 | 116.2 → 30.8 |
| race_standby | 1k | 0 | SAT → SAT | SAT | 6,170 → 32 | 6,170 → 6,170 | 3.98 → 2.27 | 113.6 → 29.1 |
| race_standby | 1k | 0.5 | SAT → SAT | SAT | 6,170 → 63 | 6,170 → 6,170 | 4.16 → 2.44 | 113.4 → 28.9 |
| race_standby | 1k | 1 | SAT → SAT | SAT | 41,810 → 243 | 41,810 → 41,810 | 36.36 → 21.26 | 612.2 → 31.3 |
| uav_standby | 1k | 0 | SAT → SAT | SAT | 991 → 3 | 991 → 991 | 0.24 → 0.12 | 32.7 → 28.6 |
| uav_standby | 1k | 0.5 | SAT → SAT | SAT | 991 → 3 | 991 → 991 | 0.23 → 0.13 | 32.2 → 27.9 |
| uav_standby | 1k | 1 | SAT → SAT | SAT | 991 → 4 | 991 → 991 | 0.24 → 0.12 | 32.2 → 28.0 |
| 2pc_standby | 10k | 0 | VIOL → VIOL | VIOL | 9,997 → 5 | 9,997 → 9,997 | 19.9 → 0.55 | 81.1 → 41.8 |
| 2pc_standby | 10k | 0.5 | SAT → SAT | SAT | 27,622 → 20 | 27,622 → 27,622 | 90.82 → 1.89 | 219.1 → 41.6 |
| 2pc_standby | 10k | 1 | SAT → SAT | SAT | 59,855 → 64 | 59,855 → 59,855 | 193.24 → 5.34 | 419.5 → 41.9 |
| cassandra_standby | 10k | 0 | SAT → SAT | SAT | 9,996 → 3 | 9,996 → 9,996 | 23.27 → 0.6 | 84.3 → 42.8 |
| cassandra_standby | 10k | 0.5 | SAT → SAT | SAT | 10,011 → 6 | 10,011 → 10,011 | 23.47 → 0.61 | 84.3 → 42.1 |
| cassandra_standby | 10k | 1 | SAT → SAT | SAT | 10,039 → 12 | 10,039 → 10,039 | 24.73 → 0.68 | 84.5 → 42.1 |
| race_silent | 10k | 0 | SAT → SAT | n/a | 15,016 → 16 | 45,970 → 45,970 | 33.9 → 16.01 | 240.4 → 45.0 |
| race_silent | 10k | 0.5 | SAT → SAT | n/a | 15,016 → 31 | 45,970 → 45,970 | 33.13 → 15.86 | 241.0 → 44.8 |
| race_silent | 10k | 1 | SAT → SAT | n/a | 65,146 → 81 | 275,675 → 275,675 | 213.56 → 132.65 | 796.6 → 46.8 |
| race_standby | 10k | 0 | SAT → SAT | SAT | 61,970 → 32 | 61,970 → 61,970 | 238.77 → 22.92 | 915.1 → 47.9 |
| race_standby | 10k | 0.5 | SAT → SAT | SAT | 61,970 → 63 | 61,970 → 61,970 | 248.71 → 23.67 | 723.3 → 47.7 |
| race_standby | 10k | 1 | T/O → SAT | SAT | T/O → 243 | T/O → 421,610 | T/O → 217.15 | T/O → 50.0 |
| uav_standby | 10k | 0 | SAT → SAT | SAT | 9,991 → 2 | 9,991 → 9,991 | 27.88 → 1.25 | 91.7 → 47.9 |
| uav_standby | 10k | 0.5 | SAT → SAT | SAT | 9,991 → 3 | 9,991 → 9,991 | 29.7 → 1.24 | 91.4 → 47.4 |
| uav_standby | 10k | 1 | SAT → SAT | SAT | 9,991 → 3 | 9,991 → 9,991 | 29.65 → 1.24 | 91.4 → 47.4 |
| 2pc_standby | 100k | 0 | T/O → VIOL | VIOL | T/O → 3 | T/O → 99,999 | T/O → 6.06 | T/O → 192.2 |
| 2pc_standby | 100k | 0.5 | T/O → SAT | SAT | T/O → 16 | T/O → 275,867 | T/O → 19.27 | T/O → 192.2 |
| 2pc_standby | 100k | 1 | T/O → SAT | SAT | T/O → 64 | T/O → 598,229 | T/O → 48.86 | T/O → 192.6 |
| cassandra_standby | 100k | 0 | T/O → SAT | SAT | T/O → 2 | T/O → 99,996 | T/O → 6.63 | T/O → 204.3 |
| cassandra_standby | 100k | 0.5 | T/O → SAT | SAT | T/O → 3 | T/O → 99,996 | T/O → 7.04 | T/O → 201.3 |
| cassandra_standby | 100k | 1 | T/O → SAT | SAT | T/O → 4 | T/O → 99,996 | T/O → 6.41 | T/O → 201.3 |
| race_silent | 100k | 0 | T/O → SAT | n/a | T/O → 16 | T/O → 459,970 | T/O → 162.66 | T/O → 218.4 |
| race_silent | 100k | 0.5 | T/O → SAT | n/a | T/O → 31 | T/O → 459,970 | T/O → 158.22 | T/O → 217.9 |
| race_silent | 100k | 1 | T/O → T/O | n/a | T/O → T/O | T/O → T/O | T/O → T/O | T/O → T/O |
| race_standby | 100k | 0 | T/O → SAT | SAT | T/O → 32 | T/O → 619,970 | T/O → 248.46 | T/O → 247.0 |
| race_standby | 100k | 0.5 | T/O → SAT | SAT | T/O → 63 | T/O → 619,970 | T/O → 238.65 | T/O → 245.4 |
| race_standby | 100k | 1 | T/O → T/O | T/O | T/O → T/O | T/O → T/O | T/O → T/O | T/O → T/O |
| uav_standby | 100k | 0 | T/O → SAT | SAT | T/O → 2 | T/O → 99,991 | T/O → 12.86 | T/O → 262.2 |
| uav_standby | 100k | 0.5 | T/O → SAT | SAT | T/O → 3 | T/O → 99,991 | T/O → 13.16 | T/O → 261.2 |
| uav_standby | 100k | 1 | T/O → SAT | SAT | T/O → 3 | T/O → 99,991 | T/O → 13.3 | T/O → 261.3 |
