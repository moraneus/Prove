# Silent_Process — Results

Each cell shows the original rule followed by the augmented configuration
(coverage rule, then coverage rule + timestamp pruning). `T/O` means the run
exceeded the timeout.

Reporting slack D = 0.5, timeout 600s per run, 5 run(s) in parallel, one run per configuration. arm, Python 3.11.15. _Generated 2026-12-25_

| Scenario | Events | ε | Verdict | Peak retained | Nodes created | Time (s) | Mem (MB) |
|----------|--------|---|---------|---------------|---------------|----------|----------|
| 2pc_standby | 1k | 0.5 | SAT → SAT | 2,858 → 12 | 2,858 → 2,858 | 1.06 → 0.34 | 43.9 → 26.1 |
| 2pc_standby | 1k | 1 | SAT → SAT | 6,170 → 48 | 6,170 → 6,170 | 2.37 → 0.72 | 66.3 → 26.1 |
| cassandra_standby | 1k | 0.5 | SAT → SAT | 1,004 → 6 | 1,004 → 1,004 | 0.24 → 0.08 | 29.5 → 25.3 |
| cassandra_standby | 1k | 1 | SAT → SAT | 1,018 → 12 | 1,018 → 1,018 | 0.24 → 0.08 | 29.5 → 25.6 |
| uav_standby | 1k | 0.5 | SAT → SAT | 991 → 3 | 991 → 991 | 0.34 → 0.15 | 30.1 → 25.7 |
| uav_standby | 1k | 1 | SAT → SAT | 991 → 4 | 991 → 991 | 0.34 → 0.17 | 30.0 → 25.7 |
| race_standby | 1k | 0.5 | SAT → SAT | 6,170 → 63 | 6,170 → 6,170 | 5.24 → 2.94 | 111.7 → 27.0 |
| race_standby | 1k | 1 | SAT → SAT | 41,810 → 243 | 41,810 → 41,810 | 49.72 → 27.15 | 606.9 → 29.2 |
| race_silent | 1k | 0.5 | SAT → SAT | 1,516 → 31 | 4,570 → 4,570 | 2.21 → 2.01 | 45.6 → 26.4 |
| race_silent | 1k | 1 | SAT → SAT | 6,646 → 81 | 27,275 → 27,275 | 18.24 → 16.9 | 115.5 → 28.6 |
| 2pc_standby | 10k | 0.5 | SAT → SAT | 27,622 → 20 | 27,622 → 27,622 | 138.78 → 2.5 | 208.7 → 39.7 |
| 2pc_standby | 10k | 1 | SAT → SAT | 59,855 → 64 | 59,855 → 59,855 | 284.86 → 6.33 | 411.2 → 40.0 |
| cassandra_standby | 10k | 0.5 | SAT → SAT | 10,011 → 6 | 10,011 → 10,011 | 47.61 → 0.81 | 82.4 → 40.2 |
| cassandra_standby | 10k | 1 | SAT → SAT | 10,039 → 12 | 10,039 → 10,039 | 47.93 → 0.81 | 82.6 → 40.0 |
| uav_standby | 10k | 0.5 | SAT → SAT | 9,991 → 3 | 9,991 → 9,991 | 54.34 → 1.62 | 89.2 → 45.6 |
| uav_standby | 10k | 1 | SAT → SAT | 9,991 → 3 | 9,991 → 9,991 | 57.6 → 1.55 | 89.1 → 45.5 |
| race_standby | 10k | 0.5 | SAT → SAT | 61,970 → 63 | 61,970 → 61,970 | 346.71 → 32.39 | 888.1 → 45.8 |
| race_standby | 10k | 1 | T/O → SAT | T/O → 243 | T/O → 421,610 | T/O → 280.8 | T/O → 48.2 |
| race_silent | 10k | 0.5 | SAT → SAT | 15,016 → 31 | 45,970 → 45,970 | 54.1 → 21.29 | 229.3 → 43.0 |
| race_silent | 10k | 1 | SAT → SAT | 65,146 → 81 | 275,675 → 275,675 | 307.59 → 175.47 | 845.1 → 45.1 |
| 2pc_standby | 100k | 0.5 | T/O → SAT | T/O → 16 | T/O → 275,867 | T/O → 25.73 | T/O → 192.9 |
| 2pc_standby | 100k | 1 | T/O → SAT | T/O → 64 | T/O → 598,229 | T/O → 81.85 | T/O → 183.9 |
| cassandra_standby | 100k | 0.5 | T/O → SAT | T/O → 3 | T/O → 99,996 | T/O → 8.73 | T/O → 195.9 |
| cassandra_standby | 100k | 1 | T/O → SAT | T/O → 4 | T/O → 99,996 | T/O → 8.48 | T/O → 200.8 |
| uav_standby | 100k | 0.5 | T/O → SAT | T/O → 3 | T/O → 99,991 | T/O → 16.33 | T/O → 260.0 |
| uav_standby | 100k | 1 | T/O → SAT | T/O → 3 | T/O → 99,991 | T/O → 18.29 | T/O → 256.6 |
| race_standby | 100k | 0.5 | T/O → SAT | T/O → 63 | T/O → 619,970 | T/O → 318.6 | T/O → 245.4 |
| race_standby | 100k | 1 | T/O → T/O | T/O → T/O | T/O → T/O | T/O → T/O | T/O → T/O |
| race_silent | 100k | 0.5 | T/O → SAT | T/O → 31 | T/O → 459,970 | T/O → 204.35 | T/O → 217.6 |
| race_silent | 100k | 1 | T/O → T/O | T/O → T/O | T/O → T/O | T/O → T/O | T/O → T/O |
