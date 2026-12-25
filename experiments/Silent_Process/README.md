# Silent-Process Experiment

## Overview

PROVE removes frontiers from the sliding window with two rules:

- **Coverage rule** (all versions): a frontier is removed once every process has
  a processed event that is not in its cut.
- **Timestamp rule** (`--timestamp-pruning`, from v0.2.0): a frontier is removed
  once it holds an event that is too old, relative to the clock-skew bound, to
  be concurrent with anything that can still be reported.

When every process reports regularly the coverage rule already keeps the window
small, and the timestamp rule adds little: on the four case-study traces as
shipped, both configurations create the same nodes and take the same time.

This experiment measures the other case. If one process stops reporting, it is
never covered, so the coverage rule removes nothing and the window grows with
the trace. The timestamp rule is then the only one that works.

## Scenarios

Each scenario is one of the existing case-study traces with one silent process,
derived by `tools/make_silent_process_trace.py`. The properties are unchanged.

| Scenario | Source | Change |
|----------|--------|--------|
| `2pc_standby` | `Safety_2PC` | A fourth participant `P4` that never reports |
| `cassandra_standby` | `Safety_Cassandra` | A sixth node `P6` that never reports |
| `uav_standby` | `Safety_Drone` | An eleventh drone `Drone11` that never reports |
| `race_standby` | `Safety_Race` | A sixth aircraft `A6` that never reports |
| `race_silent` | `Safety_Race` | Aircraft `A5` stops reporting half-way through |

A standby process has only its initial event. It carries no propositions, so it
does not change the verdict of the original property.

## Running

From the project root, with the virtual environment active:

```bash
python experiments/Silent_Process/run_experiment.py
```

The script derives the traces into `traces/` (not committed), runs every
scenario at 1k, 10k and 100k events with ε ∈ {0.5, 1}, in both configurations,
and writes `results.jsonl` and `results.md`. Both configurations replay the
trace in report order with `--reporting-slack 0.5`; the augmented one adds
`--timestamp-pruning`.

Useful options:

| Option | Meaning | Default |
|--------|---------|---------|
| `--sizes 1k 10k` | Trace sizes to run | `1k 10k 100k` |
| `--epsilons 0.5` | Clock-skew bounds | `0.5 1` |
| `--scenarios race_silent` | Scenarios to run | all |
| `--timeout N` | Seconds per run | `600` |
| `--workers N` | Runs in parallel | `1` |
| `--render-only` | Rebuild `results.md` from `results.jsonl` | — |

With the original rule the long traces are expected to hit the timeout; a full
run takes roughly half an hour with five workers and much longer with one.

## Results

See [results.md](results.md). In short, on an Apple M1:

- At 10k events the augmented configuration is 34 to 59 times faster on the
  2PC, Cassandra and UAV scenarios, and uses a fraction of the memory.
- At 100k events the original rule exceeds the 600 s timeout in every scenario.
  The augmented configuration finishes in 8 to 320 s, except for the two Race
  scenarios at ε = 1, which also time out.
- The peak number of retained frontiers stays constant as the trace grows with
  the augmented configuration, and grows linearly with the original rule.
- On Race the gain in time is smaller (1.75 to 11 times at 10k), because most
  of the time is spent creating nodes, and both configurations create the same
  nodes.
- The verdicts agree in every pair in which both configurations finished.

The committed results come from a single run per configuration with five runs
in parallel, so the times are indicative rather than precise.
