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
scenario at 1k, 10k and 100k events with ε ∈ {0, 0.5, 1}, in both
configurations, and writes `results.jsonl` and `results.md`. Both configurations
replay the trace in report order with `--reporting-slack 0.5`; the augmented one
adds `--timestamp-pruning`.

### Verdict check

The two configurations must always give the same verdict. For the standby
scenarios the script also runs a third configuration, `reference`: the source
trace, without the standby process, with the default options. It finishes on
the long traces on which the original rule times out, so it gives a verdict to
compare the augmented configuration with. `race_silent` removes events, so it
has no reference.

After the runs the script compares the verdicts of all runs that finished for
the same scenario, size and ε. If two differ it reports them and exits with
status 1. The summary line is also written to `results.md`.

Runs already recorded in `results.jsonl` are kept unless they are repeated, so
a subset can be rerun with `--scenarios`, `--sizes`, `--epsilons` or `--modes`.

Useful options:

| Option | Meaning | Default |
|--------|---------|---------|
| `--sizes 1k 10k` | Trace sizes to run | `1k 10k 100k` |
| `--epsilons 0.5` | Clock-skew bounds | `0 0.5 1` |
| `--modes reference` | Configurations to run | `original augmented reference` |
| `--scenarios race_silent` | Scenarios to run | all |
| `--timeout N` | Seconds per run | `600` |
| `--workers N` | Runs in parallel | `1` |
| `--render-only` | Rebuild `results.md` from `results.jsonl` | — |

With the original rule the long traces are expected to hit the timeout; a full
sequential run takes several hours.

## Results

See [results.md](results.md). In short, on an Apple M1:

- At 10k events the augmented configuration is 22 to 48 times faster on the
  2PC, Cassandra and UAV scenarios, and uses a fraction of the memory.
- At 100k events the original rule exceeds the 600 s timeout in every scenario.
  The augmented configuration finishes in 6 to 250 s, except for the two Race
  scenarios at ε = 1, which also time out.
- The peak number of retained frontiers stays constant as the trace grows with
  the augmented configuration, and grows linearly with the original rule.
- On Race the gain in time is smaller (1.6 to 10.5 times at 10k), because most
  of the time is spent creating nodes, and both configurations create the same
  nodes.
- The verdicts agree in all 41 configurations in which at least two runs
  finished: 38 `SATISFIED` and 3 `VIOLATED` (2PC at ε = 0). Of the other four,
  two have a single finished run and two have none.

The committed results come from a single run per configuration. The original
and augmented runs were executed one at a time; the reference runs for
ε ∈ {0.5, 1} were executed four at a time, and only their verdicts are used.
