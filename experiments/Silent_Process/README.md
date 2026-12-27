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

## A small example, step by step

The animation shows both rules on a small execution of three processes with
ε = 2 and D = 2. For i = 1, 2, 3, process p₁ executes αᵢ with timestamp 8i − 4
and p₂ executes βᵢ with timestamp 8i − 3. In (b), p₃ executes γᵢ with timestamp
8i − 2; in (c) and (d) it is idle. Each step processes one event.

![Original rule and timestamp-based pruning, step by step](example/pruning_example.svg)

- **(b) Original rule, p₃ executes γ₁, γ₂, γ₃.** The events αᵢ, βᵢ and γᵢ are
  pairwise independent, so for each i the eight nodes that differ only in these
  events form a Boolean lattice. Nodes are removed as soon as all three
  processes are covered: 22 nodes generated, 15 removed.
- **(c) Original rule, p₃ idle.** The idle process is never covered, so no node
  is removed: 10 nodes generated, none removed.
- **(d) Timestamp-based pruning, p₃ idle.** Once αᵢ and βᵢ are below the cutoff,
  every node that does not contain them is removed: 10 nodes generated, 6
  removed. The four nodes retained at the end are there because no later report
  advances the largest timestamp.

The graphs are not hand-drawn. `example/build_example.py` runs PROVE on the
three configurations, records the sliding window graph after every event, and
writes two files:

| File | What it is |
|------|------------|
| `example/pruning_example.svg` | The animation above. It loops through the steps by itself. |
| `example/pruning_example.html` | An interactive version with Back, Next, Play and a slider. Download it and open it in a browser; GitHub shows only its source. |

To rebuild them, from the project root:

```bash
python experiments/Silent_Process/example/build_example.py
```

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

## Slow process

A process that never reports is the limit of a process that reports rarely.
`run_slow_process.py` measures the cases in between:

```bash
python experiments/Silent_Process/run_slow_process.py
```

The `slow NAME EVERY` transformation of `tools/make_silent_process_trace.py`
adds a process that has one local event after every `EVERY` events of the other
processes. The new events carry no propositions and exchange no messages, so
the properties are unchanged. The script uses the UAV and 2PC traces of 10k
events with k = 10, 100 and 1000, at ε = 0.5, in both configurations, and exits
with status 1 if the two runs of a setting disagree on the verdict. It takes a
few minutes.

See [slow_process.md](slow_process.md). In short, on an Apple M1:

- With the original rule a frontier is removed only after the added process
  reports its next event, so the peak number of retained frontiers grows with
  k: about 100, 1,000 and 10,000 on UAV for k = 100, 1000 and a standby
  process. With the augmented configuration it stays at 6 or fewer on UAV and
  at 32 or fewer on 2PC.
- The time gain needs a long gap. For k = 10 and 100 the two configurations
  take about the same time (within 20%); for k = 1000 the augmented
  configuration is 2 to 3.5 times faster; for a standby process it is 24 to 48
  times faster.
- The verdicts agree in all six settings.

## Delayed reports

In the runs above every trace is replayed in timestamp order, so no report
arrives after a report with a larger timestamp. `run_delayed_reports.py` repeats
the comparison on `2pc_standby` with late reports:

```bash
python experiments/Silent_Process/run_delayed_reports.py
```

`tools/make_delayed_report_trace.py` gives every noninitial event a delivery
delay of 0 to 500 ms (whole milliseconds, fixed seed) and writes the rows in
order of arrival. Only the order of the rows changes: the events, timestamps,
vector clocks and propositions are the same, so the partial order and the
verdict are unchanged. On the 100k trace, 26,935 reports arrive after a report
with a larger timestamp.

With latency bound L = 0.5 the reporting slack is D = L + ε. For each size and
ε ∈ {0, 0.5, 1} the script runs the original rule and the augmented
configuration on the delayed trace, and the augmented configuration on the
undelayed trace with the same options. It exits with status 1 if two finished
runs of the same size and ε disagree on the verdict. It needs GNU `gtime` and
`gtimeout`, and takes about 45 minutes.

See [delayed_reports.md](delayed_reports.md). In short, on an Apple M1:

- The two configurations agree on the verdict in all six settings in which both
  finish, and every verdict equals that of the undelayed trace: `VIOLATED` at
  ε = 0, `SATISFIED` at ε = 0.5 and 1.
- With the augmented configuration, late reports change neither the peak number
  of retained frontiers nor the time (within 8%). Only the peak number of live
  frontiers rises, by at most 24.
- The gain over the original rule is the same as without delays: up to 48 times
  at 10k events, and at 100k events the original rule exceeds the timeout.

Time and memory here are those of the whole process, measured with GNU time, as
in the four `Safety_*` experiments. `run_experiment.py` measures inside the
process, so its times do not include interpreter start-up.
