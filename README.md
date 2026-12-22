# PROVE — Partial oRder Verification Engine

Runtime verification of Existential Past Linear Temporal Logic (EPLTL) properties
over partial order executions of distributed systems.

## Overview

PROVE verifies temporal properties against distributed system execution traces
without requiring a total order. It works directly on the partial order defined by
vector clocks and bounded clock drift (epsilon), checking whether **at least one
valid linearization** of the execution satisfies a given past-time temporal property.

The tool implements a sliding window algorithm that combines Fidge-Mattern vector
clocks for causal ordering, bounded clock skew for additional temporal ordering,
and summary-based EPLTL evaluation across all possible execution paths.

Based on *"Runtime Verification of Linear Temporal Properties over Partial Order
Executions"* by Doron Peled et al.

## Features

- Offline verification of EPLTL properties over partial orders
- Vector clock and epsilon-based (bounded clock drift) event ordering
- Sliding window graph algorithm for efficient state space exploration
- Asynchronous message-passing with FIFO ordering
- ASCII visualization of partial order executions
- DOT/Graphviz export of the sliding window graph
- Comprehensive trace file validator with 14 rule categories
- Detailed statistics and configurable debug output

## Versions

Each release is a git tag. Use `git checkout <tag>` to get the exact code.

| Tag | Contents |
|-----|----------|
| `v0.1.0-atva2026` | The version described in the ATVA 2026 paper. |
| `v0.1.1` | The same, with three defects fixed (see below). |
| `v0.2.0` | Adds report-order replay (`--reporting-slack`) and timestamp pruning (`--timestamp-pruning`). |

**Note on `v0.1.0-atva2026`.** Three defects in the sliding window graph could
lose valid linearizations, so a property that holds on some linearization could
be reported as VIOLATED. No wrong SATISFIED verdict was observed. They are
fixed from `v0.1.1` on, and
`tests/integration/test_lost_linearizations.py` guards against them. The fix
can also change the number of graph nodes and the running time.

`prove --version` prints `0.1.0` for both `v0.1.0-atva2026` and `v0.1.1`; only
the tag tells them apart.

## Installation

PROVE can be installed in two ways. Pick the one that fits your environment:

- [Install from source](#install-from-source) — clone the repository, create
  a Python virtual environment, and install the package with `pip`.
- [Docker](#docker) — build a container image and run PROVE without a local
  Python installation.

### Install from source

Requires Python 3.10 or newer. On Debian/Ubuntu (and other distributions that
follow PEP 668), make sure the `venv` package is also installed:

```bash
sudo apt install python3-venv
```

Clone the repository, create an isolated virtual environment, and install
PROVE from source:

```bash
git clone https://github.com/moraneus/Prove.git
cd Prove
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Once the virtual environment is active, the `python` command resolves to the
venv interpreter, so `python` and `python3` are interchangeable inside the
shell.

Verify the installation:

```bash
python -m prove --version
```

On Windows, replace `source .venv/bin/activate` with
`.venv\Scripts\activate` (`cmd.exe`) or `.venv\Scripts\Activate.ps1`
(PowerShell). All other commands are identical.

### Try the bundled examples

The `examples/` directory ships about 110 worked examples. After activating
the virtual environment, any of the following can be copy-pasted to verify
the installation against a real trace.

Print the full command-line help:

```bash
python3 -m prove --help
```

Single-process workflow ("done implies that working was true at some point"):

```bash
python3 -m prove -p examples/01_single_process_workflow/property.prop \
                 -t examples/01_single_process_workflow/trace.csv \
                 --stats
```

Expected output (ends with):

```
SATISFIED: Property holds for at least one linearization

=== Statistics ===
  Node Count: 1
  Edge Count: 0
  Nodes Removed: 2
  Max Summaries: 1
  Events Processed: 2
```

Client-server with message causality, with ASCII visualisation:

```bash
python3 -m prove -p examples/03_client_server_messages/property.prop \
                 -t examples/03_client_server_messages/trace.csv \
                 --stats --visualize-ascii
```

Expected output (ends with):

```
SATISFIED: Property holds for at least one linearization

=== Statistics ===
  Node Count: 2
  Edge Count: 1
  Nodes Removed: 4
  Max Summaries: 1
  Events Processed: 5
```

Since operator ("running S start"); this trace VIOLATES the property:

```bash
python3 -m prove -p examples/05_since_operator/property.prop \
                 -t examples/05_since_operator/trace.csv \
                 --stats
```

Expected output (ends with):

```
VIOLATED: Property does not hold for any linearization

=== Statistics ===
  Node Count: 1
  Edge Count: 0
  Nodes Removed: 4
  Max Summaries: 1
  Events Processed: 4
```

Three-process paper example, with ASCII visualisation:

```bash
python3 -m prove -p examples/11_three_process_paper_example/property.prop \
                 -t examples/11_three_process_paper_example/trace.csv \
                 --stats --visualize-ascii
```

Expected output (ends with):

```
SATISFIED: Property holds for at least one linearization

=== Statistics ===
  Node Count: 10
  Edge Count: 11
  Nodes Removed: 9
  Max Summaries: 1
  Events Processed: 6
```

### Docker

A `Dockerfile` is provided for running PROVE in a container without installing
Python or `graphviz` locally.

#### Prerequisites

A working Docker installation is required:

- **Linux**: install [Docker Engine](https://docs.docker.com/engine/install/)
  via your distribution's package manager, e.g. on Debian/Ubuntu:
  ```bash
  sudo apt install docker.io
  sudo systemctl start docker
  sudo usermod -aG docker "$USER"   # log out and back in for group change
  ```
- **macOS**: install [Docker Desktop for Mac](https://www.docker.com/products/docker-desktop/)
  and start it from Applications.
- **Windows**: install [Docker Desktop for Windows](https://www.docker.com/products/docker-desktop/)
  (uses WSL2 as the backend) and start it from the Start menu.

Verify the daemon is reachable:

```bash
docker --version
docker info
```

#### Build the image

Clone the repository and switch into its root (the `Dockerfile` and the
`examples/` directory both live there):

```bash
git clone https://github.com/moraneus/Prove.git
cd Prove
```

Build the image once:

```bash
docker build -t prove .
```

The container's entrypoint is the `prove` CLI, its working directory is
`/data`, and any flags accepted by `python -m prove` can be appended after the
image name. To run real verifications straight away, jump to
[Try the bundled examples (Docker)](#try-the-bundled-examples-docker); to
reproduce the paper's experimental tables inside the container, see
[Reproducing the paper experiments](#reproducing-the-paper-experiments).

#### Running on local files

Bind-mount the directory containing your property and trace into `/data`, then
reference the files by their (relative) names. In the snippets below,
`<PROPERTY>` is the name of your `.prop` file and `<TRACE>` is the name of your
`.csv` trace file, both located in the mounted directory:

```bash
# Run from the directory that holds <PROPERTY> and <TRACE>
docker run --rm -v "$PWD":/data prove -p <PROPERTY> -t <TRACE>
```

`$PWD` is the current shell directory. `-v "$PWD":/data` exposes it inside the
container at `/data`, and `WORKDIR /data` is already set in the image, so the
relative paths resolve directly.

You can also point the mount at a different directory:

```bash
docker run --rm -v /absolute/path/to/data:/data prove -p <PROPERTY> -t <TRACE>
```

#### Common flags

Show the tool version:

```bash
docker run --rm prove --version
```

Verbose output and statistics:

```bash
docker run --rm -v "$PWD":/data prove \
    -p <PROPERTY> -t <TRACE> -o verbose --stats
```

ASCII visualisation of the partial order:

```bash
docker run --rm -v "$PWD":/data prove \
    -p <PROPERTY> -t <TRACE> --visualize-ascii
```

#### Try the bundled examples (Docker)

The same examples shown in the source-install section can be run directly
inside the container by bind-mounting each example folder to `/data`. Each
command produces the same `SATISFIED` / `VIOLATED` verdict and statistics
block as the corresponding source-install command (the expected outputs are
documented in
[Try the bundled examples](#try-the-bundled-examples) above).

Print the full command-line help:

```bash
docker run --rm prove --help
```

Single-process workflow:

```bash
docker run --rm -v "$PWD/examples/01_single_process_workflow:/data" prove \
    -p property.prop -t trace.csv --stats
```

Client-server with message causality, with ASCII visualisation:

```bash
docker run --rm -v "$PWD/examples/03_client_server_messages:/data" prove \
    -p property.prop -t trace.csv --stats --visualize-ascii
```

Since operator (VIOLATED verdict):

```bash
docker run --rm -v "$PWD/examples/05_since_operator:/data" prove \
    -p property.prop -t trace.csv --stats
```

Three-process paper example, with ASCII visualisation:

```bash
docker run --rm -v "$PWD/examples/11_three_process_paper_example:/data" prove \
    -p property.prop -t trace.csv --stats --visualize-ascii
```

#### Windows hosts

In PowerShell, use Windows-style host paths and a forward slash for the
container side of the mount:

```powershell
docker run --rm -v "C:\path\to\data:/data" prove -p <PROPERTY> -t <TRACE>
```

In Command Prompt (`cmd.exe`), substitute `%cd%` for `$PWD`:

```bat
docker run --rm -v "%cd%:/data" prove -p <PROPERTY> -t <TRACE>
```

#### Common pitfalls

- **Missing `-v`.** Without a bind mount, the container has its own isolated
  filesystem and cannot see files on the host. The result is a "file not
  found" error from the CLI.
- **`-p` before the image name.** Docker itself interprets `-p` as
  *publish port*. The `-p` that selects a property file must appear *after*
  the image name `prove`. Flags before the image name are Docker's; flags
  after it are forwarded to the entrypoint.
- **Backslashes in the container path.** Container paths use forward slashes
  even on Windows: the right-hand side of `-v` is always `/data`, never
  `\data`.

## Reproducing the paper experiments

The `experiments/` directory contains the four sweep experiments reported in
the paper:

| Directory | Property | Verdict |
|---|---|---|
| `experiments/Safety_2PC/` | `TRUE S (prepared_P3 & @vote_yes_P2)` | SAT |
| `experiments/Safety_Cassandra/` | `write_enrollment -> (TRUE S write_student)` | SAT |
| `experiments/Safety_Drone/` | `relative_confirmed -> (TRUE S velocity_sent)` | SAT |
| `experiments/Safety_Race/` | `!(TRUE S unsafe_A1A2) & !(TRUE S unsafe_A1A3) & !(TRUE S unsafe_A2A3)` | SAT |

Each subdirectory ships the property file (`safety_*.prop`), three
pre-generated traces (`traces/trace_1k.csv`, `trace_10k.csv`,
`trace_100k.csv`), and a sweep runner (`run_experiment.sh`). The runner
performs **15 invocations per experiment** (three trace sizes × five values
of $\epsilon \in \{0.0, 0.5, 1.0, 5.0, \infty\}$), captures wall-clock time
and peak RSS via GNU `time`, and writes a Markdown summary to `results.md`
alongside per-run logs in `logs/`.

`Safety_Drone` additionally ships a second sweep,
`run_experiment_by_processes.sh`, that fixes $\epsilon = 1.0$ and sweeps
the **number of drones** $K \in \{2, 4, 6, 8, 10\}$ across the same three
trace sizes. Its 15 invocations use the traces under
`traces_by_processes/` and produce
`results_by_processes.md` and `logs_by_processes/`.

### Running an experiment inside Docker

The Docker image already contains the `prove` package, GNU `time`,
`timeout`, and `bash`. To run a single experiment, mount the repository
root inside the container and invoke the runner with `bash` instead of the
default `prove` entrypoint:

```bash
docker run --rm --entrypoint bash \
    -v "$PWD:/opt/work" -w /opt/work prove \
    experiments/Safety_Cassandra/run_experiment.sh
```

This single command builds nothing further; it produces output of the form

```
============================================
  Experiment: Safety_Cassandra
  Property:   write_enrollment -> (TRUE S write_student)
  Timeout:    1000s per run
============================================
  cassandra, 1k, e=0.0   ... SAT nodes=5   time=0.94s  mem=17.2MB
  cassandra, 1k, e=0.5   ... SAT nodes=9   time=0.36s  mem=16.5MB
  ...
  cassandra, 100k, e=inf ... SAT nodes=14  time=12.57s mem=168.0MB

Results: /opt/work/experiments/Safety_Cassandra/results.md
Logs:    /opt/work/experiments/Safety_Cassandra/logs/
```

Because `-v "$PWD:/opt/work"` is a bind mount, `results.md` and the
per-run logs land back in `experiments/Safety_Cassandra/` on the host.

### Running all four experiments

```bash
for exp in Safety_2PC Safety_Cassandra Safety_Drone Safety_Race; do
  docker run --rm --entrypoint bash \
      -v "$PWD:/opt/work" -w /opt/work prove \
      "experiments/${exp}/run_experiment.sh"
done

# The additional Drone sweep across drone counts (K = 2, 4, 6, 8, 10):
docker run --rm --entrypoint bash \
    -v "$PWD:/opt/work" -w /opt/work prove \
    experiments/Safety_Drone/run_experiment_by_processes.sh
```

Each `experiments/<Name>/results.md` is regenerated; collating the four
files reproduces Tables 1 and 2 of the paper. Indicative wall-clock cost on
a recent laptop (MacBook Pro M2 / x86_64 server class):

| Experiment | Approximate runtime |
|---|---|
| `Safety_Cassandra` | ~1 – 2 minutes |
| `Safety_Drone` (ε sweep) | ~1 – 3 minutes |
| `Safety_Drone` (process-count sweep) | ~2 – 3 minutes |
| `Safety_Race` | ~30 – 60 minutes (large traces stress the algorithm) |
| `Safety_2PC` | ~50 – 80 minutes (some runs deliberately TIMEOUT at $\epsilon = \infty$, by design) |

Each individual `prove` invocation is capped at 1000 s by `timeout`; if a
run exceeds the budget it is logged as `TIMEOUT` and the sweep continues.
This is expected behaviour for the `2PC` and `Race` experiments at large
$\epsilon$, where the partial-order state space is intentionally explosive
(this is precisely what the paper analyses).

### Quick reproducibility smoke test

To confirm the artifact is reproducible without committing to the full
1–2 hour sweep, run only the fast experiment (`Safety_Cassandra`) and
verify the resulting `results.md` matches the reference file already
checked into the repository:

```bash
docker run --rm --entrypoint bash \
    -v "$PWD:/opt/work" -w /opt/work prove \
    experiments/Safety_Cassandra/run_experiment.sh

# Inspect node-count / verdict columns:
column -ts'|' experiments/Safety_Cassandra/results.md | head -25
```

The `Verdict`, `Nodes`, `Removed`, `MaxSum`, and `Events` columns should
match the reference values in the checked-in `results.md` exactly; only
the `Time`, `Mem`, and `CPU` columns vary across hosts.

### Running an experiment from source

If you prefer the source install, install GNU `time` and `coreutils`
yourself, then expose them under the names the runner scripts expect
(`gtime`, `gtimeout`):

```bash
# Debian/Ubuntu
sudo apt install time coreutils
sudo ln -sf /usr/bin/time    /usr/local/bin/gtime
sudo ln -sf /usr/bin/timeout /usr/local/bin/gtimeout

# macOS (Homebrew installs the binaries under these names directly)
brew install gnu-time coreutils
```

Then, from the repository root:

```bash
source .venv/bin/activate
bash experiments/Safety_Cassandra/run_experiment.sh
```

The same Markdown `results.md` and per-run logs are produced in
`experiments/<Name>/`.

## Quick Start

Create a property file `safety.prop`:

```
# If done, then working was true at some point in the past
done -> (TRUE S working)
```

Create a trace file `trace.csv`:

```csv
# system_processes: P1
eid,processes,vc,timestamp,props,event_type,msg_partner
e0,P1,P1:1,0.0,init,local,
e1,P1,P1:2,1.0,working,local,
e2,P1,P1:3,2.0,done,local,
```

Run the verification:

```bash
python -m prove -p safety.prop -t trace.csv
```

Output:

```
SATISFIED: Property holds for at least one linearization
```

## Usage

```
python -m prove -p PROPERTY -t TRACE [options]
```

| Option | Description | Default |
|--------|-------------|---------|
| `-p, --property FILE` | EPLTL formula file (required) | — |
| `-t, --trace FILE` | Trace CSV file (required) | — |
| `-e, --epsilon N` | Maximum clock skew in time units | infinity |
| `--reporting-slack D` | Replay the trace rows in report order, with timestamp slack `D` (needs a finite epsilon) | — |
| `--timestamp-pruning` | Also remove frontiers behind expired events (needs `--reporting-slack`) | — |
| `-o, --output MODE` | Output level: `silent`, `normal`, `verbose` | `normal` |
| `-d, --debug N` | Debug level 0–3 | `0` |
| `--visualize [FILE]` | Generate graph visualization (DOT format) | — |
| `--visualize-ascii` | Print ASCII partial order diagram | — |
| `--full-graph` | Keep all graph nodes (disable pruning) | — |
| `--stats` | Print verification statistics | — |
| `--version` | Show version and exit | — |

### Report-order replay and timestamp pruning

By default the whole trace is read first and the events are processed in a
topological order of the partial order. With `--reporting-slack D` the rows of
the trace are instead replayed in the order in which they appear, as reports
arriving at an online monitor. `D` bounds how late a report may be: when a row
is read, its timestamp may be at most `D` below the largest timestamp read so
far. An event is buffered until no report with a smaller timestamp can still
arrive, and is then processed. This requires a finite epsilon.

`--timestamp-pruning` adds a second rule for removing frontiers. Once an event
`e` is more than epsilon older than every event that can still be processed,
it precedes all of them, so a frontier that still holds an earlier event of
the same process can never be extended and is removed. This mainly helps when
a process is idle, because the coverage rule never removes frontiers that are
waiting for it.

```bash
python -m prove -p property.prop -t trace.csv -e 1.0 \
    --reporting-slack 0.5 --timestamp-pruning --stats
```

Neither option changes the verdict. With `--stats`, the output also reports the
number of frontiers removed by the timestamp rule, the number of nodes created,
and the peak number of live and retained frontiers.

### Exit Codes

| Code | Meaning |
|------|---------|
| `0` | Property SATISFIED |
| `1` | Property VIOLATED |
| `2` | Error (invalid input, file not found, parse error) |

## Trace File Format

CSV with one event per row. Optional directives in comments configure system-wide settings.

```csv
# system_processes: Client|Server
# epsilon: 2.0
eid,processes,vc,timestamp,props,event_type,msg_partner
iota_c,Client,Client:1;Server:0,0.0,idle,local,
iota_s,Server,Client:0;Server:1,0.0,idle,local,
c_send,Client,Client:2;Server:0,1.0,request,send,Server
s_recv,Server,Client:2;Server:2,2.0,busy,receive,Client
s_send,Server,Client:2;Server:3,3.0,response,send,Client
c_recv,Client,Client:3;Server:3,4.0,done,receive,Server
```

### Fields

| Field | Required | Description |
|-------|----------|-------------|
| `eid` | Yes | Unique event identifier |
| `processes` | Yes | Process ID this event belongs to |
| `vc` | Yes | Vector clock (`P1:2;P2:1;P3:0`) |
| `timestamp` | Yes | Global timestamp for epsilon-based ordering |
| `props` | No | Pipe-separated propositions (`ready\|done`), may be empty |
| `event_type` | No | `local`, `send`, or `receive` (default: `local`) |
| `msg_partner` | Conditional | Target process (send) or source process (receive) |

### Initial Events

Each process must have exactly one initial event with:
- `VC[p] = 1` for its own process
- `VC[q] = 0` for all other processes

Initial events are concurrent with each other and form the initial frontier.

## Property File Format

One EPLTL formula per file. Lines starting with `#` are comments.

### Operators

| Operator | Symbols | Description |
|----------|---------|-------------|
| True | `TRUE`, `true` | Always true |
| False | `FALSE`, `false` | Always false |
| Negation | `!`, `not`, `¬` | Logical NOT |
| Yesterday | `@`, `Y`, `prev` | True in previous state |
| Conjunction | `&`, `&&`, `and`, `∧` | Logical AND |
| Disjunction | `\|`, `\|\|`, `or`, `∨` | Logical OR |
| Implication | `->`, `implies`, `→` | If-then |
| Biconditional | `<->`, `iff`, `↔` | If and only if |
| Since | `S`, `since` | Since temporal operator |

### Precedence (highest to lowest)

1. `!`, `@` — unary (right-to-left)
2. `S` — since (right-to-left)
3. `&` — conjunction (left-to-right)
4. `\|` — disjunction (left-to-right)
5. `->` — implication (right-to-left)
6. `<->` — biconditional (left-to-right)

### Common Patterns

```bash
# Response: every response was preceded by a request
response -> (TRUE S request)

# Invariant: valid has always been true
!(TRUE S !valid)

# Precedence: alarm requires a prior warning
alarm -> (TRUE S warning)

# Safety with Since: confirmed held since ready became true
done -> (confirmed S ready)

# Yesterday: ready was true in the previous state
@ready
```

## Examples

```bash
# Basic property check
python -m prove -p examples/01_single_process_workflow/property.prop \
                -t examples/01_single_process_workflow/trace.csv

# Client-server with message passing
python -m prove -p examples/03_client_server_messages/property.prop \
                -t examples/03_client_server_messages/trace.csv

# Verbose output with statistics
python -m prove -p examples/05_since_operator/property.prop \
                -t examples/05_since_operator/trace.csv \
                -o verbose --stats

# ASCII visualization of partial order
python -m prove -p examples/03_client_server_messages/property.prop \
                -t examples/03_client_server_messages/trace.csv \
                --visualize-ascii

# Generate DOT graph file
python -m prove -p examples/01_single_process_workflow/property.prop \
                -t examples/01_single_process_workflow/trace.csv \
                --visualize graph.dot
```

## ASCII Visualization

The `--visualize-ascii` flag prints a timeline diagram of the partial order,
showing causal relationships between events across processes.

```
         Client                  Server
────────────────────────────────────────────────
(ε = inf)

     iota_c  {idle}          iota_s  {idle}
        (t=0.0)                 (t=0.0)
           │
           ↓
   c_send  {request}
        (t=1.0)
                                   │
                                   ↓
            ╰ c_send ≺ s_recv (VC) ─→
                             s_recv  {busy}
                                (t=2.0)
                                   │
                                   ↓
                        s_process  {processing}
                                (t=3.0)
                                   │
                                   ↓
                           s_send  {response}
                                (t=4.0)
           │
           ↓
            ← s_send ≺ c_recv (VC) ─╯
  c_recv  {satisfied}
        (t=5.0)

────────────────────────────────────────────────
Cross-process orderings:
  c_send ≺ s_recv  (VC)
  s_send ≺ c_recv  (VC)
```

Annotations on cross-process arrows indicate the ordering reason:

| Annotation | Meaning |
|------------|---------|
| `(VC)` | Vector clock ordering (message causality) |
| `(Δt=X.X>ε=Y.Y)` | Timestamp difference exceeds clock skew bound |

## Trace Validator

PROVE includes a standalone trace validator that checks CSV trace files for correctness
before verification. It reports all structural and semantic problems with row-level detail.

### Running the Validator

```bash
python -m prove.utils.trace_validator trace.csv
```

### Example Output

For a valid trace:

```
Validating: trace.csv

No issues found. Trace is valid.

Summary: 0 error(s), 0 warning(s)
```

For an invalid trace:

```
Validating: bad_trace.csv

[ERRORS]
  Row 5 (eid=e3): Duplicate event ID 'e3' (first seen at row 2)
  Row 7 (eid=e5): Timestamp decreased on P1: e4 t=3.0 > e5 t=2.0
  Row 8 (eid=e6): Receive event has own process 'P2' as source

[WARNINGS]
  Row 4 (eid=e2): Proposition '123bad' does not match naming convention [a-zA-Z_][a-zA-Z0-9_'.]*
  1 send(s) from P1 to P2 without matching receive(s)

Summary: 3 error(s), 2 warning(s)
```

Exit codes: `0` = valid, `1` = errors found.

### Validation Rules

The validator checks the following categories:

| # | Category | Severity | What is checked |
|---|----------|----------|-----------------|
| 1 | **File structure** | ERROR | File exists and is readable; CSV has a header row and at least one data row |
| 2 | **Required headers** | ERROR | Headers `eid`, `processes`, `vc`, `timestamp` are present |
| 3 | **Field parsing** | ERROR | `eid` and `processes` are non-empty; `timestamp` is a valid non-negative number; `vc` is parseable (`P:N;...` format) with non-negative components; `event_type` is one of `local`, `send`, `receive` |
| 4 | **Duplicate event IDs** | ERROR | Every `eid` value is unique across the trace |
| 5 | **Process consistency** | ERROR/WARN | Every event's process is in the declared `system_processes` set (if the directive exists); every declared process has at least one event (warning if missing) |
| 6 | **Vector clock keys** | ERROR | Each event's vector clock contains exactly the set of declared processes — no missing or extra entries |
| 7 | **Initial events** | ERROR | Each process has exactly one initial event where `VC[p] = 1` and `VC[q] = 0` for all other processes `q` |
| 8 | **Intra-process ordering** | ERROR | Within each process, `VC[p]` increments by exactly 1 between consecutive events; timestamps are non-decreasing |
| 9 | **Vector clock correctness** | ERROR | For local/send events, only the own-process VC component changes (others stay the same); for receive events, no VC component decreases compared to the previous event on the same process (merge rule) |
| 10 | **VC–timestamp consistency** | ERROR | If event `e` causally precedes `f` by vector clock (`VC(e) < VC(f)`), then `t(e) < t(f)` |
| 11 | **Message event fields** | ERROR | Send events specify a `msg_partner` that is a known process and is not the sender's own process; same for receive events (source must differ from receiver) |
| 12 | **Message pairing** | ERROR/WARN | Receives without a matching send are errors; sends without a matching receive are warnings (the trace may be partial) |
| 13 | **FIFO ordering** | ERROR | For each (sender, receiver) pair, messages are received in the same order they were sent |
| 14 | **Proposition naming** | WARN | Proposition names match the pattern `[a-zA-Z_][a-zA-Z0-9_'.]*` |

## Python API

```python
from pathlib import Path
from prove.core.monitor import EPLTLMonitor
from prove.parser.formula import parse_formula

# From files
monitor = EPLTLMonitor.from_files(
    property_file=Path("formula.prop"),
    trace_file=Path("trace.csv"),
    epsilon=2.0,
)
result = monitor.run_from_trace()

# Programmatic
formula = parse_formula("done -> (confirmed S ready)")
monitor = EPLTLMonitor(
    formula=formula,
    processes={"P1", "P2"},
    epsilon=2.0,
)
result = monitor.run(events)

print(result.satisfied)   # True/False
print(result.verdict)     # Human-readable verdict
print(result.statistics)  # Verification statistics
```

## Development

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=prove --cov-report=html

# Run specific tests
pytest tests/unit/test_vector_clock.py -v

# Format code
black prove/ tests/
isort prove/ tests/
```

Python 3.10+ required. Dependencies: `sly` (parser), `graphviz` (optional, visualization).

## Project Structure

```
prove/
├── cli.py                   # Command-line interface
├── core/                    # Core monitoring engine
│   ├── vector_clock.py      # Fidge-Mattern vector clocks
│   ├── event.py             # Event representation
│   ├── partial_order.py     # Partial order computation
│   ├── frontier.py          # Frontier (global state)
│   ├── cut.py               # History-closed event sets
│   ├── sliding_window.py    # Sliding window graph
│   ├── summary.py           # EPLTL summary evaluation
│   ├── monitor.py           # Main monitor orchestration
│   ├── clock_drift.py       # Epsilon-based ordering
│   └── message_queue.py     # Message queue tracking
├── parser/                  # Formula parsing
│   ├── lexer.py             # Lexical analyzer
│   ├── grammar.py           # EPLTL grammar (SLY-based)
│   ├── ast_nodes.py         # AST node definitions
│   └── formula.py           # Formula utilities
└── utils/                   # Utilities
    ├── trace_reader.py      # CSV trace file parser
    ├── trace_validator.py   # Comprehensive trace validator
    ├── logger.py            # Structured logging
    └── visualization.py     # Graph visualization
```

## References

> Doron Peled et al., *"Runtime Verification of Linear Temporal Properties
> over Partial Order Executions."*

## License

See [LICENSE](LICENSE) file.
