# Native training CPU profile

## ControllerInstance::step

**Current:** the 2026-09-14 capture attributes 91.06% of worker user-space CPU
samples to `mc_control::MCGlobalController::run()`. Native input marshalling is
1.24% and output extraction is 1.05%. The main measured costs are inside the
controller, particularly task/constraint preparation and robot kinematics.

| Inclusive function | Worker CPU samples |
| --- | ---: |
| `ControllerInstance::step` | 93.32% |
| `mc_control::MCGlobalController::run` | 91.06% |
| `mc_solver::TasksQPSolver::runOpenLoop` | 61.41% |
| `tasks::qp::QPSolver::preUpdate` | 38.87% |
| `mc_rbdyn::Robot::forwardKinematics` | 24.04% |
| `tasks::qp::TrajectoryTask::update` | 20.10% |
| `tasks::qp::CollisionConstr::update` | 13.03% |
| `tasks::qp::QLDQPSolver::solve` | 10.85% |
| `mc_control::MCController::runObserverPipelines` | 8.69% |
| `Walking_controller::run` | 4.96% |
| `ControllerInstance::apply_input` | 1.24% |
| `ControllerInstance::apply_output` | 1.05% |

These are inclusive percentages: callers include their callees, and rows must
not be added. `preUpdate` includes trajectory and collision updates. Its 38.87%
is substantially larger than the numerical QLD solve's 10.85%. `ql0002_` alone
accounts for 10.82% self time. Collision geometry and repeated kinematics are
promising places to inspect before changing solver algorithms.

The worker executable's own instructions account for approximately 0.68% of
worker samples, summing the rounded leaf rows; calls it makes into libraries
are counted in those libraries. Nanomsg accounts for approximately 0.05% leaf
time. This does not measure blocked IPC time or prove that the process topology
is optimal. Kernel execution, scheduling delays, GPU execution and blocked
time are outside this user-space CPU profile.

**Re-measure if:** controller tasks, collision pairs, robot, environment/worker
counts, process/thread configuration, native code or installed libraries change.

**History:**
- 2026-09-14 — restarted the user's configuration in `mc_mjlab_training:2.1`:
  HRP5P/LogisticController_ismpc residual-balance position control, 512
  environments, 64 workers (8 controllers each), 15 iterations, TensorBoard,
  run name `cpp-profile-15`, trainer PID `1730917`. The previous trainer and
  its workers had already exited by restart time; no kill was needed.
- Recorded `cpu-clock:u` at 99 Hz with 8192-byte DWARF stack samples from the
  trainer and every live worker. Capture ended at 11:31:59 JST; first/last
  sample timestamps were `259634.947116` / `259665.403562`, a 30.456446-second
  span during the first rollout after controller initialization. There were
  58,184 samples and zero lost samples: 52,820 worker samples and 5,364 samples
  from trainer-process threads. Sample periods total 533.5353482 worker CPU
  seconds and 54.18181764 trainer-process CPU seconds; these aggregate across
  cores and are not elapsed time.
- Machine: Ryzen 9 9950X3D, 32 logical CPUs, RTX 5080. Native build:
  `Release`, `-O3 -DNDEBUG`, branch HEAD
  `0f1e8bce201142960f629d713143aaac12f2a7a8` plus the existing uncommitted
  logging edits. No controller code or training hyperparameters were changed
  for the capture. The run directory contains the startup Git diff and normal
  controller-provenance snapshots.
- First iteration: collection `99.97525143623352 s`, learning
  `0.14902186393737793 s`. Iteration 2: collection `79.25883960723877 s`,
  learning `0.10346460342407227 s`; cumulative falls, collapsed episodes,
  controller failures and worker failures were all zero at that heartbeat.
  The first iteration includes warmup and profiling overhead; this is not a
  controlled throughput comparison against earlier runs.

## OpenMP barrier waiting

**Current:** in the trainer's `train` thread-name group, leaf CPU samples are
86.40% `gomp_barrier_wait_end` and 3.15% `gomp_team_barrier_wait_end` in PyTorch's
bundled `libgomp.so.1`: 89.55% combined. This is on-CPU barrier waiting, not
89.55% of total training elapsed time. Workers account for most aggregate CPU
time in this capture.

The matched experiment this section asked for has been run: see
[TORCH_CPU_THREADS](#torch_cpu_threads). The
trainer's Python/CUDA ancestry is mostly absent from the recovered call stacks;
its leaf symbols remain available, but this capture cannot locate every
barrier's originating Python operation.

**Re-measure if:** PyTorch CPU thread count, OpenMP waiting policy, tensor
placement, worker count or rollout operations change.

**History:** 2026-09-14 — identified from the same 58,184-sample capture.
2026-11-17 — the spin-waiting was confirmed as a throughput cost and removed by
`TORCH_CPU_THREADS`.

## TORCH_CPU_THREADS

**Current:** `1`, set with `torch.set_num_threads` in
`McRtcResidualActionBase._start_controllers`, so training, play and every
script that builds the action term get it. PyTorch otherwise starts 16 intra-op
threads on this machine; between the few CPU tensor operations of a control
tick they spin-wait at OpenMP barriers and take CPU time from the controller
workers, which are the critical path.

Real training, `Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Control`,
256 environments, 64 workers, seed 42, five iterations of 64 steps, TensorBoard
logger. Steps per second as rsl_rl prints them, per iteration:

| arm | it 0 | it 1 | it 2 | it 3 | it 4 | wall for 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default threads, run 1 | 820 | 1095 | 1097 | 1212 | 1301 | 75 s |
| default threads, run 2 | 821 | 1090 | 1089 | 1177 | 1275 | 76 s |
| `OMP_NUM_THREADS=1`, run 1 | 894 | 1236 | 1291 | 1342 | 1494 | 67 s |
| `OMP_NUM_THREADS=1`, run 2 | 873 | 1234 | 1227 | 1355 | 1537 | 68 s |
| this constant, run 1 | 909 | 1251 | 1234 | 1342 | 1481 | 67 s |
| this constant, run 2 | 893 | 1224 | 1232 | 1335 | 1470 | 68 s |

Over iterations 1-4 the default arms average 1167 steps/s, the environment
variable 1340 and the constant 1321: about +13% to +15%. No worker or
controller failure was logged in any arm.

The mechanism is spin-waiting, not the thread count as such:
`scripts/benchmark_control_tick.py` with 30 workers measured 1745 and 1732
steps/s at one thread, 1701 and 1732 at two, 1715 and 1688 at four, and 1746
and 1793 with all 16 threads under `OMP_WAIT_POLICY=passive`. One thread is the
setting that needs no environment variable.

**Re-measure if:** a task starts doing real CPU tensor work in the trainer
process (a CPU policy, CPU-side observation processing), the PyTorch build
changes its OpenMP runtime, or the machine changes.

**History:**
- 2026-11-17 — measured on the Ryzen 9 9950X3D / RTX 5080 box while two
  held-out qualification jobs (8 controller workers, GPU shared) ran in the
  background throughout, so absolute rates are low; arms were interleaved and
  each repeated twice.
- 2026-12-16 — re-measured with `scripts/benchmark_control_tick.py` on the same
  box after the Ubuntu 24 move (Python 3.12.3, PyTorch 2.13.0+cu130), otherwise
  idle: 256 environments, 64 workers, zero actions, 150 policy steps after 10 of
  warmup, no reset in the window, `nice -n 10` on CPUs 0-14,16-30, five
  interleaved repeats per arm. HRP5P control: 1812 steps/s at 16 threads, 2036
  at one, paired gain +12.3% (95% CI ±3.3). G1 credit-walk: 2056 and 2389,
  +16.3% (±7.1). One thread won all ten pairs. Median dispatch-to-collect
  latency fell from 8.64 to 7.40 ms and from 7.42 to 6.12 ms. Real training was
  not repeated; its PPO updates should dilute the gain.

## benchmark_control_tick.py

**Current:** `scripts/benchmark_control_tick.py` builds any registered task,
steps it with zero actions and splits each control tick's wall time by phase:
`collect_wait` (blocked on the workers), `dispatch`, `state_download`,
`output_upload`, `sim_step` and the remainder. It synchronizes the GPU after
`sim_step` so that phase owns its own GPU time; `--no-sync` drops that and
moved total throughput by under 2% (1450/1431 synced against 1479/1453).

At 256 environments, 64 workers, 16 PyTorch threads, Locomanip study control
task, 60 measured policy steps after 10 of warmup, no reset in the window:

| phase | ms per control tick | share |
| --- | ---: | ---: |
| `dispatch` | 5.76 | 34.2% |
| other (managers, Python) | 3.58 | 21.3% |
| `sim_step` (two substeps) | 3.30 | 19.6% |
| `collect_wait` | 2.53 | 15.1% |
| `state_download` | 1.44 | 8.5% |
| `output_upload` | 0.22 | 1.3% |
| total | 16.84 | 1520 steps/s |

`dispatch` is not 64 slow sends: it is the main thread being preempted by the
workers it has just woken. `dispatch` plus `collect_wait` stays near constant as
the worker count changes, and the controller round (dispatch plus the
dispatch-to-collect latency) is 12.6-16 ms of the tick in every arm. The
simulation side fits inside that round, so the controllers set the tick.

Worker count and pinning, same conditions, two rounds each, steps per second:

| arm | round 1 | round 2 | `dispatch` ms | `collect_wait` ms |
| --- | ---: | ---: | ---: | ---: |
| 64 workers | 1444 | 1415 | 5.89 | 2.46 |
| 32 workers | 1489 | 1455 | 3.85 | 4.48 |
| 30 workers | 1472 | 1466 | 3.66 | 4.99 |
| 16 workers | 1347 | 1332 | 1.84 | 9.35 |
| 16 workers, pinned to CPUs 0-15 | 1287 | 1317 | 0.31 | 11.26 |
| 32 workers, pinned to CPUs 0-31 | 1403 | 1367 | 1.08 | 7.61 |
| 28 workers, pinned to 2-15,18-31 | 1370 | 1323 | 1.09 | 8.36 |
| 64 workers, one PyTorch thread | 1681 | 1657 | 4.86 | 2.20 |
| 30 workers, one PyTorch thread | 1764 | 1719 | 2.46 | 4.30 |

The phase columns are round 1. Fewer workers than 64 is worth at most a few
percent and pinning loses a few, so `NUM_WORKERS` was left alone. With 16
pinned workers, 16 controllers each, the dispatch-to-collect latency was
16.3 ms: about 1.0 ms per Locomanip controller step under this background
load, against the 0.41 ms measured for `LogisticController_ismpc` in
[controller-timing.md](controller-timing.md#controller_timeout_ms). At that
cost 256 controllers need about 16 ms of 16-core time per tick, so the pool is
near the machine's ceiling and the remaining lever is the controller's own
cost.

**Re-measure if:** the machine is idle (every number here was taken beside two
qualification jobs), the controller, worker count or environment count
changes, or the IPC wake-up path changes.

**History:**
- 2026-11-17 — added; all runs on the Ryzen 9 9950X3D / RTX 5080 box with two
  held-out qualification jobs (8 controller workers, GPU shared) in the
  background.

## Profiling artifacts

**Current:** artifacts are stored with the run at
`logs/rsl_rl/Mc-Mjlab-Residual-Balance-Logisticcontroller-Ismpc-Hrp5P-Position/2026-09-14_11-30-33_cpp-profile-15/native-profile/`:

- `training-perf.data`: original approximately 488 MiB recording.
- `workers-self.txt`, `workers-inclusive.txt`, `trainer-self.txt`,
  `trainer-inclusive.txt`: perf tables filtered by command name and normalized
  to that group's samples, with inline expansion disabled.
- `perf-tables.json`: machine-readable versions of those tables; authoritative
  source for the percentages above.
- `stacks.folded`, `summary.json`, `analyze.py`, `reports.py`: recovered stack
  export, process totals and reproducible analysis helpers. Folded stacks omit
  samples with no recovered frames and should not replace the perf leaf tables.
- `perf.data`: the earlier, unusable capture of the interrupted run, containing
  one CUDA background-thread sample. It is not used in any result above.

Capture command, with `profile_pids` containing the trainer and 64 live workers:

```sh
perf record -e cpu-clock:u -F 99 --call-graph dwarf,8192 \
  -p "$profile_pids" -o training-perf.data -- sleep 30
```

From the repository, rerun either analysis helper with `uv run --no-sync python`
and its full path. The helpers resolve input files beside themselves.

| Captured input | SHA-256 |
| --- | --- |
| Installed worker executable | `36b38ddde9ad4052b9a395b2748fd9d5518623afa8f7d2a45c85e9aca5c7cf01` |
| Installed Python extension | `dfc3833eb382b4f7294f1f326f7b6f4b9051d76b500fd438802948f30b24b388` |
| Project mc_rtc YAML | `dbefb7e305e95a9eb61bc89f49615099d634ffe896d1c1596d5484916c2ddee5` |
| User mc_rtc YAML | `6ab47211a23d5a66e25dccc699ce9b6d0d49fd1f4f7762613595f99629254d05` |
| Installed LogisticController_ismpc YAML | `d242025866628dcc745bf07719f9d8f789b33caa0c8077d1c79f6af774ce0c2b` |

**Re-measure if:** artifacts are removed or their binary/configuration identity
no longer matches the workload under discussion.

**History:** 2026-09-14 — recording and tables retained under the profiling run.
