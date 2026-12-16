# Residual locomanip implementation and training campaign

## Progress ledger

Implementation status and experimental outcome are independent. All timestamps
use Asia/Tokyo (UTC+09:00). Raw traces and checkpoints stay outside Git.

| Stage/substep ID | Status | Implementation/validation evidence | Experiment outcome | Artifacts | Next action/blocker | Last updated |
| --- | --- | --- | --- | --- | --- | --- |
| S0 plan | complete | Complete approved plan transcribed before source changes; commit containing this entry | not measured | this document | Freeze references | 2026-10-26 14:20 +09:00 |
| R1 review corrections (S2/S4/S8/S10) | complete | `df799f8`, `0f3f29a`; targeted/full Python tests, 17 native tests, lint, architecture and strict prose passed; four archived probes repaired | same-batch 14,305 frames; reordered 14,300 per arm: exact noise agreement; all six outcomes agree | `review-reanalysis/`, `review-noise/`, `review-noise-reordered/`, `review-noise-repeatability.json` | Use corrected evaluator for training validation | 2026-10-27 09:02 +09:00 |
| S1 references | complete | Inventory frozen at `f577463`; `original`, `no_magnitude` (study control) and `arms_2x` (production) all load through the provenance-checking runner; no reference unavailable | nominal: each completes 600-650 kg, fails 700+ | `references.json`, `phase-nominal/` | none | 2026-10-26 16:58 +09:00 |
| S2 qualification | complete | Mass dtype fix `bb98c3b`; `compare_study_runs.py`; six zero sources over batch 6/reversed batch 3 with recycled partial resets | zero vs zero: no outcome disagreement; spreads 0.0135 m, 0.04 s | `zero-smoke/`, `zero-reordered/`, `zero-plain-timed/`, `zero-repeatability.json` | Validation/held-out cohorts once candidates exist | 2026-10-26 15:20 +09:00 |
| S3 PD telemetry | complete | `pd_telemetry` `f963cb2`: motor table and chain trajectory identical, stepped-only samples, partial resets (7 tests) | live: no outcome disagreement, spread 0.017 m; +3% step time; rate traces sum exactly | `zero-telemetry/`, `zero-telemetry-rate/` | Used by S4 | 2026-10-26 15:20 +09:00 |
| S4 phase diagnosis | complete | Corrected `df799f8` reports: nominal 192, encoder 216, encoder-650 36 episodes; one retained trace per outcome | combined -1: nominal 12/12 complete, encoder 22/24 complete with two controller failures; earlier universal completion claim withdrawn | `review-reanalysis/`; original raw traces preserved | Negative arm/waist direction remains useful; all failures count in selection | 2026-10-26 20:27 +09:00 |
| S5 focused exploration | active | Arms-waist negative screen complete; coordinated completed 2,000 iterations; seven complete validation cohorts | all seven coordinated checkpoints evaluated so far fail completion/failure gates; later checkpoints pending | Both action-space campaign directories | Finish coordinated validation queue before final screen verdict | 2026-10-30 10:25 +09:00 |
| S6 observation history | active | history-10/20 `6287f6f`; live family smoke: both build, recycle and match zero at level 0 (0.0042 m, 0.06 s); `model_1180` rejected | not trained | `history-smoke/` | Train in S9 items 4-5 | 2026-10-26 20:27 +09:00 |
| S7 objective audit | rejected (current evidence) | `059681f`; audit of 541 matched failure/success pairs from S4 nominal | current defect 354/541 (discounted); candidate leaves 312/541, 0/541 only without residual costs | `phase-nominal/objective.json` | Re-run when learned policies complete heavy loads | 2026-10-26 16:55 +09:00 |
| S8 robustness/transitions | active | scenarios `97244ba`; worker replacement and handover passed; `df799f8` restores first-step QP failures and keys noise by condition/time | installed-gain sensitivity motivates later tests; old noisy comparisons are sensitivity observations, not matched evidence | `scenario-smoke/`, `sensitivity/`, `worker-replacement/`, `review-noise/` | Robustness training branches depend on S9 validation | 2026-10-26 20:27 +09:00 |
| S9 campaign | active | Historical control reused; arms-waist screen complete; coordinated training complete, seven of ten validations finished | no eligible coordinated checkpoint so far | Both campaign status files and preserved reports | Finish coordinated queue; history-10 remains next independent variant | 2026-10-30 10:25 +09:00 |
| S9.1 seed-42 control | complete | Existing original run accepted; model_1180 provenance and policy interface validated; saved training contract identical to the duplicate | baseline available; not a new improvement experiment | October 21 run, `reused-control.json` | Reuse frozen model_1180 for variant comparisons | 2026-10-27 16:10 +09:00 |
| S9.1a duplicate attempt | skipped | Stopped per user direction after iteration 1708; latest saved checkpoint 1700; coordinator/evaluator/worker group stopped | checkpoint 200 rejected; interrupted checkpoint 400 is not measured | `campaign-control-s42/status.json`, preserved snapshots and raw results | No queued duplicate-control evaluations | 2026-10-27 16:10 +09:00 |
| S9.2 arms-waist | complete | Source `4fde1ed`; 2,000 iterations / 32,768,000 transitions; ten complete validation reports / 9,600 episode records; training exit 0 and no missing evaluations | rejected: every evaluated checkpoint has lower completion with negative paired CI and more failures | `campaign-arms-waist-s42/`; final model_1999 | Preserve negative result; continue independent coordinated variant | 2026-10-29 10:15 +09:00 |
| S9.2n arms-waist follow-ups | skipped | No eligible interval in any of ten scheduled reports; all failure/completion gates fail | neighbour rule not triggered; no held-out/replication or combined-history branch for this rejected component | Reports 200-1999 | Other unmeasured checkpoints remain unmeasured; no claim about all saved snapshots | 2026-10-29 10:15 +09:00 |
| S9.3 coordinated | active | Source `fe7c6a7`; completed 2,000 iterations / 32,768,000 transitions at 18:27 October 29; final checkpoint finite; validations through 1400 complete | every evaluated checkpoint has lower completion with negative paired CI and more failures; no promotion | `campaign-coordinated-s42/`; model_1999 | Validation-1600 active (352/960 records), then 1800/1999 | 2026-10-30 10:25 +09:00 |
| S9 credit candidate | held-out and nominal measured | [Frozen candidate](#frozen-candidate): held-out and nominal against `model_1180` and zero residual with PD telemetry | held-out +0.467 [0.451, 0.482] vs `model_1180`, +0.551 [0.536, 0.565] vs zero; nominal 480/480 completed; criteria 1, 3, 4, 5, 6 pass, 2 except brief held-out wrist saturation in 2 draws at 550 kg | `campaign-credit-s42/{held-out,nominal}-1999{,-zero}`, `figures-held-out/` | Decide criterion 2, then the final verdict; optional new-build rerun of validation-1999 | 2026-11-18 +09:00 |
| S10 identification | active | `mc_mjlab.identification` `57c92d8`: shared log, fits within synthetic tolerances (6 tests), robot-only hashed calibration gate | simulator 700 kg trace fitted on first half, held-out RMSE recorded; no robot data | `identification/zero-700-fresh.json` | Calibration procedure note; robot data external | 2026-10-26 15:55 +09:00 |

## Planned configuration checklist

**Current:** Snapshot checked against run status files and TensorBoard at
2026-10-30 10:24 +09:00. This enumerates the original **13 training slots**;
conditional slots are upper bounds, not commitments to launch every branch.
Reusing the seed-42 control and rejecting the objective branch reduce new
training work. No candidate has been promoted. Implementation, smoke checks,
training completion and policy improvement are different statuses.

Dependencies below are implementation prerequisites or scientific admission
gates. Serial run order alone is not an evidence dependency: coordinated actions
do not require a positive arms-waist result, and either history variant can be
tested independently of action-space results or the other history length.

| Slot / stage | Configuration | Seed | Rationale | Dependency | Already run? | Current disposition / next gate |
| --- | --- | --- | --- | --- | --- | --- |
| 1 / S9.1 | Original-scale full-action control (35 residual outputs) | 42 | Anchor safety/completion comparisons without repeating an identical seed/configuration. | S1 matching training contract and controller provenance; S2 matched-condition evaluator. | Existing historical run adopted; frozen model_1180 | Control available; exact saved training contract matches. Do not retrain seed 42. |
| 2 / S9.2 | Individual arms/waist residuals (13 outputs) | 42 | Concentrate exploration on joints with measured authority while other joints follow mc_rtc. | S4 authority groups; S5 action mapping, joint costs and zero-equivalence checks; control/evaluator available. | Yes: 2,000 iterations and all ten scheduled validations | Completed negative screen; every tested checkpoint fails promotion gates. |
| 3 / S9.3 | Coordinated arms/waist (two policy outputs expanded to 13 joints) | 42 | Reduce exploration dimensions through a shared arm request and shared waist request. | S4 measured joint basis; verified grouped expansion, original scales/bounds and expanded costs; control/evaluator. No positive slot-2 result required. | Training complete: 2,000 iterations; seven of ten validations complete | All seven evaluated checkpoints rejected; validations 1600/1800/1999 remain. |
| 4 / S6 | Full-action control with 10-frame continuous observation history | 42 | Supply about 0.2 s of coherent motion history to infer dynamics/load effects without exposing privileged payload information. | S6 noise-before-history, shared actor/critic ordering and partial-reset checks; control/evaluator; train from scratch. | No training; implemented and live history/reset smoke tested | Train from scratch after coordinated screen. |
| 5 / S6 | Full-action control with 20-frame continuous observation history | 42 | Test whether about 0.4 s of context helps more than the shorter history, as an isolated change. | Same S6 history/reset/interface checks and control/evaluator. Does not require history-10 to succeed. | No training; implemented and live history/reset smoke tested | Train from scratch after history-10. |
| 6 / S6 | At most one action-space + history combination | 42 | Test whether independently useful exploration and temporal-context changes combine beneficially. | An action variant and a history variant must each show useful isolated validation results; freeze the admitted combination before training. | No | Conditional on independently useful action and history results. Rejected arms-waist component is not admitted; coordinated remains undecided. |
| 7 / S7 | Replace DCM reward with is_alive weight 1.0; keep other costs | 42 | Correct a measured objective-ranking defect using one simple replacement while retaining safety costs. | Consistent measured ranking defect and successful replay ranking safe motion above failure/low-motion alternatives. Replay gate currently fails. | No training; recorded-trajectory reward audit run | Skipped/rejected: candidate still misranks successful/failing motion. No reward-training configuration admitted. |
| 8 / S8 | Robustness training for one isolated measured failure mechanism | 42 | Improve tolerance to a demonstrated sensitivity while identifying which perturbation causes the effect. | S8 isolated sensitivity evidence, perturbation/reset validation and frozen nominal configuration; preserve nominal rehearsal. | No training; sensitivity diagnostics run | Conditional; mechanism and training configuration not yet selected. Preserve nominal rehearsal. |
| 9 / S8 | Robustness training with a supported perturbation mixture | 42 | Extend measured robustness to a justified combination without losing nominal safety. | Evidence of useful isolated robustness, independently supported mixture settings and nominal rehearsal/safety checks. | No | Conditional on evidence supporting the isolated mechanism and mixture; configuration not yet selected. |
| 10 / S9 | Replicate selected candidate | 43 | Check that seed-42 benefits persist under a different training seed. | Select and freeze a useful seed-42 configuration and checkpoint-selection rule; pair with seed-43 control. | No | No candidate selected; requires a useful seed-42 configuration. |
| 11 / S9 | Control replication | 43 | Measure baseline training variation for a matched comparison with the candidate. | Candidate selected for replication; frozen original-scale control configuration and common budget; pair with slot 10. | No | Paired replication stage after candidate selection. |
| 12 / S9 | Replicate selected candidate | 44 | Test whether the same improvement survives a second additional training seed. | Same frozen candidate and selection rule as slot 10; pair with seed-44 control. | No | Same selection dependency; distinct training seed. |
| 13 / S9 | Control replication | 44 | Provide the corresponding baseline and safety comparison on the second additional seed. | Candidate selected for replication; frozen control/common budget; pair with slot 12. | No | Paired replication stage after candidate selection. |

The additional duplicate-control **attempt** (`campaign-control-s42`) is not
another planned configuration: it repeated slot 1, stopped per user direction
at logged iteration 1708, latest saved checkpoint 1700. Its completed
validation-200 and partial validation-400 remain preserved. It is not running
and is not a successful improvement. Keep it in the compute/attempt ledger;
do not spend a freed slot on another unplanned branch.

Evidence for training status:

- Adopted control: `logs/locomanip-study/reused-control.json`, model_1180 from
  the historical `2026-10-21_10-52-44_push-friction` run. Logged through 1479,
  latest available saved checkpoint 1460; not a completed 2,000-iteration run.
- Completed arms-waist: `logs/locomanip-study/campaign-arms-waist-s42/status.json`,
  source `4fde1ed`, training exit 0, final model_1999, validations
  200/400/600/800/1000/1200/1400/1600/1800/1999 all complete and negative.
- Running coordinated: `logs/locomanip-study/campaign-coordinated-s42/status.json`,
  source `fe7c6a7`, seed 42. Training completed its 256-environment,
  64-step, 2,000-iteration budget, saves every 20. The coordinator/evaluator
  remains in tmux `mc_mjlab_training:2.1`, draining validations: seven complete,
  validation-1600 active with 352/960 records.
- History implementation/live smoke: `history-smoke/` and S6 records below.
  These contain constant-action/zero-equivalence rollouts, not learned history
  checkpoints. No campaign run for history, combinations, reward, robustness or
  seeds 43/44 exists at this inspection.

Evaluation/reference configurations are tracked separately from training:

| Planned evaluation configuration | Rationale | Dependency | Already run / evidence | Remaining limitation |
| --- | --- | --- | --- | --- |
| Zero residual; original model_1180; no-magnitude-cost model_1660; 2x-arm model_1280 | Separate learned-policy effects from zero residual and retain historical reward/authority comparisons. | S1 checkpoint identity, matching configuration and enforced controller provenance. | Reference loads and phase probes complete (`references.json`, corrected phase reports) | Historical comparisons only; no new no-cost or scale-increase training branch is planned. |
| Nominal and encoder-draw cohorts; fresh/recycled episodes | Measure completion, bias sensitivity and episode-lifecycle effects on identical inputs. | S2 keyed conditions, repeatability, reset/retry/statistics checks; freeze an eligible candidate before held-out evaluation. | Phase probes and matched validation cohorts run | Held-out cohorts remain deferred until an eligible candidate is frozen. |
| Constant arm/waist/combined requests at -1/-0.5/+0.5/+1 | Identify useful joint groups/directions and phase-resolved failure onset before choosing action variants. | S3 torque-equivalent PD telemetry; S4 fresh controller readouts, correct trace-attempt selection and column metadata. | Nominal/encoder phase probes and corrected reports run | Positive branches dropped after nominal failures; diagnostic action requests are not training configurations. |
| PD telemetry on/off; zero-action mapping; handover and worker replacement | Verify observation/actuation fidelity, zero equivalence and controller fault containment. | Instrumented actuator and action mappings implemented; controlled reset/handover/worker-failure harness. | Live mechanism checks run (`zero-telemetry*`, `s5-mapping`, `handover`, `worker-replacement`) | These establish mechanisms/containment, not policy improvement. |
| Encoder bias and actor white noise, separately and together | Distinguish persistent encoder error, per-step observation noise and their interaction. | Typed S8 scenarios, condition/channel/time-keyed noise and partial-reset isolation. | Encoder draws extensively evaluated; historical white-noise sensitivity runs exist | Combined encoder+white live test not recorded; corrected keyed white-noise live revalidation remains pending. Old white-noise comparisons are not matched-noise evidence. |
| Velocity bias: +/-0.02 and +/-0.05 m/s, each axis | Measure sensitivity to persistent velocity-estimation offsets. | S8 persistent per-row bias, declared actor corruption and matched nominal controls. | x +/-0.05 run (`scenario-smoke`, `sensitivity`) | +/-0.02 and remaining axes not run. |
| IMU mounting rotation: +/-1 and +/-2 degrees, roll/pitch | Test a consistent mounting/frame error across affected observation channels. | S8 consistent rotation implementation and interface/reset validation. | Pitch +/-2 run | Roll +/-1/2 and pitch +/-1 not run. |
| Correlated velocity error: 0.02/0.05 m/s RMS, 0.1/0.5 s correlation | Test temporally correlated estimator error beyond independent white noise. | Keyed correlated-noise process, verified RMS/correlation and per-row episode clocks. | 0.05 m/s, 0.5 s run; corrected keyed-noise/reordered live check passed (`review-noise*`) | Other RMS/correlation combinations not run. |
| Installed PD gains: x0.9/x1.1 | Measure sensitivity to actuator gain uncertainty using the installed reference gains. | Immutable installed gains captured after action initialization; one-time scaling and reset checks. | Both sensitivity settings run | No robustness training admitted yet. |
| Additional actuator delay: 2/4/10 ms | Quantify sensitivity to extra actuator latency while retaining controller pipeline delay. | Delay model/target-order validation; original asynchronous controller delay intact. | 10 ms run | 2/4 ms not run. |
| Foot friction: x0.9/x1.1, separately from cart friction | Isolate support/contact sensitivity from cart resistance. | Correct foot/floor contact parameters, matched conditions and isolated perturbation. | Both foot settings run | No friction robustness training admitted. |
| Cart friction: x0.9/x1.1, separately from foot friction | Isolate cart-motion resistance from foot traction. | Correct cart contact-pair parameters and matched isolated perturbation. | Cart x0.9 run | Cart x1.1 not run. |
| Synthetic/simulation identification and opt-in calibration checks | Validate dynamics-analysis tools and prepare measured lag/compliance models. | S10 timestamp/frame/unit/joint-order log contract, synthetic/held-out fit checks; verified robot calibration before enabling models. | Synthetic fits and simulator trace analysis run; calibration validity tests passed | Robot-data calibration unmeasured; lag/compliance disabled without verified calibration. Physical trials are not required. |

**Re-measure if:** another run is launched/completed, a conditional branch is
admitted/rejected, or provenance/configuration changes. Run status files are the
live source; refresh this snapshot at each milestone. JVRC1 receives
compatibility checks, not a separate training campaign; frozen locomanip_safety
remains unchanged.

**History:** This checklist consolidates the approved plan and its dated
control-reuse amendment. It does not add configurations or change promotion
criteria. Two new full training budgets are complete (arms-waist, coordinated);
the coordinated evaluation queue remains active. One duplicate control attempt
was cancelled.
Rationale/dependency columns distinguish each hypothesis from its prerequisites;
they do not turn serial scheduling into a requirement for a positive prior result.

## Decisions and starting evidence

**Current:** Optimize safe completion under heavy payloads. Safety precedes
capacity, reward and tracking. HRP5P position-residual locomanip is the campaign
task; JVRC1 gets compatibility checks only. Walking must be preserved. Precise
cart placement remains diagnostic. Use original hardware-derived scales and
magnitude/rate costs of -0.05 for the study control; preserve production
registration, existing task IDs, supported checkpoints, provenance enforcement
and the frozen `locomanip_safety` task. Keep the 2x-arm checkpoint as a reference;
further scale increases are not planned.

**Re-measure if:** controller, robot, gains, dependency, actuator, observation or
evaluation semantics change. Historical references require their matching
configuration and original provenance; never bypass provenance enforcement.

**History:**
- 2026-10-26 — approved campaign transcribed here. October 26 measurements in
  [locomanip.md](locomanip.md#residual_scale_gains) found improved DCM from
  doubled arm authority without establishing a completion improvement. Preserve
  the original measurements and sample sizes in that topic note.

The eight incorporated ideas are focused exploration, coherent observation
history, exact pre-clamp PD telemetry, phase-resolved diagnosis, outcome-based
qualification, isolated robustness tests, transition/reset validation and
preparation for hardware dynamics identification. Physical trials are not
required; missing hardware data remains explicitly unmeasured.

## Record keeping and execution rules

Update the opening ledger after each implementation substep, validation result,
launch, completion, blocker or direction change. Commit updates with each source
milestone or result record. Before ending a session record the exact next action
and running tmux jobs. A stage exits only with evidence for its exit conditions;
implemented code alone is not a policy improvement. A skipped branch cites the
decision rule and measurement that made it unnecessary. Preserve rejected
hypotheses and identify what changed before a retry. Amendments are dated, name
affected stages, and retain original decisions in History.

Every experiment entry records hypothesis/single intended change; control and
hard constraints; exact command and source revision; configuration/provenance
hashes and seed; run directory and tmux location; checkpoint IDs and hashes;
budget and actual progress; evaluation conditions and sample sizes; exclusions,
uncertainty and artifacts; verdict and next action. Long runs also record launch
configuration, milestones, latest inspected checkpoint and next evaluation point.
Use Current / Re-measure if / History for measurement notes. Link topic notes
instead of duplicating conflicting conclusions.

Commit every source/configuration dependency before dependent runs. Leave the
machine-local `[tool.uv.sources]` override uncommitted. Use `uv run`; launch long
jobs in tmux, reusing existing sessions/windows where available. Use generated
task IDs from `list-envs`, never hand-assemble them. Run targeted checks while
developing, then applicable Python/native, lint/type, prose and generated
architecture checks. Account for pre-existing diagnostics explicitly.

## S0 — Commit the complete plan

Create this authoritative document and link it from `docs/README.md`. Include
decisions, interfaces, stages, dependencies, budgets, scenarios and promotion
criteria. Exit: plan and initial ledger committed before source changes or runs.

## S1 — Freeze references

Record repository/dependency revisions, installed/user controller configurations,
controller binaries, PD gains and effective configurations. Identify and hash
zero-residual baseline, original-scale `model_1180`, no-magnitude-cost
`model_1660`, and 2x-arm `model_1280`. Build the original-scale study control
without changing production registration. Load historical checkpoints only with
matching configuration; mismatched provenance makes a reference unavailable
until restored. Update [Leo review notes](leo-mjlab-review.md) with the newly
reviewed range and this campaign link. Exit: reproducible references, explicitly
documenting unavailable inputs.

## S2 — Qualification before training variants

Extend the matched-condition evaluator with a public interface taking independent
candidate/reference task and checkpoint identifiers, a cohort definition and an
output directory. Output cohort manifest, episode records, summaries, optional
traces and qualification verdict. Run separate environments for different action
dimensions; condition IDs match exogenous inputs independently of row ordering
and batch size.

Full mass grid (kg): **400, 450, 500, 550, 600, 625, 650, 675, 700, 725, 750,
775, 800, 850, 900**. Transition subset: **600–800 in 25 kg increments**.
Validation: seeds **1001–1002**, **8 distinct encoder draws per mass and seed**.
Final held-out: seeds **2001–2003**, **32 distinct draws per mass and seed**.
Include fresh episodes and episodes following a completed **600 kg zero-residual
warm-up**. Nominal evaluation disables corruption and encoder bias; repeated
identical nominal states measure repeatability, not independent sample size.

Record actual mass, perturbations, lifecycle cohort, termination cause,
completion, displacement and phase exposure. Timeouts are measured
non-completions. Report worker failures separately and retry infrastructure
failures at most twice. Missing/non-finite measurements remain `not_measured`.
Report paired uncertainty, per-mass results, equal-transition-weight and
full-range-standardized results. Cluster repeats of one environment/input draw.
Only report a completion boundary when supported, otherwise a success curve.
Exit: zero-versus-zero agrees within measured repeatability, including partial
resets and reordered batches.

## S3 — Exact PD-demand telemetry

Add an optional repository-owned instrumented PD actuator. Capture after actuator
delay and before effort clipping: targets and measured position/velocity; P, D
and feed-forward contributions; unclipped demand and clipped command; policy
step peak absolute demand; saturation duration and longest continuous saturation;
contributions/timestamp at the total-demand peak. Read live gains/limits. Keep
independent P/D maxima separate from their values at the total peak. Reset
accumulators at policy boundaries, clearing only selected rows. Include final
substeps and terminal transitions. Aggregate arms, waist, legs and wrists; full
rate traces only for selected diagnostic episodes. Measure overhead because
overriding actuator computation disables fusion; ordinary training retains the
original path. Exit: identical-command torque equivalence and no systematic live
outcome change with instrumentation.

## S4 — Phase-resolved authority and failure mechanisms

Extend position probes with repetitions, seeds, lifecycle cohorts and profile
scales. Compare zero, reference policies and constant arm/waist/combined requests
at normalized **-1, -0.5, 0.5, 1** and initial masses **600, 650, 700, 750, 800,
900 kg**. Nominal first, then matched encoder draws. Segment by actual controller
readouts: before bilateral Hold, Hold entry, sustained Hold, exit/release and
terminal outcome. Preserve raw labels and freshness; retain windows **1 second
before to 2 seconds after** events. Measure delivery, targets, joint response,
raw demand, clipping, contacts, cart lag, height, tilt, slip, displacement and
reward contributions. Separate operating peaks and fall transients but retain
both. Exit: useful joint groups and failure onset timing evidenced; correlation
is not labelled causation.

## S5 — Focused exploration

Add typed specifications and explicit registrations in `locomanip_study`, using
the existing naming helper and standard train/play. Control: current residual
joints with original scales. Arms/waist: individual shoulders, elbows and waist,
others follow mc_rtc. Coordinated: two bounded policy outputs, shared normalized
arm request and shared waist request. Resolve measured groups by joint name;
expand through each original hardware scale and apply existing physical bounds
after expansion. Preserve exact zero equivalence. Separate policy actions from
joint requested/executed values; magnitude/rate costs use expanded normalized
joint requests; actor receives executed joint residuals. PPO, observations,
payload sampling and rewards stay fixed. Exit: mappings verified and controlled
training/evaluation results; restricted actions pass the same safety gates.

## S6 — Coherent observation history

Two full-action control variants: **10 frames (~0.2 s)** and **20 frames (~0.4 s)**.
History covers continuous actor base velocities, gravity, height/vertical
velocity, joint position/velocity/torque, executed residuals, planned CoM velocity
and sole velocities. Phase/completion stay instantaneous. True payload and hand
contacts stay privileged. Critic gets matching shared-channel histories. Preserve
noise-before-history, partial-reset isolation and resolved dimensions/order in
checkpoint contracts. Train from scratch, without widening or optimizer surgery.
Measure whether payload-dependent action changes precede outcome improvements.
Exit: isolated history results. Train a combined action/history variant only
when both components show independently useful validation results.

## S7 — Conditional objective experiment

Audit raw/weighted rewards on matched successful, failing and low-motion traces.
Compare undiscounted totals and discounted returns from start and Hold entry;
separate duration, deterministic behavior, exploration costs and DCM gains
without completion. Require a consistent measured ranking defect before a reward
experiment. Sole candidate: replace DCM reward with existing `is_alive` weight
**1.0**; retain termination, posture, slip, residual costs and diagnostic DCM.
Frozen safety remains unchanged. Replay over traces first: safe successful motion
must outrank observed failure and low-motion alternatives. Otherwise reject
without adding terms. Train separately from action/history. Exit: one qualified
objective variant or documented rejection.

## S8 — Isolated robustness and transitions

Typed scenarios: encoder bias/actor white noise separately and together;
persistent base-velocity bias; consistent IMU mounting rotation; correlated
velocity estimation error; PD gain variation; extra actuator delay; foot/cart
friction separately. Sensitivity settings (not hardware measurements):

| Mechanism | Settings |
| --- | --- |
| Velocity bias | +/-0.02, +/-0.05 m/s; each axis separately |
| IMU rotation | +/-1, +/-2 degrees; roll/pitch separately |
| Correlated velocity error | 0.02/0.05 m/s RMS; 0.1/0.5 s correlation |
| PD gains | 0.9/1.1 multipliers |
| Added actuator delay | 2, 4, 10 ms |
| Friction | 0.9/1.1 multipliers |

Scale immutable installed gains, never armature defaults. Reset persistent state
only for affected rows. Declare observation corruption while preserving interface
validation. Keep asynchronous controller delay. Exercise zero-to-residual
handover, grasp, Hold entry, release, recycled episodes and worker replacement.
During action holds, observations report delivered actions. Train at most two
justified variants: one isolated mechanism, then supported mixture; preserve
nominal rehearsal. Exit: measured robustness gain without nominal safety loss,
or documented sensitivity limit.

## S9 — Bounded training campaign

Common budget: **256 environments, 64 policy steps/rollout, 2,000 iterations,
existing PPO, checkpoints every 20 iterations**. Short initialization/reset smoke
checks precede each configuration family. Seed 42 isolated screens, then selected
configuration and control replicated on seeds **43 and 44**. Run order:

1. Reuse the existing original-scale seed-42 control (2026-10-27 amendment).
2. Arms/waist.
3. Coordinated actions.
4. Ten-frame history.
5. Twenty-frame history.
6. At most one independently supported action/history combination.
7. At most one admitted objective variant.
8. At most two justified robustness variants.
9. Selected configuration and control on each additional training seed.

Maximum **13 full runs**. Document omitted branches. Evaluate every **200
iterations** on validation cohorts and inspect neighboring saved checkpoints
around the best eligible interval. Do not stop healthy runs based on early reward
or exploration-scale torque. Select by safety, safe completion, then physical
demand/residual use. Freeze configuration/checkpoints before held-out evaluation.
Exit: replicated qualified candidate or complete negative result.

## S10 — Hardware dynamics identification preparation

Shared simulator/future robot log: timestamps, frames, units, joint ordering,
controller targets, encoders, available link/IMU state, efforts and contacts.
Implement static-push/free-decay analysis, small residual step/frequency-response
probes, per-joint delay/low-pass fits and oscillation frequency/damping estimates.
Validate synthetic and simulator traces; fit on one segment set and predict
held-out segments. Opt-in lag/compliance models bind to calibration artifacts and
remain disabled without measured calibration. Distinguish motor encoders/link
motion in compliance and check numerical stability. Do not copy RHPS1 constants
or duplicate the controller already in training. Exit: usable tools/documented
calibration procedure; absent robot data remains unmeasured.

## Mechanism tests and promotion gates

Verify exact telemetry torque/peak/duration/live gains/terminal samples;
grouped mappings, joint costs and zero equivalence; history ordering/partial
resets; condition matching through batches/retries/arm reordering; distinct
completion/timeout/physical/infrastructure outcomes; perturbation resets and
installed gains; rejection of incompatible action/history checkpoints; synthetic
identification within declared tolerances. Live checks cover zero-residual
walking, full manipulation, light/transition/heavy loads, recycled episodes and
controlled worker replacement. Report deterministic and sampled actions separately.

A promoted candidate must satisfy all of these against zero and learned reference:

1. Complete valid matched measurements.
2. Physical limits and controller fault containment preserved.
3. No failures introduced in nominal cases completed by both baseline references.
4. No empirical increase of combined physical/controller failure in any predefined
   mass stratum; report tilt/collapse separately but judge their union.
5. Held-out safe completion gain over original-scale reference with paired **95%**
   interval excluding zero.
6. No more halted completions than the reference ([HALT_FLOOR](#halt_floor))
   and no more incomplete/timeouts. Amended 2026-11-16 from a 95% ratio alone,
   and 2026-12-04 to drop the 90% ratio that amendment kept.
7. Safety checks pass on both additional training seeds.

Inconclusive evidence never promotes. If none passes, retain production and
record a negative result. Campaign completion requires every stage evidenced as
complete, rejected, justified skipped or explicitly dependent on external data;
all jobs accounted for; committed final verdict and exact reproduction and
continuation path.

## Experiment ledger

**Current:** The existing original-scale seed-42 run is the control. The user
accepted its recency and identical training contract; the duplicate control and
its queued evaluations have been stopped. Checkpoint-200 validation remains a
valid result for that duplicate snapshot; the interrupted checkpoint-400
evaluation has no verdict. Next: arms-waist PPO smoke, then the first isolated
training variant in `mc_mjlab_training:2.1`. That variant completed training;
all ten scheduled evaluations also finished. Every evaluated checkpoint fails
the completion/failure gates, rejecting the arms-waist seed-42 screen. The
planned coordinated-action variant has completed training; seven evaluated
checkpoints fail the gates, with three validations left in tmux `2.1`. Existing measurements remain in
[locomanip.md](locomanip.md); they motivate the campaign, not its qualification.

S9 launch commands in `mc_mjlab_training:2.1` (task defaults
already equal the budget: 256 envs, 64 steps, 2,000 iterations, saves every 20,
seed 42; about 6.4 h each from the 2x-arm run's 2,000 iterations in 6:24):

1. Reuse the historical original-scale control; do not retrain seed 42.
2. `uv run train Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Arms-Waist`
3. `uv run train Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Coordinated`
4. `uv run train Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-History-10`
5. `uv run train Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-History-20`

Item 7 (objective variant) is skipped: S7 rejected the candidate. Items 6, 8 and
9 depend on validation results of 1-5.

**Re-measure if:** any reference or evaluator semantics change.

**History:**
- 2026-10-26 19:05 — session end: no job running; `mc_mjlab_training` windows
  `2` (training), `3` (study) and `4` (checks) are idle shells, `1` is
  TensorBoard. Exact next action: obtain approval, then launch S9 item 1
  (`uv run train Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Control`) in
  `mc_mjlab_training:2.1`; evaluate every 200 iterations with
  `scripts/evaluate_locomanip_study.py` on the validation cohort.
- 2026-10-26 14:30-17:45 — evaluation-only runs in `mc_mjlab_training`
  windows `2.1`, `study` and `checks` (zero smoke, telemetry, S4 probes, S5/S6
  smokes, handover, worker replacement, scenarios). Window `1.1` remains
  TensorBoard.
- 2026-10-26 14:20 +09:00 — source inspection only. Initial tmux inventory was
  inaccessible inside the sandbox; inventory requires local socket access before
  scheduling jobs. Local `pyproject.toml` dependency override is pre-existing.

## Review continuation: R1 and S9

**Current:** Fix revision `df799f8` preserves first-step controller failures,
selects the retained attempt's trace, records per-arm channel names, keys
observation corruption by condition/channel/episode time, and requires finite,
verified calibration artifacts. No reference or production task changed.
The duplicate-control launch/progress records in this section are historical:
the 16:10 amendment stops that run and reuses the original control. Its commands
remain for reproduction, not as instructions to launch another duplicate.

Corrected archives are under `logs/locomanip-study/review-reanalysis/`; originals
remain unchanged. For each of `phase-nominal`, `phase-encoder`,
`phase-encoder-650`, `s5-mapping`, reproduce with:

```sh
uv run --no-sync python scripts/repair_locomanip_reports.py logs/locomanip-study/NAME --output logs/locomanip-study/review-reanalysis/NAME --names logs/locomanip-study/phase-nominal/names.json
```

The four reports retain respectively 192/216/36/32 episodes and
127/134/14/16 combined failures. Six first-step QP failures are retained in the
650 kg rerun. Combined -1 completes 12/12 nominal cases, 22/24 encoder cases
(two controller failures), and 4/4 in the separate 650 kg rerun. These are small
diagnostic cohorts, not qualification. All four replayed alive-objective audits
reject the candidate. `reanalysis.json` records input identities/hashes;
`episodes.json` binds each record to its trace and channel metadata.

Noise regression command (`df799f8`, reference/candidate are the same original
checkpoint, hash `dd5530445dfa2f6e49e03a42ddd5687e637f9bacce069fe438e22e0640df6300`):

```sh
uv run --no-sync python scripts/evaluate_locomanip_study.py --cohort docs/locomanip-study-smoke.json --scenario velocity-error/0.05/0.5 --candidate-checkpoint logs/rsl_rl/Mc-Mjlab-Locomanip-Locomanipcontroller-Hrp5P-Position-Residual/2026-10-21_10-52-44_push-friction/model_1180.pt --reference-checkpoint logs/rsl_rl/Mc-Mjlab-Locomanip-Locomanipcontroller-Hrp5P-Position-Residual/2026-10-21_10-52-44_push-friction/model_1180.pt --batch-size 6 --workers 3 --trace --output logs/locomanip-study/review-noise
```

This completed with valid matched data, no worker/early-controller failures and
14,305 common trace frames whose `observation_noise/*` arrays agree exactly.
Six conditions per arm cover 400/700/900 kg fresh and recycled; this tests
reproducibility, not independent statistical improvement. The reordered run
used the same command with `--batch-size 3 --reverse` and output
`logs/locomanip-study/review-noise-reordered`, in `mc_mjlab_training:3.1`.
It completed with valid matched data and no worker/early-controller failures.
Each reordered arm matches 14,300 common baseline frames exactly on all noise
channels. All six conditions retain their completion/failure/timeout outcomes
across all four arms; maximum time spread is 0.120003 s and displacement spread
0.018695 m. `review-noise-repeatability.json` preserves per-condition counts.

The bounded coordinator `scripts/locomanip/run_locomanip_study.py` types one
standard train command, bare and unredirected, into a tmux pane
([tmux_launch](#tmux_launch)) and validates checkpoints 200
through 1800 every 200 iterations,
then the final `model_1999.pt` (2,000 zero-indexed training iterations);
`--validate-at` narrows that schedule ([credit seeds](#credit-seeds)). Every
validation uses the full 480-condition encoder-draw cohort per arm, compared to
the original reference. Failed/missing evaluations are recorded for attention;
they do not stop healthy training. Validation does not imply promotion. Status
and exact commands, revisions, checkpoint/report hashes live in `status.json`.
Neighbouring checkpoints, zero-reference checks and held-out qualification
remain subsequent selection work. Three coordinator tests verify backlog
draining, missing checkpoints and ambiguous run-directory rejection.

The two-iteration initialization/PPO smoke completed in
`mc_mjlab_training:2.1` at 2026-10-27 09:01, using source `0f3f29a`:

```sh
uv run --no-sync train Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Control --env.scene.num-envs 4 --env.actions.mc-rtc-residual.num-workers 2 --agent.max-iterations 2 --agent.logger tensorboard --log-root logs/locomanip-study/review-train-smoke --agent.run-name control-s42-smoke
```

The run is `review-train-smoke/Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Control/2026-10-27_09-01-21_control-s42-smoke`,
512 transitions, actor 531/critic 660 observations, 35 action outputs. It saved
`model_1.pt`, SHA-256
`3455368fcbc1e3ad28f7a18faec631db4d75c3868bf52d64c171a0dd76ca1fc5`;
effective manifest hash
`ef44981d3d50558a1e1639bc1472efee7cdaf0159d9701ea4ef2cb6ef92e3bec`;
base-controller manifest hash
`8170dc0981c52225d31a0292c1091cba17ff38dd73dac09adf7aca234e64cbdf`.
This short smoke verifies initialization and PPO only; the earlier family
smokes and recycled evaluation cover episode reset behavior.

The fresh control was launched in the same pane at 09:02 +09:00:

```sh
uv run --no-sync python scripts/run_locomanip_study.py --variant control --seed 42 --reference logs/rsl_rl/Mc-Mjlab-Locomanip-Locomanipcontroller-Hrp5P-Position-Residual/2026-10-21_10-52-44_push-friction/model_1180.pt --output logs/locomanip-study/campaign-control-s42
```

Hypothesis: establish a reproducible fresh control at original hardware scales
and both residual costs -0.05; no intended change from the approved control.
Budget is 256 environments, 64 steps, 2,000 iterations, saves every 20. The
other configurations remain unlaunched; the 13-full-run cap is unchanged.

Run identity:
`campaign-control-s42/training/Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Control/2026-10-27_09-02-25_study-control-s42`.
Source is `4bd39accd58ba8b102330bd0dc1708ccdbb89343`; editable mjlab is
`ba314ea2f37b724684af21b63a1c5dbe114a6cd7`. Only the machine-local dependency
override was dirty at launch. Seed 42 is explicit; reward, scales, payload
sampling, PPO and observations match the study control.

At 09:04 +09:00, iteration 7 diagnostics were available (1,371 steps/s;
worker/controller/fall/collapse termination rates 0 at that inspection; too
early to assess performance). Checkpoint 0 loaded on CPU with finite actor
(13 tensors) and critic (12 tensors). Its SHA-256 is
`f48e5917a999815be7ca44e26448ea84f75b0e31b2df1d36bce7f46dab37b636`;
effective manifest hash
`1b7635d721366227b774ab6562f135d59c9a5ca5953f0e5eb151b01edf8ed12c`;
base-controller manifest hash
`8170dc0981c52225d31a0292c1091cba17ff38dd73dac09adf7aca234e64cbdf`.
Latest inspected checkpoint: 0. Next automatic evaluation: 200, full validation
cohort of 480 conditions per arm, deterministic actions, original checkpoint
as reference. Check `campaign-control-s42/status.json`, `train.log`, and
`validation-200.log`/`validation-200/report.json` when created. The coordinator
keeps training healthy runs through the planned budget and records failures.

A separate checkpoint-loading smoke runs in `mc_mjlab_training:4.1`, source
`4bd39ac`, with command:

```sh
uv run --no-sync python scripts/evaluate_locomanip_study.py --cohort docs/locomanip-study-smoke.json --candidate-checkpoint logs/locomanip-study/review-train-smoke/Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Control/2026-10-27_09-01-21_control-s42-smoke/model_1.pt --reference-checkpoint logs/rsl_rl/Mc-Mjlab-Locomanip-Locomanipcontroller-Hrp5P-Position-Residual/2026-10-21_10-52-44_push-friction/model_1180.pt --batch-size 6 --workers 3 --output logs/locomanip-study/review-checkpoint-load
```

This verifies evaluator compatibility with newly trained checkpoints; its
two-iteration candidate cannot establish a training improvement. Both the
reference and fresh candidate loaded through provenance/interface validation;
all 12 episode records are measured, with no worker or early-controller
failures. Each completes both 400 kg conditions and fails both 700/900 kg
conditions; failure subtype differs on the fresh 700 kg case (reference
collapse, candidate tilt fall). Report SHA-256:
`9dd4cb602f21fdc4f529c8828210ccd7671140028e61ffb699d6d7468334551d`.
Only audit-only payload-event/cart-source differences were reported;
the enforced policy interface and controller provenance matched.

**Re-measure if:** evaluator, corruption clock, action mapping, runtime or
calibration validation changes.

**History:** Before the review, retry-excluded early failures and merged traces
could overstate completion and distort reward/phase summaries. The original
universal-completion statement is preserved in earlier commits and superseded
by the counts above. The earlier noise outcomes cannot be repaired into matched
draws retrospectively.

- 2026-10-27 09:02 — full precommit Python tests passed on both fix commits;
  `cmake --build build --target check-native`: 17/17 passed;
  `uv run --no-sync ruff check`, architecture `--check`, strict prose passed.
  Full `ty check` retains 165 diagnostics; the new coordinator, repair and
  coordinator tests pass targeted type checking. No new source changes since
  these checks. All study panes are idle following completed regressions/smoke;
  `mc_mjlab_training:1.1` remains TensorBoard. Next: launch the command above in
  pane `2.1`, inspect initialization/checkpoint 0, record the actual run identity.
- 2026-10-27 09:08 — continuation state: the full control remains running under
  its coordinator in `mc_mjlab_training:2.1`; checkpoint-loading evaluation
  remains running in `4.1` with both runner loads accepted. Window `3.1` is idle;
  window `1.1` is TensorBoard. Iteration 15 had advanced at 1,100 steps/s with
  controller/worker failure rates 0. Next: inspect
  `review-checkpoint-load/report.json` when the rollout finishes, then
  `campaign-control-s42/validation-200/report.json` at the scheduled milestone.
  Do not launch duplicate control runs. After the full control and its queued
  validation finish, continue with the seed-42 arms-waist configuration through
  the same coordinator using a new output directory; retain the fixed budget,
  reference and checkpoints. No candidate has been selected or promoted.
- 2026-10-27 09:21 — status inspection: iteration 82, 1,323 steps/s; latest
  controller/worker failure rates 0. Checkpoint 80 SHA-256:
  `9e7e66a59bd87e6b28e09b1e972d3e3e5bcd43d544b819dcc21cd18dd9ad36cf`.
  This is the latest inspected saved checkpoint identity; only checkpoint 0 has
  had a direct tensor-finiteness inspection. The compatibility smoke finished
  as described above, so pane `4.1` is idle. Only control/coordinator `2.1` and
  TensorBoard `1.1` remain active study jobs. Full validation is still pending
  checkpoint 200; training episode metrics are not qualification evidence.
- 2026-10-27 10:10 — control advanced to iteration 294 (latest controller/worker
  failure rates 0). Validation-200 launched at 09:46:55 in the same coordinator,
  checkpoint SHA-256
  `13475cff188e04eba0db6bf7f4058f6f9381c246655cdd4b258f829ff39be521`.
  Its exact command is in `status.json`; default validation cohort, batch 32,
  four workers, reference model_1180. At inspection, 64 reference episode
  records were saved of 960 total planned records (480 per arm), no worker
  failures, no final report yet. Training continues concurrently; its printed
  ETA is about 6.5 hours, subject to evaluation contention. This remains the
  first control run; action/history comparisons and final qualification remain.
- 2026-10-27 15:31 — checkpoint-200 validation finished at 15:06:24, exit 0;
  checkpoint-400 validation launched automatically at 15:06:26. Training is at
  iteration 1569, latest throughput 1,022 steps/s. Pane `2.1` owns both jobs;
  `3.1`/`4.1` are idle, `1.1` is TensorBoard. Keep the healthy training run
  through 2,000 iterations; reject checkpoint 200 without extrapolating to later
  checkpoints. Next: inspect validation-400 and remaining queued milestones,
  then neighbouring saved checkpoints around the best eligible interval.

## campaign-arms-waist-s42

**Current:** The first isolated action-space experiment completed its full
training budget at 2026-10-28 00:31 +09:00 and its final scheduled validation at
2026-10-29 00:26 +09:00. Training exit 0; coordinator `run_finished`, no missing
evaluations. All ten evaluated checkpoints are rejected. The run
launched 2026-10-27 at 16:10 +09:00. The user-directed
control reuse supersedes the duplicate-run completion dependency. Hypothesis:
restricting exploration to individual shoulder/elbow/waist requests improves
safe completion. Other joints follow mc_rtc. Original joint scales, rewards,
PPO, encoder/payload sampling and observation histories are retained; action
feedback width follows the 13 residual joints (actor 421, critic 550 inputs).
Reference: frozen historical model_1180, not the stopped duplicate.

PPO smoke source `4fde1ed`, command in the 16:10 amendment, four environments,
two workers, two iterations/512 transitions. It finished successfully in
`arms-waist-train-smoke/Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Arms-Waist/2026-10-27_16-09-56_arms-waist-s42-smoke`.
Checkpoint `model_1.pt` SHA-256:
`4bf07297db76c26ece9eca13464d727421b88ac596350abd04e2d5fe98b45223`;
effective manifest hash:
`afcf646604e60afca7b6837b61a9eaf0f662c60d0acd46d3503e346896d3ad78`.
Earlier S5 mapping/full-cycle/recycling checks remain the mechanism evidence;
this short smoke additionally checks PPO wiring.

Full training source `4fde1ed36d1226bcbcee89c2acdf101caf6d2180`, mjlab
`ba314ea2f37b724684af21b63a1c5dbe114a6cd7`, seed 42, 256 environments,
64 steps/rollout, 2,000 iterations, checkpoints every 20. Exact train/evaluator
commands and coordinator progress are in
`logs/locomanip-study/campaign-arms-waist-s42/status.json`; console output is
`train.log` in that directory. Only the machine-local dependency override was
dirty at launch. Run identity:
`campaign-arms-waist-s42/training/Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Arms-Waist/2026-10-27_16-10-36_study-arms-waist-s42`.

At the first inspection, iteration 1 advanced at 1,413 steps/s with
controller/worker termination rates 0 (too early for a performance conclusion).
Latest inspected checkpoint 0 has finite actor (13 tensors) and critic
(12 tensors); SHA-256
`7c98debd84f275f90962f8c85c19dd8a8d0f86d19d1c6553081eac568093de47`.
Full effective manifest hash:
`d207bc7c42c10b230e0ab6d5958eb66370252b0b2f824a9d1977f47cc1963f16`;
base-controller manifest hash (matches control):
`8170dc0981c52225d31a0292c1091cba17ff38dd73dac09adf7aca234e64cbdf`.

All ten full validation cohorts (480 conditions per arm) are complete, with
deterministic actions and separate environments for the 13-action candidate
and 35-action reference. None qualifies; detailed results below. There is no
eligible interval to trigger the neighbouring-checkpoint rule. Other saved
checkpoints remain unmeasured; this is a negative scheduled seed-42 screen,
not a proof about every possible policy. No held-out/seed-43/44 replication or
combined-history branch is admitted for this rejected component. Continue the
independent coordinated-action variant with the original promotion gates.

**Re-measure if:** residual joint groups, checkpoint contract, external
provenance or evaluator conditions change.

**History:** At 16:12 +09:00, the old duplicate process group is confirmed empty;
its stopped checkpoint-400 evaluation retains 160 reference records with no
candidate records or final verdict. Pane `2.1` now owns only the arms-waist
coordinator/trainer; `3.1`/`4.1` are idle and `1.1` is TensorBoard. All old raw
results/checkpoints remain intact. Exact next action: inspect
`campaign-arms-waist-s42/validation-200/report.json` when created; do not resume
the redundant seed-42 control.

- 2026-10-27 20:05 +09:00 — arms-waist reached iteration 938. Checkpoint-200
  validation launched automatically at 16:54:06; exact command/checkpoint hash
  are in `campaign-arms-waist-s42/status.json`. It has 512/960 saved records:
  reference 480 (239 completions, two controller failures), candidate 32
  (all 400 kg, all complete, no controller failures); no worker failures.
  Candidate coverage is insufficient for a comparative verdict. Training
  controller-failure diagnostics were nonzero in two of the last 50 iterations
  (including 0.4444 at iteration 936, then zero at 937/938); worker failures were
  zero throughout that window. These per-iteration episode diagnostics are not
  population failure rates. Keep the fixed budget; measure full matched safety
  outcomes before selecting checkpoints. Recent training speed projects finish
  near 00:50 +09:00 on October 28; first validation is estimated around
  22:30-23:00 on October 27, subject to contention. Both jobs remain owned by
  tmux `2.1`; `3.1`/`4.1` idle, `1.1` TensorBoard.

- 2026-10-28 10:28 +09:00 — final training event at 00:31:27; 2,000 completed
  rollouts, 32,768,000 transitions, no training extension. `model_1999.pt`
  loads at iteration 1999 with finite actor/critic tensors; SHA-256
  `e2e01be56227b8d65ed886e62459aca96309a1b779a84bb2c91528c3ea675c6f`.
  The training child is gone; its uv wrapper is a zombie awaiting its parent's
  poll while that parent is blocked on validation. Thus `training_exit_code`
  remains null in `status.json` until the coordinator returns to polling; this
  is not ongoing training. No replacement run is needed. The latest completed
  validation is 1000; validation-1200 started 10:05:42 and has 96 reference
  records saved at inspection. At the recent 2 h 39 min per full evaluation,
  the remaining queue is roughly 13 hours, subject to contention. Pane `2.1`
  owns the coordinator/evaluator, `1.1` is TensorBoard, `3.1`/`4.1` idle. Next:
  inspect validation-1200 and subsequent reports; no final variant verdict yet.

## arms-waist validation milestones

**Current:** All ten scheduled arms-waist checkpoints fail the completion and
empirical failure/incomplete regression gates. The seed-42 screen is rejected;
no policy is promoted. All reports have complete matched data, 960 episodes
(480 per arm), no missing/excluded target measurements, no worker failures and
no timeouts. Conditions, deterministic policy mode, original model_1180
reference, source and exact commands are recorded in each cohort and in the
coordinator status. Each cohort uses the full 15-mass grid, two seeds/eight
encoder draws, both lifecycle cohorts; 240 input-draw clusters per arm.

| Checkpoint | Reference completed / 480 | Candidate completed / 480 | Full-range gain, percentage points (paired 95% CI) | Transition-weight gain, points (paired 95% CI) |
| --- | --- | --- | --- | --- |
| 200 | 239 | 193 | -9.58 [-13.13, -6.25] | -15.28 [-20.83, -10.07] |
| 400 | 237 | 200 | -7.71 [-10.83, -4.79] | -12.15 [-17.01, -7.29] |
| 600 | 237 | 200 | -7.71 [-10.83, -4.79] | -12.15 [-17.01, -7.63] |
| 800 | 237 | 203 | -7.08 [-10.00, -4.38] | -11.81 [-16.67, -7.29] |
| 1000 | 236 | 206 | -6.25 [-9.17, -3.54] | -10.07 [-14.93, -5.56] |
| 1200 | 235 | 214 | -4.38 [-6.88, -2.08] | -7.29 [-11.46, -3.47] |
| 1400 | 235 | 211 | -5.00 [-7.71, -2.50] | -8.33 [-12.50, -4.17] |
| 1600 | 237 | 210 | -5.63 [-8.54, -2.92] | -9.38 [-13.89, -4.86] |
| 1800 | 237 | 215 | -4.58 [-7.08, -2.29] | -7.64 [-11.81, -3.82] |
| 1999 | 235 | 214 | -4.38 [-6.88, -2.08] | -6.94 [-10.76, -3.13] |

Safety labels remain separate; their combined failure union decides the gate.
Counts below are reference -> candidate, out of 480 episodes each.

| Checkpoint | Tilt falls | Collapses | Controller failures | Combined failures |
| --- | --- | --- | --- | --- |
| 200 | 204 -> 264 | 35 -> 21 | 2 -> 2 | 241 -> 287 |
| 400 | 203 -> 261 | 38 -> 14 | 2 -> 5 | 243 -> 280 |
| 600 | 203 -> 260 | 38 -> 17 | 2 -> 3 | 243 -> 280 |
| 800 | 203 -> 256 | 36 -> 18 | 4 -> 3 | 243 -> 277 |
| 1000 | 202 -> 252 | 38 -> 19 | 4 -> 3 | 244 -> 274 |
| 1200 | 200 -> 238 | 40 -> 24 | 5 -> 4 | 245 -> 266 |
| 1400 | 204 -> 242 | 38 -> 23 | 3 -> 4 | 245 -> 269 |
| 1600 | 204 -> 243 | 36 -> 25 | 3 -> 2 | 243 -> 270 |
| 1800 | 203 -> 236 | 36 -> 25 | 4 -> 4 | 243 -> 265 |
| 1999 | 200 -> 235 | 39 -> 26 | 6 -> 5 | 245 -> 266 |

All early controller failures remain counted. Walking on jointly completed
cases passes the displacement check (candidate/reference ratios 1.0051-1.0120),
which does not offset failed safety/completion gates. Small changes in reference
counts across repeated evaluations reflect repeatability; use each checkpoint's
paired comparison and interval rather than attributing cross-report differences
to training alone. None has held-out or additional-seed qualification.

Reports under `logs/locomanip-study/campaign-arms-waist-s42/`:

| Artifact | SHA-256 | Finished (+09:00) |
| --- | --- | --- |
| `validation-200/report.json` | `2d36541c627cd837ada08d840d2d019cf8c13026d04ad2e797c0dfadb64b43d7` | October 27 22:25:04 |
| `validation-400/report.json` | `788843200d3351a1b2346bc04afb00c1ff78bc865396311fdad7615d308d4917` | October 28 02:07:32 |
| `validation-600/report.json` | `b6cfd5cedbf467b944ac53f87d5ddc9c0ca89af72f2644d04b4609245d301a2d` | October 28 04:46:53 |
| `validation-800/report.json` | `18765f83fd97ee8d2284d5463f6233163f1c2b0ff6873bd597f7a636a6f58684` | October 28 07:26:11 |
| `validation-1000/report.json` | `810c25f414b80f4426459caac1d0e9134babe25d62395e47579e4dc0f8a55d06` | October 28 10:05:40 |
| `validation-1200/report.json` | `36d3fe3dfd78a5d8987d1c0d8fd5a92bfe63e0ab277c91fe8e07eaf80818751f` | October 28 13:01:13 |
| `validation-1400/report.json` | `74d6b2d66a661847ec282438d71c047c72ea022a4a88ffcf4e6d57ac77077fd9` | October 28 16:08:33 |
| `validation-1600/report.json` | `36e370e26e824432ab01f2d86922a739c1e4ea3875eb6dcce8e74b0478841707` | October 28 19:07:25 |
| `validation-1800/report.json` | `4058dd26d51aeaa72fa63cf264f34161e79aa39314a066bcc974f89b6b6df37e` | October 28 21:47:09 |
| `validation-1999/report.json` | `6f3486f4f4d7193a71a13a9b95f4210d4c6da59dbb0641600a05d1b92461acc5` | October 29 00:26:25 |

**Re-measure if:** checkpoint identity, runtime/provenance, condition manifest,
failure classification or statistics change. Keep these results when adding
later checkpoints; do not replace the unsuccessful measurements.

**History:** This table covers the isolated arms-waist variant only. The older
`campaign-control-s42/validation-200` result below is a different, stopped run.

- 2026-10-28 14:40 +09:00 — validation-1200 finished at 13:01:13, exit 0,
  complete matched data, no worker failures, no timeouts; nine early controller
  failures remain measured. Candidate checkpoint SHA-256
  `c0109ac1f58f124286935d840e70e20d2dd8fee2b535eb2ea635f76063840241`.
  Its completion and failure/incomplete regression gates fail despite preserved
  displacement (ratio 1.01126). Validation-1400 launched at 13:01:15; at
  inspection it has 480 reference records and no saved candidate batch yet.
  No eligible checkpoint so far. Coordinator/evaluator remains in tmux `2.1`;
  training is finished. Next: complete 1400, then 1600/1800/1999. Estimated
  remaining queue is 8-10 hours at the recent rate, not a completion guarantee.

- 2026-10-28 16:55 +09:00 — validation-1400 finished at 16:08:33, exit 0,
  complete matched data, no worker failures or timeouts; seven early controller
  failures remain counted. Candidate checkpoint SHA-256
  `60ee9307c6540d364e179791eae8d818e835bcb438fa1b1bb6e650513bcbd5fa`.
  Full-range completion remains lower by 5.00 percentage points, interval
  [-7.71, -2.50]; failure/incomplete regression gates fail. Walking displacement
  passes (ratio 1.00875). Validation-1600 launched at 16:08:35; 224 reference
  records saved at inspection, no candidate batch saved yet. Seven of ten
  scheduled validations are complete, none eligible. Next: finish 1600,
  1800 and 1999. The coordinator/evaluator remains in tmux `2.1`; no training
  job is active, `1.1` is TensorBoard, `3.1`/`4.1` idle.

- 2026-10-29 10:15 +09:00 — final coordinator state `run_finished`, training
  exit 0 and no missing evaluations. The final three cohorts have complete
  matched measurements, no worker failures and no timeouts; respectively
  5/8/11 early controller failures remain counted. Their candidate checkpoint
  hashes are `d2a615458dcad81858018d4fe32b4dac3e09b33f9ec3aec0bda3745f6f8b6dc0`
  (1600), `bc279e32bce54ee46bb684a6561221aefc8b645a376ef63664ed521d80f692bd`
  (1800), `e2e01be56227b8d65ed886e62459aca96309a1b779a84bb2c91528c3ea675c6f`
  (1999). Final coordinator status SHA-256:
  `34482efbf4b9712ea5c29d57c3a6990e4ec37d9210258dd002ef5888257e4496`.
  Ten reports comprise 9,600 episode records; these repeated conditions across
  checkpoints are not pooled as independent samples. All paired full-range
  completion intervals are negative, and all failure/incomplete gates fail.
  Reject the arms-waist seed-42 screen, retain production, admit no replication,
  held-out or history-combination follow-up for this component. No eligible
  interval triggers neighbouring saved-checkpoint evaluation. The final policy
  still preserves displacement on joint successes, but that does not compensate
  for worse safety/completion. Next independent experiment: coordinated actions.

## campaign-coordinated-s42

**Current:** Coordinated-action training completed all 2,000 iterations on
2026-10-29 at 18:27 +09:00. Seven scheduled validations are complete; all fail
the completion/failure gates. Three later checkpoints remain pending, so the
screen has no final verdict yet. The run launched October 29 at 10:15 +09:00
in `mc_mjlab_training:2.1`, after a successful PPO smoke. Hypothesis: two bounded
policy outputs, a shared normalized arm request and shared waist request,
improve exploration and safe completion. Named groups expand into the original
13 joint scales; existing physical bounds and expanded joint-request costs
apply. Executed joint residuals remain observations. Other joints follow mc_rtc.
Rewards, PPO, payload sampling and history settings stay fixed. This variant
was planned independently and does not require a positive arms-waist result.

Task ID confirmed through `uv run --no-sync list-envs`:
`Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Coordinated`.
Initialization/PPO smoke command (completed):

```sh
uv run --no-sync train Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Coordinated --env.scene.num-envs 4 --env.actions.mc-rtc-residual.num-workers 2 --agent.max-iterations 2 --agent.logger tensorboard --log-root logs/locomanip-study/coordinated-train-smoke --agent.run-name coordinated-s42-smoke
```

Full run command (launched after the smoke passed):

```sh
uv run --no-sync python scripts/run_locomanip_study.py --variant coordinated --seed 42 --reference logs/rsl_rl/Mc-Mjlab-Locomanip-Locomanipcontroller-Hrp5P-Position-Residual/2026-10-21_10-52-44_push-friction/model_1180.pt --output logs/locomanip-study/campaign-coordinated-s42
```

Budget: 256 environments, 64 policy steps, 2,000 iterations, saves every 20;
full matched validation every 200 plus final checkpoint 1999. Frozen original
model_1180 is the reference, with provenance enforced. Preserve the 13-run cap
and all promotion gates. The completed arms-waist screen and cancelled
duplicate remain counted as campaign attempts; no new branches are added.

**Re-measure if:** joint basis, scales, costs, controller provenance, observations
or evaluation conditions change.

**History:** Source mapping/mechanism checks and S5 constant/zero-equivalence
live probes already passed. Source/config dependencies were committed at
`fe7c6a734730e284cc53864b30e3ad99463b635e` before both new runs. The existing
local mjlab remains `ba314ea2f37b724684af21b63a1c5dbe114a6cd7`; the only dirty
tracked file at launch was the allowed machine-local dependency override.

- 2026-10-29 10:17 +09:00 — smoke completed two iterations/512 transitions,
  four environments/two workers. Actor 421 inputs/two outputs, critic 550 inputs;
  actor and critic parameters finite. Smoke directory:
  `coordinated-train-smoke/Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Coordinated/2026-10-29_10-14-43_coordinated-s42-smoke`.
  Smoke checkpoint `model_1.pt` SHA-256
  `9d380d21ac2ef9cfd96c91709b3a4a7f397c1e39950d9f4efcc7364998edefaa`;
  smoke effective manifest hash
  `2d3b1f6bace51ab2c8eb5ae0fc071135ecf1526fd3a54b89c21cee81937da2d2`.
  Full run identity:
  `campaign-coordinated-s42/training/Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Coordinated/2026-10-29_10-15-36_study-coordinated-s42`.
  Seed 42/budget 256 environments, 64 steps, 2,000 iterations; exact commands,
  revisions, reference hash and subsequent evaluation identities live in
  `campaign-coordinated-s42/status.json`. First full-run checkpoint `model_0.pt`
  is finite (actor and critic), SHA-256
  `16ab961873bd4853846e13d6fd0089d15f3459d491da83eaff224da6b69d0679`;
  effective manifest hash
  `64b48fc8ab89da7973213c86c8cc42acf87565dc280cd0fed7631cb6e7964e3b`.
  Base-controller manifest hash matches the reused control:
  `8170dc0981c52225d31a0292c1091cba17ff38dd73dac09adf7aca234e64cbdf`.
  At first inspection iteration 2 advanced at 1,378 steps/s, controller/worker
  termination diagnostics 0; this is initialization evidence, not a performance
  result. Latest inspected checkpoint: 0. Next evaluation point: 200, full
  validation cohort, separate candidate/reference environments. Pane `2.1`
  owns coordinator/trainer; only TensorBoard remains in `1.1`, with no old
  arms-waist jobs running. Next: inspect
  `campaign-coordinated-s42/validation-200/report.json` when created. History-10
  remains the next independent training configuration after this screen.

- 2026-10-29 15:55 +09:00 — coordinated training reached iteration 1396,
  latest throughput 1,108 steps/s. Controller/worker-failure diagnostics are
  zero throughout the latest 50 training iterations; these are recent rollout
  diagnostics, not a qualification result. Validation-200 launched at
  10:58:55 with its exact command/checkpoint hash in coordinator `status.json`:
  full default validation cohort, batch 32, four workers, original model_1180
  reference, separate candidate/reference environments. Saved records: reference
  480/480, candidate 384/480, total 864/960. No final report yet. Recent training
  speed projects completion around 18:26 +09:00; the first validation has about
  three batches remaining (roughly 30-40 minutes, subject to contention).
  Coordinator/trainer/evaluator remain owned by tmux `2.1`; TensorBoard is in
  `1.1`. Next: inspect the complete validation-200 report before claiming any
  improvement, then allow remaining scheduled validations to proceed.

- 2026-10-30 10:25 +09:00 — final training event at October 29 18:27:29;
  full budget of 2,000 rollouts / 32,768,000 transitions. `model_1999.pt` loads
  at iteration 1999 with finite actor/critic tensors; SHA-256
  `0033f931d46403c292ca9b959214401606216dde40baa730783f63a2f0a51e95`.
  The training child has exited; its uv wrapper is an unreaped zombie while the
  coordinator blocks on the serial evaluator, so `training_exit_code` remains
  null until polling resumes. No training is active and no restart is needed.
  Seven validation cohorts are complete, each with valid matched data and no
  worker failures or timeouts. Validation-1600 launched October 30 at 09:22:00;
  352 reference records are saved at inspection, no candidate records yet.
  Then 1800 and 1999 remain. Estimated remaining queue is 7-8 hours at recent
  speed, subject to contention. Coordinator/evaluator remain in tmux `2.1`,
  TensorBoard in `1.1`. Next: inspect the three remaining reports; history-10
  stays the next independent configuration after this screen.

## coordinated validation milestones

**Current:** All seven evaluated coordinated checkpoints fail the completion
and empirical failure/incomplete regression gates. None is eligible for
promotion; later checkpoints are still unmeasured. Each report has 480 episodes
per arm (960 total), all 15 masses, seeds 1001-1002, eight encoder draws,
fresh/recycled episodes; 240 input-draw clusters per arm. Deterministic actions,
actor white noise disabled, original model_1180 as reference. No exclusions,
missing target measurements, worker failures or timeouts. Early controller
failures remain measured. Commands, cohort manifests, checkpoint/provenance
identities and per-mass/lifecycle data are in `campaign-coordinated-s42/`.

| Checkpoint | Reference completed / 480 | Candidate completed / 480 | Full-range gain, percentage points (paired 95% CI) | Transition-weight gain, points (paired 95% CI) |
| --- | --- | --- | --- | --- |
| 200 | 234 | 177 | -11.88 [-15.63, -8.33] | -19.10 [-25.00, -13.19] |
| 400 | 237 | 188 | -10.21 [-13.75, -6.88] | -16.32 [-21.88, -11.11] |
| 600 | 238 | 188 | -10.42 [-13.96, -7.08] | -16.67 [-22.22, -11.11] |
| 800 | 235 | 203 | -6.67 [-9.79, -3.75] | -10.76 [-15.63, -6.25] |
| 1000 | 237 | 202 | -7.29 [-10.42, -4.38] | -11.46 [-16.32, -6.94] |
| 1200 | 236 | 195 | -8.54 [-11.67, -5.42] | -13.54 [-18.75, -8.68] |
| 1400 | 237 | 212 | -5.21 [-7.92, -2.92] | -8.68 [-13.19, -4.51] |

Safety labels remain separate; reference -> candidate counts are out of 480
episodes each, and their union decides the physical/controller failure gate.

| Checkpoint | Tilt falls | Collapses | Controller failures | Combined failures |
| --- | --- | --- | --- | --- |
| 200 | 201 -> 285 | 41 -> 13 | 4 -> 5 | 246 -> 303 |
| 400 | 203 -> 273 | 37 -> 17 | 3 -> 2 | 243 -> 292 |
| 600 | 205 -> 278 | 33 -> 11 | 4 -> 3 | 242 -> 292 |
| 800 | 199 -> 257 | 41 -> 15 | 5 -> 5 | 245 -> 277 |
| 1000 | 201 -> 259 | 40 -> 16 | 2 -> 3 | 243 -> 278 |
| 1200 | 202 -> 267 | 37 -> 13 | 5 -> 5 | 244 -> 285 |
| 1400 | 204 -> 241 | 35 -> 24 | 4 -> 3 | 243 -> 268 |

Walking displacement on jointly completed cases is preserved (ratios
1.0082-1.0161); that does not compensate for failed safety/completion gates.
Compare each policy against its paired reference and interval. Reference
repeatability and shared conditions across checkpoints preclude treating the
seven cohorts as independent policy replications or pooling their intervals.
No causal attribution to the grouped representation is established by this one
training seed, and no later-checkpoint outcome is inferred.

Reports under `logs/locomanip-study/campaign-coordinated-s42/`:

| Artifact | SHA-256 | Finished (+09:00) |
| --- | --- | --- |
| `validation-200/report.json` | `644563034c617a68f325c95fc5f66d0cd63010262cef07ae4bb156e357ceb4d4` | October 29 16:17:02 |
| `validation-400/report.json` | `c55fd38887b35450030fa46c51a3bbede2a9a450d004ce9d33f49ee9aee16b02` | October 29 20:02:08 |
| `validation-600/report.json` | `6769b13c62b642353a2ce9fc17b07d66b2f0c14e158c95a39dbcfd5946eac046` | October 29 22:42:24 |
| `validation-800/report.json` | `527a4f38ac4e8987f69b2ff9c08d4dc5a7520e6f539e092c3ba161e4727abe9d` | October 30 01:21:48 |
| `validation-1000/report.json` | `8e0b784142db617810b34a912f6d6a9a536218caafbc09f1475a02d2b9fd1312` | October 30 04:01:48 |
| `validation-1200/report.json` | `1355fe42da0eb4903452126fb2b2c9f4b78b168fe5dd7fa18d45d4e1a0274d54` | October 30 06:41:54 |
| `validation-1400/report.json` | `79d317910bf3482695fbfd86a494094dfb30d3a87671f283f08d49e2b95a27af` | October 30 09:21:58 |

**Re-measure if:** checkpoint/configuration/provenance identity, cohort or
failure/statistics semantics change. Preserve unsuccessful measurements when
adding later checkpoints.

**History:** First seven scheduled cohorts of the isolated coordinated-action
seed-42 screen; source `fe7c6a7`. Latest validated candidate checkpoint 1400
SHA-256: `ca9c033e2bd6233209582a54250e18813eb2db84bdac7e47be5877579bd337d2`.
No held-out/replication/combination branch is admitted by these results. Final
screen disposition remains pending 1600/1800/1999.

## validation-200

**Current:** The first full validation rejects the fresh-control checkpoint at
iteration 200. This is an early checkpoint result, not the final control-run
verdict. Compared with original-scale model_1180, it completes fewer cases and
fails both empirical failure/incomplete regression gates. Walking displacement
on jointly completed cases is preserved (ratio 1.00335), which does not offset
the failed safety/completion gates. No candidate is promoted.

Evaluation ran 2026-10-27 09:46:55-15:06:24 +09:00, exit 0, under source
`4bd39ac`. Its command, cohort and provenance are retained in
`logs/locomanip-study/campaign-control-s42/status.json` and
`validation-200/cohort.json`/per-batch records. Cohort: all 15 masses, seeds
1001-1002, eight encoder draws each, fresh/recycled; 480 episodes per arm,
240 independent input-draw clusters per arm with lifecycle repeats clustered.
Deterministic actions, actor white noise disabled; no exclusions or missing
measurements, no worker failures and no timeouts. Four early controller
failures per arm remain measured failures.

| Quantity | Original reference | Fresh control at 200 |
| --- | --- | --- |
| Completed / episodes | 235 / 480 (48.96%) | 206 / 480 (42.92%) |
| Physical/controller failures | 245 / 480 | 274 / 480 |
| Tilt falls | 202 | 251 |
| Collapses | 39 | 19 |
| Controller failures | 4 | 4 |

Full-range-standardized completion difference: -6.0417 percentage points,
paired cluster-bootstrap 95% interval [-8.9583, -3.3333]. Equal-transition-weight
difference: -10.0694 points, interval [-14.9306, -5.5556]. No supported monotonic
completion boundary is reported. Counts per mass below combine both lifecycle
cohorts (32 episodes per arm per mass); the raw report retains each lifecycle.

| Mass kg | Reference completions | Control-200 completions |
| --- | --- | --- |
| 400 / 450 / 500 / 550 (each) | 32 / 32 | 32 / 32 |
| 600 | 28 / 32 | 28 / 32 |
| 625 | 29 / 32 | 22 / 32 |
| 650 | 14 / 32 | 9 / 32 |
| 675 | 16 / 32 | 12 / 32 |
| 700 | 7 / 32 | 2 / 32 |
| 725 | 9 / 32 | 2 / 32 |
| 750 | 4 / 32 | 3 / 32 |
| 775 / 800 / 850 / 900 (each) | 0 / 32 | 0 / 32 |

Artifact: `logs/locomanip-study/campaign-control-s42/validation-200/report.json`,
SHA-256 `f428a488f695e217e020fb8fc3783f0cf0148f39337369988c72a3c46cf132a5`.
Candidate checkpoint SHA-256
`13475cff188e04eba0db6bf7f4058f6f9381c246655cdd4b258f829ff39be521`;
reference SHA-256
`dd5530445dfa2f6e49e03a42ddd5687e637f9bacce069fe438e22e0640df6300`.
The report's generic `campaign_gates_pending` verdict does not override its
measured negative completion interval and failed regression gates. Zero
reference, physical-limit checks, held-out data and additional training seeds
remain required for any later eligible checkpoint.

**Re-measure if:** provenance, cohort inputs, evaluation semantics or checkpoint
identity changes. Do not replace this result with a later checkpoint's result.

**History:** First full validation of the fresh seed-42 control; previous small
smokes verified mechanisms and checkpoint compatibility only.

## Amendments

- 2026-12-05 — G1 credit-walk (user decision): a new variant, G1 credit with its
  stability reward paid during Hold only while the robot keeps walking
  ([G1_WALK_GATE](#g1_walk_gate)), after seeds 44 and 45 completed by standing or
  creeping. The gate multiplies the reward rather than adding a speed bonus, so
  a stall cannot be traded for stability. Its campaigns are new; the G1 credit
  results stand as recorded.
- 2026-12-05 — Seed 45 (user decision): G1 credit trains a fourth seed after
  s44 completed by standing in place ([G1_CREDIT](#g1_credit)), to see how often
  that recurs. S9 names only 43 and 44 for replication, so seed 45 is
  exploratory. `run_locomanip_study.py --seed` now takes any seeds, each once.
- 2026-12-04 — Criterion 6 (user decision): a policy must walk and not fall;
  how far it walks is not judged. The 90% jointly-completed ratio is dropped and
  [HALT_FLOOR](#halt_floor) lowered from 0.5 to 0.3 of the reference walk, so
  only a stall counts. G1 credit walks 0.46-0.67 of its reference's distance at
  every milestone. Amended before any held-out evaluation; `rescored-report.json`
  beside each archived validation applies it.
- 2026-11-16 — Criterion 6 (user decision): the 95% jointly-completed
  displacement ratio alone is replaced by a per-run halting check against the
  reference plus a 90% ratio ([HALT_FLOOR](#halt_floor)). The ratio rejected
  credit-s43 (0.947) for strides about 4 cm shorter at every mass, while
  credit-s44 passed it (1.007) holding a 0.152 m completion at 850 kg.
  Amended before any held-out evaluation. Archived validations keep their
  `report.json`; `rescored-report.json` beside each applies the amended check.
- 2026-10-27 16:10 — S1/S5/S9: the user accepts the existing recent run as the
  seed-42 control. Recursive comparison finds **zero differences in the saved
  training contract**, and the policy-interface hashes are identical:
  `ef5fb16aa4ae5b7e831cf57ba3c0e605b7a021c97e41efe79a370539eb9cfc57`.
  Runner loads already enforce external controller provenance. Thus the
  original fresh-control requirement is superseded; retain it in the launch
  history rather than spending more compute repeating the same seed/config.
  The duplicate ended at logged iteration 1708, checkpoint 1700 saved. Its
  completed validation-200 is retained; validation-400 and later queued
  evaluations are cancelled, with partial records retained as not measured.
  SIGINT returned the coordinator to its shell; its surviving evaluation and
  four workers were subsequently terminated as one verified job process group.
  `campaign-control-s42/status-before-control-reuse.json` preserves the prior
  state; `status.json` records the user-directed stop (trainer exit 143).
  No reward/performance signal triggered this stop.

  Reused run:
  `logs/rsl_rl/Mc-Mjlab-Locomanip-Locomanipcontroller-Hrp5P-Position-Residual/2026-10-21_10-52-44_push-friction`;
  frozen checkpoint remains `model_1180.pt`, SHA-256
  `dd5530445dfa2f6e49e03a42ddd5687e637f9bacce069fe438e22e0640df6300`.
  Its logs reach iteration 1479 and its latest available checkpoint is 1460;
  it is **not** a completed 2,000-iteration run. Preserve that actual budget
  when reporting comparisons. New variants retain the planned 2,000 iterations;
  checkpoint-aligned historical comparisons are available within the saved
  range, while model_1180 remains the fixed promotion reference. Seed-43/44
  control replications remain planned. `reused-control.json` records the
  manifest hashes, matching interface and empty contract difference list.
  Keep the 13-run cap; this cancelled attempt does not create an extra branch.

  Next training hypothesis: restricting residual exploration to individual
  shoulder/elbow/waist joints improves safe completion at original per-joint
  scales. Other joints follow mc_rtc; no reward/PPO/payload/history change.
  First smoke in pane `2.1`:

  ```sh
  uv run --no-sync train Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Arms-Waist --env.scene.num-envs 4 --env.actions.mc-rtc-residual.num-workers 2 --agent.max-iterations 2 --agent.logger tensorboard --log-root logs/locomanip-study/arms-waist-train-smoke --agent.run-name arms-waist-s42-smoke
  ```

  Then launch the isolated variant in the same pane:

  ```sh
  uv run --no-sync python scripts/run_locomanip_study.py --variant arms-waist --seed 42 --reference logs/rsl_rl/Mc-Mjlab-Locomanip-Locomanipcontroller-Hrp5P-Position-Residual/2026-10-21_10-52-44_push-friction/model_1180.pt --output logs/locomanip-study/campaign-arms-waist-s42
  ```

- 2026-10-26 20:17 — S2/S4/S8/S10 review corrections: supersede the 18:25
  classification amendment below. Every QP failure counts as a controller
  failure, including the first policy step (ten controller periods can already
  observe residual-driven motion). Early timing is diagnostic only; retries are
  worker-only. Retained outcomes select one attempt's trace and per-arm column
  metadata. White and OU observation errors become condition/term/time keyed;
  old noisy comparisons are sensitivity observations, not matched evidence.
  Calibration rejects nonfinite parameters/timesteps and revalidates its artifact
  before enabling a model. Existing artifacts remain intact; corrected reports
  go in separate reanalysis directories. S2/S4 completion claims above refer to
  the earlier measurements and are under revalidation; no policy is promoted.
- 2026-10-26 20:17 — S9: the user's continuation instruction removes the previous
  session's approval blocker. The original 13-run limit and conditional branches
  remain. Begin with one fresh seed-42 control after the fixes are verified.

- 2026-10-26 18:25 — S2, S4 (classification, not a decision change): a
  `controller_failed` reported on the first policy step is recorded as
  `controller_start_failure`, retried at most twice like a worker failure and
  reported separately, because mc_rtc's first solve after a reset sees no
  residual. Evidence: draw 650/1 failed `QP failed to run()` right after
  `LMC::Initial_` in 17/18 probe episodes across all arms, 0/1 in a 2-row batch
  and 2/4 in a 24-row rerun with identical bias (max 0.0099 rad) and payload.
  Original rule: "Report worker failures separately and retry infrastructure
  failures at most twice"; it now names both kinds. Applied from `5913f0c`;
  records before it carry the failure as `E` (controller) outcomes.

## Reference identities and first evaluator milestone

**Current:** Reference inventory in `logs/locomanip-study/references.json`, created
with `uv run python scripts/freeze_locomanip_references.py --output
logs/locomanip-study/references.json` at source `f577463`. All three embedded
controller-provenance comparisons pass; actual runner loads remain pending.
The inventory records full configuration/provenance hashes and source revisions.
Local mjlab HEAD is `ba314ea2f37b724684af21b63a1c5dbe114a6cd7`.

| Reference | Run under `logs/rsl_rl/Mc-Mjlab-Locomanip-Locomanipcontroller-Hrp5P-Position-Residual/` | Checkpoint SHA256 |
| --- | --- | --- |
| original `model_1180.pt` | `2026-10-21_10-52-44_push-friction` | `dd5530445dfa2f6e49e03a42ddd5687e637f9bacce069fe438e22e0640df6300` |
| no magnitude `model_1660.pt` | `2026-10-22_10-00-47_no-magnitude-penalty` | `ad5113b21d6088e91036c208dbb15301feaeebf09fcb392409a0a66a7b8407ef` |
| 2x arms `model_1280.pt` | `2026-10-23_17-39-18_arm-scale-2x` | `61cc88a47078d3cbbf66bf75d82701db7002fec3f6662c5e02c17aeac1b518c3` |

The public study evaluator accepts candidate/reference task IDs and checkpoints,
`--cohort` JSON, `--output`, batching, bounded worker retries, traces and reverse
ordering. Default validation and `--held-out` select the planned cohorts. Omitted
checkpoints mean exact zero action. Both arms run independently, so action widths
can differ. Corruption is disabled; encoder draws are condition keyed. Recycled
rows first complete a nominal 600 kg zero-action episode, then reset individually
into their target payload/draw. Failed warm-ups are not target measurements.
Timeouts are measured non-completions; only worker failures are retried. Reports
cannot promote while campaign-wide gates remain pending. No boundary is fitted
until outcome evidence supports it.

**Re-measure if:** any file identity, rollout reset behavior or cohort changes.

**History:**
- 2026-10-26 — targeted cohort/control tests: 10 passed. Paired statistics are
  invariant to record ordering; lifecycle repeats share clusters; nominal repeats
  receive no population confidence interval. Missing/nonfinite values cannot pass.
  Generated architecture and strict prose checks passed at S1. The first type
  pass found four annotation errors; corrected before live execution.
- Next live command after committing this milestone:
  `uv run python scripts/evaluate_locomanip_study.py --cohort
  docs/locomanip-study-smoke.json --batch-size 6 --workers 3 --output
  logs/locomanip-study/zero-smoke`. Repeat with `--reverse --batch-size 3` into
  `logs/locomanip-study/zero-reordered`. These are repeatability tests, not
  qualification samples. Launch in existing `mc_mjlab_training:2.1`.

## Zero-policy repeatability

**Current:** Smoke cohort `docs/locomanip-study-smoke.json` (400/700/900 kg, seed
1001, one nominal draw, fresh and recycled: 6 conditions) at `bb98c3b`. Four
zero-policy sources, `zero-smoke` (batch 6) and `zero-reordered` (`--reverse
--batch-size 3`) with two arms each, agree on every outcome and termination
label. 400 kg completes at 49.26-49.28 s; 700 and 900 kg end `fell_over` at
46.18-46.22 s in both lifecycles. Spreads across the four sources: displacement
<= 0.0109 m, end time <= 0.040 s; adding `zero-plain-timed` (`cc7a8a2`, batch 6)
as two more sources keeps every outcome and widens displacement to 0.0135 m.
Runs are not bitwise repeatable, so live
equivalence checks are judged against these spreads. Report:
`logs/locomanip-study/zero-repeatability.json`, from `uv run python
scripts/compare_study_runs.py logs/locomanip-study/zero-smoke
logs/locomanip-study/zero-reordered`.

**Re-measure if:** rollout resets, payload application, batching or the
controller change.

**History:**
- 2026-10-26 14:30 — first live attempt stopped at the first completed warm-up:
  `RuntimeError: Float did not match Long`, integer JSON masses compared against
  the applied float mass. Fixed in `bb98c3b`; the failed directory is kept as
  `zero-smoke-failed-long-mass`.
- 2026-10-26 14:35-14:50 — the two runs above, in `mc_mjlab_training:2.1`.

## pd_telemetry

**Current:** `instrument_pd` replaces the 53 per-joint `IdealPdActuatorCfg`s with
one `InstrumentedPdActuator`. Its motors are created in the parts' order with
each part's limit/armature/friction (HRP5P motor table identical, test-checked),
and its torque is bitwise the ideal law (chain trajectory test). A sample counts
only in `update()`, after `sim.step()`, so the extra `write_data_to_sim` of a
reset never enters a window; windows open on each policy step's first substep and
episode resets clear only their rows. The evaluator flag `--pd-telemetry` adds
per-group (arms, waist, legs, wrists) episode peaks, contributions at the peak,
independent P/D maxima, saturation joint-seconds and longest run;
`--pd-rate-trace` saves one condition's full 1 kHz samples. Training keeps the
fused path. Smoke cohort, zero policy, `f963cb2`: `zero-telemetry` versus
`zero-plain-timed` has no outcome or termination disagreement, displacement
spread 0.017 m and end-time spread 0.04 s (plain runs among themselves: 0.0135 m,
0.04 s). Overhead 31.64 versus 30.70 ms per env step at 6 envs (9855/9856
steps), +3%.

**Re-measure if:** mjlab's actuator call order, the PD law, fusion or the
actuator configs change.

**History:**
- 2026-10-26 — an earlier per-joint draft would have sampled reset-time writes
  and cost ~37k kernel launches per policy step; replaced before any run.
- 2026-10-26 14:57-15:02 — first zero-policy demand on the smoke cohort: at 700
  kg LEP reaches 1.00x its limit near 38.5 s and LWRR 1.2x with ~1 s saturated
  near 37.5 s, about 8 s before the 46.2 s fall; 900 kg arms reach 1.06x. 400 kg
  stays below 0.38x on every group.
- 2026-10-26 15:02-15:12 — `zero-telemetry-rate` (`--trace --pd-rate-trace
  seed=1001/mass=700/repeat=0/lifecycle=fresh`): each arm's file holds 46,180 x
  13 x 53 samples spanning 0-46.179 s of the 46.18 s terminal episode, so final
  substeps are included; P + D + feed-forward equals raw demand exactly and
  clipped equals clamp(raw) on every sample. About 59 MB per file.

## Phase-resolved authority

**Current:** Nominal probe `logs/locomanip-study/phase-nominal` (`868cffb`;
masses 600, 650, 700, 750, 800, 900 kg; fresh and recycled; seed 1001, one
nominal draw; 192 episodes, all segmented). Outcome per mass, fresh|recycled
(C complete, F tilt fall, X collapse):

| Arm | 600 | 650 | 700 | 750 | 800 | 900 |
| --- | --- | --- | --- | --- | --- | --- |
| zero | CC | XX | FF | FF | FF | FF |
| original / arms_2x | CC | CC | XX | FF | FF | FF |
| no_magnitude | CC | CC | FF | FF | FF | FF |
| arms -1 | CC | CC | CC | CC | CC | XX |
| arms -0.5 | CC | CC | CC | CX | FF | FF |
| waist -1 | CC | CC | CC | XX | FF | FF |
| waist -0.5 | CC | CC | XX | FF | FF | FF |
| combined -1 | CC | CC | CC | CC | CC | CC |
| combined -0.5 | CC | CC | CC | CC | CC | FF |
| any +0.5 / +1 | FF | -- | FF | FF | FF | FF |

(waist +0.5 alone completes 600 kg; every other positive request fails
everywhere.) The controller timeline is identical in every arm: fresh bilateral
Hold at 11.42-11.46 s, release at 44.44-44.46 s (medians). All 127 failures end
after the scheduled release, 1.44-4.66 s (median 1.70 s); none before it.
Sustained-Hold peak tilt separates outcomes almost completely (successes median
0.110 rad, range 0.066-0.214; failures 0.602, 0.210-0.608), as does cart error
(0.391 m, 0.280-0.576 against 0.983 m, 0.564-1.066). Against matched zero, arms -1
lowers sustained-Hold cart error by 0.353 m and tilt by 0.342 rad on average; the
references by 0.06-0.09 m and 0.07-0.09 rad. These are interventions on the
request, but the leaning-on-the-cart mechanism they suggest is a correlation,
not an established cause. Useful groups: arms and waist, negative direction;
legs and wrists moved nothing in the earlier authority probe (`8ac6bb0`).

Matched encoder draws (`phase-encoder/`, `62da14b`; seed 1001, two draws per
mass, fresh|recycled, positive levels dropped after failing every nominal
condition). Per mass, draw 0 then draw 1:

| Arm | 600 | 650 | 700 | 750 | 800 | 900 |
| --- | --- | --- | --- | --- | --- | --- |
| zero | CF\|CF | FE\|FE | FF\|FF | FF\|FF | FF\|FF | FF\|FF |
| original | CC\|CX | XE\|XE | FF\|FF | FF\|FF | FF\|FF | FF\|FF |
| no_magnitude | CF\|CF | FE\|FE | FF\|FF | FF\|FF | FF\|FF | FF\|FF |
| arms_2x | CC\|CC | XE\|XC | FF\|FF | FF\|FF | FF\|FF | FF\|FF |
| arms -1 | CC\|CC | CE\|CE | CC\|CC | CC\|CC | CX\|CX | CC\|CC |
| arms -0.5 | CC\|CC | CE\|CE | FX\|FX | FF\|FF | FF\|FF | FF\|FF |
| waist -1 | CC\|CC | CE\|CE | FX\|FX | FF\|FF | FF\|FF | XF\|XF |
| combined -1 | CC\|CC | CE\|CE | CC\|CC | CC\|CC | CC\|CC | CC\|CC |
| combined -0.5 | CC\|CC | CE\|CE | FC\|FC | CC\|CC | FF\|FF | CC\|CC |

E is a measured controller failure. The original inspection described 17 of
18 arm-episodes at 650 kg/draw 1 as first-step failures; that timing diagnosis
does not establish independence from residuals and does not justify exclusion.
The corrected encoder report retains all 216 outcomes, including both combined
-1 failures (22/24 complete). Encoder bias costs the references and zero their
600 kg margin on draw 1. The separate 650 kg rerun retains six early failures
among 36 outcomes; it does not replace the first cohort's failed measurements.

**Re-measure if:** the controller's manipulation schedule, scales or payload
model change.

**History:**
- 2026-10-27 — the following 650 kg start-failure classifications and retry-based
  conclusions are superseded by R1. Counts and original interpretations remain
  here to explain the change; every QP failure now counts as a policy/controller
  outcome, and only worker failures are retried.
- 2026-10-26 18:10-18:24 — draw 650/1 diagnosis: identical bias (max 0.0099 rad)
  and payload completed under zero in a 2-row, 2-worker batch
  (`draw650-diagnosis/`); stance joints sit at least 0.122 rad from their limits.
  A 24-row, 4-worker rerun with full controller output (`encoder24-diagnosis/`)
  failed it in 2 of 4 episodes with `[error] QP failed to run()` right after
  `LMC::Initial_`: intermittent and policy independent, so classified as an
  infrastructure start failure (see Amendments).
- 2026-10-26 18:26-19:03 — 650 kg rerun with retries (`phase-encoder-650/`,
  `5913f0c`), draw 0 then draw 1, fresh|recycled: zero FC|FS, original XC|XS,
  no_magnitude XC|FC, arms_2x XC|XS, arms -1 CC|CS, arms -0.5, waist -1, combined
  -1 and combined -0.5 all CC|CC. Draw 1 completes for every arm once mc_rtc
  starts; 4 of 36 rows (draw 1, recycled: zero, original, arms_2x, arms -1)
  still failed the first solve after three attempts and stay unmeasured. The
  start failure is frequent for this initial condition, not random noise; it is
  a controller start fragility to report, not a policy outcome.
- 2026-10-26 16:52-18:10 — command: `uv run python
  scripts/probe_locomanip_phases.py --output logs/locomanip-study/phase-encoder
  --references logs/locomanip-study/references.json --encoder-draws --seeds 1001
  --draws 2 --groups arms,waist,combined --levels -1,-0.5 --arms
  zero,original,no_magnitude,arms_2x,control/arms/-1,control/arms/-0.5,control/waist/-1,control/combined/-1,control/combined/-0.5`.
- 2026-10-26 15:16-16:50 — command: `uv run python
  scripts/probe_locomanip_phases.py --output logs/locomanip-study/phase-nominal
  --references logs/locomanip-study/references.json --workers 4`
  (`mc_mjlab_training:study`). All three references loaded through the runner.

## Objective ranking audit

**Current:** On the S4 nominal traces (541 matched failure/success pairs, no
timeouts without completion), failures score at least the matched success in
220/541 pairs undiscounted and 354/541 discounted from the start under the
current objective: a consistent defect. Without residual costs it persists
(411/541 discounted), so the DCM term itself prefers the failing runs. The
candidate (DCM replaced by `is_alive` at 1.0, costs kept) still leaves 312/541;
without residual costs it leaves 0/541 on every measure. The remaining defect
comes from the saturation-level residual cost the constant-request successes
pay (about -24.6 per episode for arms -1), which a learned success would not
necessarily pay. Under the plan's rule (the candidate as specified must clear
the defect) the objective experiment is **rejected on this evidence**; no term
was added.

**Re-measure if:** learned policies complete the heavy cohort, giving
successful traces without saturation-level requests; or rewards change.

## locomanip_study variants

**Current:** `StudySpec` registers six ids through `get_task_name`: control,
arms-waist, coordinated, history-10, history-20 and credit. The first five are
each one change from the original-scale control; credit is a deliberate bundle
of three ([credit variant](#credit-variant)). Arms-waist narrows `residual_actuator_names` to
`[LR](S[CPRY]|EP)` and `W[PRY]` (13 of 35 joints); the rest track mc_rtc.
Coordinated keeps those joints behind two outputs (shared arm, shared waist):
`GroupedResidualJointPositionAction` copies each output onto its joints before the
shared scale and projection, so costs see the expanded joint requests and the
actor the executed joint residuals. History variants give every continuous actor
channel and its critic copy 10 or 20 frames; `manipulation_phase` and
`task_complete` stay instantaneous and privileged critic terms are unchanged.
mjlab applies noise before history and resets history per row. Loading
`model_1180` into history-10 or arms-waist raises `ReferenceUnavailable` (state
dict shapes differ).

**Re-measure if:** joint names, residual joints, the observation set or mjlab's
history semantics change.

**History:**
- 2026-10-26 15:54-16:47 — `s5-mapping` (`ed098ff`, 700/800 kg, fresh and
  recycled, nominal, 4 conditions per arm): level 0 on arms-waist and on
  coordinated matches zero (identical outcomes; displacement within 0.0123 and
  0.0115 m, time within 0.04 s, inside the zero-run spread); arms -1 through
  control, arms-waist and coordinated agree to 0.0012 m and 0.02 s; waist -1
  through control and coordinated to 0.0108 m. Command: `uv run python
  scripts/probe_locomanip_phases.py --output logs/locomanip-study/s5-mapping
  --masses 700,800 --lifecycles fresh,recycled --profiles
  control,arms-waist,coordinated --groups arms,waist --levels 0,-1 --arms
  zero,control/arms/-1,control/waist/-1,arms-waist/arms/0,arms-waist/arms/-1,coordinated/arms/0,coordinated/arms/-1,coordinated/waist/-1`.
- 2026-10-26 17:06-17:40 — history family smoke (`history-smoke/`, `0dbd1b4`,
  700 kg, fresh and recycled, nominal): history-10 and history-20 at level 0 match
  zero (identical outcomes, displacement within 0.0042 m, time within 0.06 s);
  arms -1 completes both conditions under both, as under the control.
- 2026-10-26 15:48 — first live build of the coordinated term failed: mjlab's
  `BaseAction` sized buffers from `action_dim` before grouping existed
  (`AttributeError: _residual_action_dim`). Fixed in `ed098ff`; config tests could
  not reach it because the term needs live controllers.

## tmux_launch

**Current:** nothing the campaign runs is a child process or is redirected.
`evaluation.tmux_launch.training_session` names this directory's
`<dir>_training` tmux session and, when it is absent, builds it with the user's
`training` shell function (`zsh -ic training`: a `tensorboard` window and a
`training` window; its closing `tmux attach` has no terminal and fails
harmlessly). The coordinator runs in that `training` window: invoked anywhere
else, the script retypes its own command there and returns, refusing a window
that is busy or outside the repo. From there it opens one named window per run
and types the bare command into it -- `train-<variant>-s<seed>`, then
`validate-<variant>-s<seed>-<iteration>` for each milestone -- finding each
process by the exact argv the pane's shell forked. Windows hold a shell, so
they stay open after their command exits, and they are the only log:
`train.log` and `validation-<iteration>.log` are gone, and the run directory
keeps scalars, parameters and manifests but never printed text. With no child
there is no exit status: `status.json` carries `tmux_session`, each run's
`tmux_window`, `training_pid`, `training_running` and a per-validation
`reported` (its `report.json` exists, the evaluator's last write) in place of
`training_exit_code` and `exit_code`. Training counts as complete when no
milestone is missing, the last being the final checkpoint. A coordinator that
stops leaves the trainer running.

**Re-measure if:** the `training` function changes its session or window
names, which `training_session` and `TRAINING_WINDOW` repeat; or the shell stops
forking a typed command as its direct child (an alias or wrapper around `uv`),
which the argv match would miss.

**History:**
- 2026-11-10 -- replaced `subprocess.Popen` into `train.log` and
  `subprocess.run` into `validation-<iteration>.log`. Under it the uv
  wrapper sat unreaped while the coordinator blocked on a validation, so
  `training_exit_code` read null for hours after training ended (the
  2026-10-28 and 2026-10-30 entries above). Checked with the real `training`
  function and zsh profile in an isolated tmux server: session built in 0.7 s,
  the sourced workspace importable in the `training` window, both exits
  detected. A window reads `pane_current_command = tmux` just after creation,
  hence `idle_pane`'s settling wait.

## credit variant

**Current:** `CREDIT` in `locomanip_study/config.py` is the one bundled spec,
untrained: `CREDIT_GAMMA = 0.999`, `CREDIT_STD = 0.15` held fixed
(`learn_std=False`, `std_range = (0.15, 0.15)`) and
`CREDIT_MASS_RANGE_KG = (550, 800)` under the same flat law. Rewards,
observations, actions, authority and every other PPO setting are the control's:
`study_ppo_cfg` applies the first two, and the other five specs keep
`locomanip_ppo_cfg` untouched, as do the production, feedback, motion and frozen
safety tasks. The three go together because each hides the others: a discount
that reaches the fall cannot move a mean the trust region pins, and neither shows
while 55% of the draw cannot change outcome. Ablate from a positive result; a
null result counts against the bundle, not against one member.

Read from the tensorboard logs of the six latest HRP5P runs, 256 envs x 64
steps, seed 42. The completion trend is `Episode_Metrics/task_complete`
regressed on the logging window's mean `cart_mass` and the iteration, from
iteration 100; it coincides with std shrinking, so it is not a mean effect:

| run | std on 0.05 floor from | DCM metric | `Train/mean_reward` | completion per 1000 it, mass-adjusted | r(completion, mass) | `policy_mean_rms` at end (slope per 1000 it) |
| --- | --- | --- | --- | --- | --- | --- |
| `2026-10-21_10-52-44_push-friction` (1479 it) | 902 | 0.42 -> 0.50 | 12.1 -> 17.3 | +0.064 +- 0.008 | -0.83 | 0.106 (+0.036) |
| `2026-10-22_10-00-47_no-magnitude-penalty` | 927 | 0.42 -> 0.53 | 12.6 -> 20.9 | +0.035 +- 0.005 | -0.82 | 0.145 (+0.066) |
| `2026-10-23_17-39-18_arm-scale-2x` | 746 | 0.40 -> 0.64 | 11.1 -> 23.4 | +0.007 +- 0.005 | -0.81 | 0.152 (+0.071) |
| `campaign-control-s42` (1708 it) | 862 | 0.42 -> 0.55 | 12.2 -> 19.4 | +0.031 +- 0.007 | -0.82 | 0.128 (+0.051) |
| `campaign-arms-waist-s42` | 450 | 0.45 -> 0.48 | 15.0 -> 17.0 | +0.014 +- 0.005 | -0.83 | 0.110 (+0.024) |
| `campaign-coordinated-s42` | 200 | 0.45 -> 0.46 | 14.6 -> 15.2 | +0.009 +- 0.005 | -0.82 | 0.068 (+0.010) |

`CREDIT_GAMMA`. The outcome is one late event. In
`campaign-arms-waist-s42/validation-1999`, reference arm (`model_1180`, 474
observed episodes): 239 failures at a median 46.2 s (p10 46.1, p90 47.9), 175 in
phase 5 and 64 in phase 6; 235 completions at 49.3 s; Hold (phase 4) lasts 33.0 s
before it. Returns 22.5 for a completion against 13.4 for a failure, of which
`contact_dcm_stability` pays 22.05 against 21.54 (coordinated candidate) -- the
gap is `termination_penalty` -4.0 and `upright` about -6. At 0.997 that fall
weighs 0.22 from 10 s earlier, 0.05 from 20 s and 0.005 from 35 s; at 0.999,
0.61, 0.37 and 0.17. `lam` stays 0.99.

`CREDIT_STD`. The learned std reached its floor in all six runs and stayed. In
the coordinated run the sampled request-rate RMS is 0.0716 against 0.0145 for
the mean, so about 96% of `residual_rate` is paid by noise, which is what a
learned std can shed. The floor also bounds the step: `KL ~ dmu^2 / (2 sigma^2)`
at `desired_kl = 0.02` allows a mean step of 0.01 at std 0.05 and 0.03 at 0.15.
Fixed rather than floored, because a learned std starting higher is pushed down
harder; 0.15 is the existing ceiling ([ppo.md](ppo.md#std_range)), so no new
ceiling is introduced.

Zero-mean noise probe, `logs/locomanip-study/exploration-noise-probe/`: study
control through `run_study_conditions`, 600/625/650/675/700 kg x 8 encoder
draws, seed 1001, fresh, 40 conditions per arm, a per-step
`tanh(N(0, sigma))` request on all 35 joints with no policy:

| sigma | completions | per mass 600/625/650/675/700 | outcome equal to sigma 0 | mean displacement / time change | `contact_dcm_stability` | `residual_magnitude` | `residual_rate` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 17/40 | 7/6/2/1/1 of 8 | -- | -- | 21.49 | 0.00 | 0.00 |
| 0.15 | 17/40 | 7/6/2/1/1 of 8 | 40/40 | 0.0101 m / 0.043 s | 17.50 | -1.80 | -3.59 |
| 0.20 | 17/40 | 7/6/2/1/1 of 8 | 40/40 | 0.0135 m / 0.09 s | 15.79 | -3.09 | -6.18 |

Reward columns are episode totals. Noise at either level changes no outcome, so
it is not itself a disturbance at this authority; it does cost 9.4 of 21.5
return at 0.15, which a fixed std cannot trade away and a learned one would.
0.20 passed too and was not taken, to stay inside the existing ceiling. No
worker or controller-start failures; one draw of the noise stream per arm.

`CREDIT_MASS_RANGE_KG`. Training completion follows the draw, at -0.283 to
-0.288 per 100 kg of window-mean mass in all six runs, and about 6.9 episodes
end per iteration (16,384 transitions over ~2,390-step episodes). The band is
the one [CART_MASS_RANGE_KG](locomanip-config-review.md#cart_mass_range_kg)
proposed; validation cohorts keep their own fixed masses.

**Re-measure if:** a reward term or weight, `lam`, `desired_kl`, the residual
scale or joint set, or the completion edge changes; or the variant is trained,
which replaces every expectation above with a measurement.

**History:**
- 2026-11-10 -- added from the readings above; not trained. Removing
  `residual_magnitude` was left out: `model_1660` already measured it as worse
  ([POSITION_REQUEST_WEIGHT](locomanip.md#position_request_weight)).

## G1_CREDIT

**Current:** `G1_CREDIT` in `locomanip_study/config.py` is `CREDIT` on the G1
profile with only its payload band changed, `G1_CREDIT_MASS_RANGE_KG =
(17.5, 25.5)`: HRP5P's 550-800 kg scaled by the ratio of the zero-residual 50%
edges, 20.9 / 650 kg (17.7-25.7, rounded to 0.5 kg). Gamma 0.999, fixed std
0.15, the flat law, rewards, observations, hardware-derived residual scales and
every other PPO setting are the HRP5P credit run's. On the measured G1 edge
(docs/locomanip.md#g1) the band runs from full completion (17 kg) to none
(24 kg and up), as 550-800 kg does on HRP5P's 600-700 kg transition. Its task is
`Mc-Mjlab-Locomanip-Study-Locomanipcontroller-52A2258-Lmc-G1-37.4Kg-Credit`,
registered alone.

The coordinator runs it with `--robot G1`, which defaults the variant to
`credit` and refuses `--reference`: there is no G1 control run, so no
`model_1180` analogue, and every milestone validates against zero residual on
the credit task itself (`--reference-task` the candidate's, no checkpoint), over
[G1_MASS_GRID](#g1_mass_grid). Labels gain a `g1-` prefix
(`train-g1-credit-s42`, run name `study-g1-credit-s42`):

```sh
uv run --no-sync python scripts/locomanip/run_locomanip_study.py --robot G1 --seed 42 --output logs/locomanip-study/campaign-g1-credit-s42
```

**Re-measure if:** the G1 edge moves (a controller rebuild, gait or feedforward
change), or the variant is trained.

**History:**
- 2026-12-03 -- added; not trained. Same day: `run_locomanip_study.py --robot G1`.
- 2026-12-04 -- `campaign-g1-credit-s42` finished (resumed once from
  `model_820`, [resume_seed](#resume_seed)). Full-range completion gain against
  zero residual, 95% interval: 200 +0.529 [0.492, 0.565], 400 +0.562 [0.535,
  0.590], 600 +0.154 [0.104, 0.204], 800 +0.265 [0.210, 0.317], 1000 +0.573
  [0.548, 0.598], 1200-1800 +0.556 to +0.571, 1999 +0.560 [0.531, 0.588].
  Failure and timeout gates pass at 400 and from 1000 on; 600 and 800 are the
  collapsed stretch. Combined failures per 480: reference 275, `model_1999` 6,
  `model_1000` 0. Walking passes everywhere under the 2026-12-04
  [HALT_FLOOR](#halt_floor). Validations after the first took about 52 min each
  on the reused reference arm ([find_reference](#find_reference)).
- 2026-12-05 -- seeds 43 and 44 (`campaign-g1-credit-s43`, `-s44`), `model_1999`
  only, each measuring its own reference (about 1 h 40 min per validation).
  Completion gain, 95% interval: s43 +0.565 [0.535, 0.594], s44 +0.565 [0.540,
  0.590]. Combined failures per 480, reference / candidate: s43 277 / 6 (29.5 kg
  2, 31 kg 4), s44 272 / 1 (28 kg); no timeouts. s43 walks: 0 halted, completions
  0.97 m at least, per-mass medians 1.10-1.43 m against the reference's 2.40 m
  (ratio 0.509). s44 stands: 477 of 479 completions halted, median 0.03 m
  (-0.47 to 0.96 m, ratio 0.033), with the full 33.1 s in phase 4 and the episode
  ending at 39.1 s like the reference's, so `task_complete` comes from the
  controller's phase sequence, not distance. Median `forward_cart_lag` 0.961
  (s43 0.024). It fails criterion 6 alone; survival alone would have passed it.
  Training-time `Episode_Metrics/robot_displacement` splits by iteration 200:
  s42 and s43 1.1-1.9 m from then on, s44 0.10-0.81 m.
- 2026-12-05 -- seed 45 (`campaign-g1-credit-s45`, exploratory, see
  Amendments), `model_1999`: completion gain +0.571 [0.546, 0.596]; combined
  failures reference 274, candidate 0; no timeouts. It shuffles: 394 of 480
  completions halted, median 0.55 m (0.17-1.00 m, per-mass medians 0.48-0.63 m,
  ratio 0.243) against the reference's 2.40 m; median `forward_cart_lag` 0.969.
  Fails criterion 6. Training-time displacement, 200-iteration means: 0.96,
  0.72, 0.32, then 0.43-0.87 m. Two of four G1 seeds pass criterion 6.
- 2026-12-16 -- band moved from 19-27.5 to 17.5-25.5 kg with the edge, on
  controller `52a2258` and the 37.4 kg robot. Every campaign above trained on
  19-27.5 kg, `b18d036` and 33.34 kg, so none compares with a run after it.

## G1_WALK_GATE

**Current:** `G1_CREDIT_WALK` (`credit-walk`, task
`Mc-Mjlab-Locomanip-Study-Locomanipcontroller-52A2258-Lmc-G1-37.4Kg-Credit-Walk`) is
[G1_CREDIT](#g1_credit) with one change: `contact_dcm_stability` becomes
`walking_contact_dcm_stability`, the same score multiplied by a 0/1 gate. The
gate is 0 when both hands are in Hold, the Hold has lasted `onset_s` (2.8 s)
plus `window_s` (3.0 s), and the root covered less than `min_speed_m_s` (0.02
m/s) times the window along its heading over the last 3.0 s. Everywhere else it
is 1. Weight, every other term, actions, observations, events and PPO settings
are G1 credit's.

A product, not a bonus, so that walking cannot be traded for stability: a stalled
step scores 0 however stable it is, and the stability score is the only reward
term with a positive weight (`test_g1_credit_walk_gates_only_the_stability_reward`).
Going faster than the threshold earns nothing either, so stability is not traded
for distance. What a stall still saves is penalty: per episode the other terms
total about -0.36, and a fall costs -200 x 0.02 s = -4 plus the remaining
stability, against about 21 of gated stability over the 27 s of Hold the gate
covers.

- `onset_s`: the G1 baseline holds still for its first 2.62-2.80 s of Hold (Hold
  starts at 4.52 s) before LocomanipController takes a step, across 17, 22 and
  26 kg and both traced seeds. It then walks until Hold ends.
- `window_s`: a stride makes speed pulse. Slowest windowed speed per run after
  Hold + 4 s, m/s (`campaign-g1-credit-s42/trace-1999-walk`,
  `campaign-g1-credit-s44/trace-1999-walk`, seed 1001, 17/22/26 kg, two fresh
  draws; the custom cohort warms recycled rows at its 600 kg default, which G1
  fails, so they are excluded):

  | Window | s42 `model_1999` | baseline | s44 `model_1999` |
  | --- | --- | --- | --- |
  | 1 s | 0.005-0.014 | 0.026-0.029 | -0.043 to -0.015 |
  | 2 s | 0.021-0.030 | 0.035-0.038 | -0.025 to -0.002 |
  | 3 s | 0.024-0.027 | 0.040-0.041 | -0.012 to 0.001 |

- `min_speed_m_s`: criterion 6's floor, 0.3 of the baseline's ~0.075 m/s walk,
  is 0.022 m/s on average; 0.02 sits under seed 42's slowest 3 s window and
  above every seed-44 window. A policy that creeps at exactly the gate covers
  about 0.7 m, near the [HALT_FLOOR](#halt_floor).

**Re-measure if:** the Hold timing, gait or walk speed of LocomanipController on
G1 changes, or the gate is used on another robot.

**History:**
- 2026-12-05 -- added, untrained. Live check
  (`logs/locomanip-study/g1-credit-walk-gate-check`, 22 kg, seed 1001): s44
  `model_1999` on the gated task (fresh rows) earns 0 on 94% of its steps once
  walking is due
  (0.950 mean before, 0.063 after), 11.62 stability for the episode against
  about 25 ungated. The baseline earns 0 on 2% of its steps, all in the last
  0.5 s before it tips over at 34.5-35.0 s (0.76 rad); none while walking.
- 2026-12-06 -- seed 44 trained on the gate (`campaign-g1-credit-walk-s44`, about
  7 h, then 1 h 50 min to validate `model_1999`): completion gain +0.560 [0.535,
  0.585]; combined failures per 480, reference 270, candidate 1 (29.5 kg). It
  walks: 0 halted, completions 1.08-1.63 m, per-mass medians 1.28-1.43 m against
  the reference's 2.40 m (ratio 0.560), where ungated s44 stood at 0.03 m.
  Criterion 6 passes. Training-time displacement, 200-iteration means: 1.20, 1.80,
  then 1.50-1.67 m, never the ungated s44's drop below 0.81 m.
- 2026-12-07 -- seeds 45 and 42 on the gate (`campaign-g1-credit-walk-s45`,
  `-s42`, about 7 h each plus 1 h 50 min validating `model_1999`). Completion
  gain, 95% interval: s45 +0.546 [0.519, 0.573], s42 +0.563 [0.535, 0.590].
  Combined failures per 480, reference / candidate: s45 269 / 7, two of them the
  seed 1001 28 kg repeat 2 draw failing to start in both arms; s42 275 / 5, one a
  start failure on that draw, four at 31 kg. No timeouts. Both walk: 0 halted;
  s45 completions 1.30-1.68 m, per-mass medians 1.38-1.57 m (ratio 0.605),
  where ungated s45 crept 0.55 m; s42 1.00-1.51 m, medians 1.18-1.37 m (ratio
  0.522), where ungated s42 walked a median 1.45 m, also 0 halted
  (`rescored-report.json`; its 16 were at the old 0.5 floor). Training-time
  displacement, 200-iteration means: s45 1.41-1.89 m, s42 1.08-1.60 m. Three of
  three gated seeds pass criterion 6, against two of four ungated.
- 2026-12-08 -- seed 43 on the gate (`campaign-g1-credit-walk-s43`, 9 h 28 min
  to train and validate `model_1999`): completion gain +0.575 [0.550, 0.600];
  combined failures per 480, reference 276, candidate 0; no timeouts, worker or
  controller start failures. It walks: 0 halted, completions 0.89-1.50 m,
  per-mass medians 1.06-1.40 m against the reference's 2.40 m (ratio 0.557),
  where ungated s43 walked medians 1.10-1.43 m (ratio 0.509). Training-time
  displacement, 200-iteration means: 1.03-1.47 m. Four of four gated seeds pass
  criterion 6, against two of four ungated.
- 2026-12-16 -- gate re-checked on controller `52a2258` at 37.4 kg and kept: zero
  residual, 14/17/20/22 kg, seed 1001, four fresh draws each. Over the 11 completed
  runs the slowest 3 s window after Hold + 5.8 s is 0.035-0.046 m/s, so none of
  their steps falls under 0.02. Hold still starts at 4.52 s and lasts 33.1 s.

## G1_MASS_GRID

**Current:** `--robot G1` on `run_locomanip_study.py` and
`evaluate_locomanip_study.py` swaps the cohort's three HRP5P mass axes for
`ROBOT_GRIDS["G1"]` in `evaluation/study_cohort.py`; seeds, draws, lifecycles and
the held-out and nominal presets are unchanged, so validation is still 480
conditions per arm. Each axis keeps HRP5P's layout on G1's measured edge
(docs/locomanip.md#g1, full completion to 20 kg, none from 24 kg) rather than a
straight rescale, which would land between kilograms:

| axis | HRP5P | G1 |
| --- | --- | --- |
| `masses` | 4 at 50 kg below 600, 9 at 25 kg over 600-800, 850, 900 | 14, 15.5, 17, 18.5; 20-28 at 1 kg; 29.5, 31 |
| `transition_masses` | 600-800 at 25 kg | 20-28 at 1 kg |
| `warmup_mass_kg` | 600 | 17 |

The warm-up is the nominal zero-residual episode a recycled row must complete
before its target one; one that falls leaves the row unmeasured, and any
unmeasured row withholds the report's full-range estimate. 600 kg was the
heaviest cart HRP5P always completed. G1 uses 17 kg, two grid steps below 20 kg:
there, `campaign-g1-credit-s42/validation-200` lost 4 of 480 warm-ups (1
reference, 3 candidate; zero residual and nominal in both arms), while zero
residual completed 32/32 at 17 and at 18.5 kg even with encoder draws. The
cohort writes the warm-up mass into every row, and `cohort.json` records all
three axes; older files rescore with the HRP5P defaults.

**Re-measure if:** the G1 edge moves, which shifts all three axes with it.

**History:**
- 2026-12-03 -- added with the G1 coordinator mode, warm-up 20 kg (4/4 at 20 kg,
  7/8 and 6/8 at 21 kg on the two builds). Same day: 17 kg after validation-200
  came back `not_measured` on 4 fallen warm-ups.
- 2026-12-16 -- kept when the edge fell to 20.9 kg (docs/locomanip.md#g1): the
  20-28 kg transition axis still starts near full completion (14/16 at 20 kg), and
  17 kg, the warm-up, still completes 16/16.

## find_reference

**Current:** `evaluate_locomanip_study.py` reuses a checkpoint-less (zero
residual) reference arm that a sibling study folder already measured instead of
running it again. On the G1 campaign that halves each milestone: an arm is 15
batches of about 6.3 min on 4 workers beside training, so 1.6 of 3.2 h.
`evaluation/study_reference.py` accepts a sibling only if it measured the arm
itself (`reference_source` null), every `REFERENCE_FIELDS` entry of its
`cohort.json` equals this run's, its head carried no uncommitted edit under
`src/` or `etc/` and `git diff` from that head to the working tree is empty
there, and its reference rows cover every condition. Controller files are
checked after the candidate arm: if any candidate batch's
`controller_provenance` fails `provenance_matches` against the reused one, the
reference is measured afresh. `cohort.json` and `report.json` record the reused
folder as `reference_source`; copied retry entries carry `source`. Runs are not
bitwise repeatable ([Zero-policy repeatability](#zero-policy-repeatability)), so
every milestone is then compared against one shared draw of the reference
rather than its own. `--fresh-reference`, `--trace`, `--reverse` and
`--pd-telemetry` always measure it.

**History:**
- 2026-12-03 -- added while `campaign-g1-credit-s42` validated its first
  milestone, so `validation-200` measures the reference and later milestones
  reuse it.

## resume_seed

**Current:** `run_locomanip_study.py --resume`, with the seed's original
`--robot`/`--variant`/`--seed`/`--output`, continues a stopped seed in place; it refuses
while the last trainer still runs. `--attach`, with the same arguments, is for
when only the coordinator stopped: it follows that live trainer and never starts
or stops training (`attachments`). `--resume` loads the furthest checkpoint across
the seed's run folders into a new run folder (`--agent.resume True`,
`--agent.load-run`/`--agent.load-checkpoint` escaped to that one file), and cuts
`--agent.max-iterations` to the budget minus that iteration: rsl_rl counts on from
the loaded iteration and repeats it once, so the run still ends at `model_1999`.
Each milestone validates from the first run that saved it, never a resumed
run's re-save of its starting iteration. With either, an unfinished validation is dropped
from `evaluations`, its folder renamed `-interrupted-<n>` and recorded under that
start, and rerun; [find_reference](#find_reference) reuses that folder's
reference arm if it finished. `resumes` in `status.json` records each start's
checkpoint, source and command. A report that withholds its gain (`not_measured`)
is logged with its verdict and unmeasured count.

**History:**
- 2026-12-03 17:51 -- `campaign-g1-credit-s42` was killed by systemd-oomd at about
  iteration 823 (`model_820` at 17:49): its tmux scope held 28.6 GB, validation-200
  11.6 GB with the evaluator grown from 4.3 to 8.3 GB RSS over its batches, and
  swap was 6 of 7 GB full. `--resume` was added and the seed resumed from
  `model_820`.
- 2026-12-03 -- that first run had already collapsed: mean `task_complete` per 100
  iterations 0.99 (500-599), 0.91 (600-699), 0.404 (700-799), 0.615 (800-822),
  `fell_over` 0.63 over 700-799, no controller or worker failures; value loss rose
  from 0.0017 at 540 to 1.43 at 720, the learning rate held at 1.32e-4 from 600.
  The resume restored that rate from the optimizer state and the adaptive rule
  raised it to 2.96e-4 within two updates (low KL); `task_complete` was 0.33 at 840,
  0.88 at 860 and 1.0 from 920, value loss 0.004. Milestones 600 and 800 come
  from the collapse, 1000 on from the recovered run.

## credit seeds

**Current:** seeds 43 and 44 of the credit variant, queued in one coordinator
so they train one after the other (`--seed 43 44`, `--output` with `{seed}`),
each validating only `model_1999` (`--validate-at 1999`). That is the best
seed-42 checkpoint on the primary statistic: full-range completion gain
+0.490 [0.452, 0.527] against `model_1180`, ahead of 1600 and 1800 (+0.477
each); the transition-band gains of the three are 0.611-0.615. Every
other checkpoint is still saved every 20 iterations, so a wider schedule can be
validated later without retraining. Before each seed the coordinator checks
that HEAD has not moved and the tree is clean, and stops the queue otherwise:
the checkout is shared and the queue runs about 20 h.

**Re-measure if:** a seed's `model_1999` loses the paired gain, which reopens
checkpoint selection for that seed.

**History:**
- 2026-11-12 -- seed 42 finished all ten validations: every checkpoint positive,
  failure gates passing from 400 on, no worker failures.
- 2026-11-13/14 -- `model_1999` of seeds 43, 44 and the seed-43 control
  (slot 11), each against `model_1180` on the 480-condition cohort:

  | Run | Completed, reference -> run | Full-range gain (95% CI) | Transition gain | Jointly-completed displacement ratio |
  | --- | --- | --- | --- | --- |
  | credit-s43 | 234 -> 472 | +0.496 [0.456, 0.535] | +0.622 | 0.947 |
  | credit-s44 | 235 -> 472 | +0.494 [0.456, 0.533] | +0.618 | 1.007 |
  | control-s43 | 236 -> 216 | -0.042 [-0.069, -0.017] | -0.066 [-0.108, -0.028] | 0.978 |

  Failure and incomplete gates pass for both credit seeds and fail for the
  control; no worker failures, 7-8 controller start failures per report.

## Frozen candidate

**Current:** credit seed 42 `model_1999` (task
`Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Credit`, trained at
`2731f4d`, SHA-256
`b7ede105c1c4bc313d9dc6ee5013257ac7dc10f6e3742cbbe8fc868c2d20cdd6`) is frozen for
held-out qualification. Selection order is safety, safe completion, then physical
demand. Neighbouring saved checkpoints against `model_1180` (SHA-256
`dd5530445dfa…6300`) on the 480-condition validation cohort, source `3db8d23`:

| Checkpoint | Completed, reference -> candidate | Full-range gain (95% CI) | Transition gain | Failures (first-step controller) | Halted |
| --- | --- | --- | --- | --- | --- |
| 1800 | 235 -> 464 | +0.477 [0.435, 0.517] | +0.615 | 16 (2) | 0 |
| 1960 | 237 -> 468 | +0.481 [0.442, 0.521] | +0.615 | 12 (4) | 0 |
| 1980 | 237 -> 472 | +0.490 [0.452, 0.527] | +0.615 | 8 (4) | 0 |
| 1999 | 237 -> 472 | +0.490 [0.452, 0.527] | +0.611 | 8 (4) | 0 |

1980 and 1999 fail the same four conditions (seed 1001 900 kg repeat 5 and seed
1002 900 kg repeat 4, both lifecycles) and differ only in which four first-step
controller failures they draw. Those follow the encoder draw under every policy,
zero included (seed 1001 650 kg repeat 1 and 850 kg repeat 3, seed 1002 700 kg
repeat 3); which lifecycle fails varies between runs. 1800 and 1960 still fail
seed 1001 850 kg repeat 2, the draw seed 44 falls on. Physical demand was not
measured for 1980: two policies with identical outcomes, so 1999 was taken as
the scheduled final checkpoint and the one with zero-reference and PD evidence.

Against zero residual (`validation-1999-zero`, `--pd-telemetry`): completed
187 -> 472, gain +0.594 [0.560, 0.625], transition +0.781 [0.733, 0.826];
failures 293 -> 8; halted 0 -> 0; jointly-completed displacement ratio 0.965;
no worker failures. Share of the 32 episodes per mass with any joint at its
torque limit, zero -> credit: arms 6-81% from 650 kg -> 0 except 6% at 900 kg;
legs up to 41% -> 0 everywhere; wrists 12-100% from 600 kg -> 0 up to 700 kg,
then 6-25% and 50% at 900 kg. Credit raises the median wrist peak below 600 kg
(0.66-0.83 of the limit against 0.36-0.62), without saturating. Zero-residual
episodes mostly saturate in the seconds before they fall, so heavy-mass
comparisons favour the arm that completes.

Held-out (`--held-out`: seeds 2001-2003, 32 draws, 2,880 conditions per arm),
both with `--pd-telemetry --batch-size 32 --workers 4`, run in parallel in
`mc_mjlab_training`:
`campaign-credit-s42/held-out-1999` against `model_1180` and
`campaign-credit-s42/held-out-1999-zero` against zero residual.

Held-out results (source `1212cec`, 0 worker failures, 5 controller start
failures per run, 2 of them in the candidate arm):

| Reference | Completed, reference -> candidate | Full-range gain (95% CI) | Transition gain (95% CI) | Displacement ratio | Halted, reference / candidate |
| --- | --- | --- | --- | --- | --- |
| `model_1180` | 1,457 -> 2,802 | +0.467 [0.451, 0.482] | +0.595 [0.573, 0.619] | 0.976 | 2 / 0 |
| zero residual | 1,216 -> 2,802 | +0.551 [0.536, 0.565] | +0.733 [0.711, 0.754] | 0.967 | 1 / 0 |

No mass stratum shows a failure or incomplete increase against either
reference. The candidate's 76 non-start failures sit at 725 kg and above:
850 kg 18/192, 900 kg 50/192, against 0/32 and 4/32 on validation. Per-seed
spread is wide (850 kg: 12, 2 and 4 of 64 for seeds 2001-2003), so two
validation seeds cannot pin the heavy-mass rate. The two candidate arms agree
on all 2,880 conditions. PD saturation (episodes with any saturated joint)
falls in every group: arms at most 8% (900 kg) against 70-97% for both
references from 775 kg; legs 0 against up to 36%; wrists 0-11% up to 775 kg,
then 19/27/49% against 81-99%. The only rise is wrists at 550 kg: 4 of 192
completed episodes (2 draws), peak 1.05 of the limit, longest continuous 35 ms,
against 0 for both references.

Nominal (`--nominal`: no encoder bias, seeds 1001-1002, 8 identical repeats,
480 conditions per arm), source `9b36203`, 10:26-13:44 in parallel:
`nominal-1999` and `nominal-1999-zero`. Every repeat of a mass gives the same
outcome in every arm, and the two candidate arms agree on all 480. Zero residual
completes through 625 kg, `model_1180` through 675 kg, credit all 15 masses
through 900 kg. All 192 cases both references complete are completed by credit
(criterion 3). Displacement ratio 0.970 against `model_1180`, 0.960 against
zero; no halted runs, worker or controller start failures. Credit saturates no
joint in any group (wrist peak 0.99 of the limit); zero residual saturates the
wrists from 675 kg and `model_1180` from 700 kg.

**Re-measure if:** the candidate's task, checkpoint or controller provenance
changes. Held-out results do not reopen selection.

**History:**
- 2026-11-16 -- frozen after validation-1960/1980 (14:53-18:10, in parallel).
- 2026-11-17 20:11 -- the workspace observers were rebuilt mid-run:
  state-observation `01e38f31` -> `76f189ee` (arnaud/master) and
  mc_state_observation `d3ea3ec` -> `f6ead67` (arnaud/main). Each batch spawns
  fresh workers, so the old build ran reference batches 0-81 of `held-out-1999`
  and 0-82 of `held-out-1999-zero`; every later batch, the whole candidate arm
  included, ran on the new build (verified from the workers' mapped libraries).
  The change is meant to be purely additive (LocomanipController's Attitude
  observer keeps its filter settings; only the input API moved). Checkpoint
  provenance does not hash observer libraries, so nothing flagged it. Kept
  as-is, by decision.

## HALT_FLOOR

**Current:** criterion 6's walking check. A completed run is *halted* when it
covers under `HALT_FLOOR` (0.3) of the reference's walk at its mass: a
least-squares line through the reference arm's completed runs, flat when they
share one mass, extrapolated past the heaviest mass the reference completes.
`no_halting_increase`, reported again as `walking_preserved`, requires no more
halted runs than the reference. It counts every completion, so the heavy carts
only the candidate completes are checked too. Distance is not judged:
`jointly_completed_displacement_ratio` is still reported and gates nothing.

Walking falls with mass even for the reference (credit-s42 validation-1999,
reference medians 0.936 m at 400 kg to 0.633 m at 750 kg). The fitted line
reaches 0.454-0.476 m at 900 kg across the archived validations, below the
0.524-0.564 m median credit completion there, so the extrapolated floor errs
lenient. Rescored over 44 reports, the 34 archived HRP5P ones and G1
credit-s42's ten (`scripts/locomanip/rescore_locomanip_study.py`): every
candidate has 0 halted completions per 480 except credit-s42 `model_1000` (1)
and credit-s44 `model_1999` (1: `seed=1001/mass=850/repeat=2/lifecycle=recycled`,
0.152 m against 0.518 m expected, 0.29 of it, so it sits just under the floor;
28 degrees maximum tilt, 0.598 m minimum height; other 850 kg completions stay
within 11.6 degrees and above 0.721 m). Jointly-completed ratios span
0.947-1.016 on HRP5P and 0.46-0.67 on G1, whose shortest completion, 0.89 m,
clears a floor of about 0.72 m.

**Re-measure if:** the walk's duration or the push phases change, or the
reference's completions stop falling roughly linearly with mass.

**History:**
- 2026-12-05 -- first stand-still caught: G1 credit-s44 `model_1999`, 477 of
  479 completions halted, median 0.03 m ([G1_CREDIT](#g1_credit)). G1 s43
  had none, its shortest completion 0.97 m.
- 2026-12-04 -- 0.5 became 0.3 and the 90% ratio was dropped, user decision
  (see Amendments). At 0.5 G1 credit-s42 had 0-435 halted completions per 480
  (16 at `model_1999`), none at 0.3, walking 1.1-1.5 m where its reference
  walks 2.4 m, both ending at 39.1 s. On HRP5P four verdicts flip to walking,
  each one completion between 0.3 and 0.5 of its expected walk: arms-waist 400,
  1400 and 1999, credit-s42 1400. Credit-s42 1000 (2 halts, now 1) and credit-s44
  1999 still fail. No HRP5P ratio was under 0.9, so dropping it changed nothing
  there. The 2026-11-16 `rescored-report.json` files were overwritten.
- 2026-11-16 -- the seed-44 halt traced (`campaign-credit-s44/trace-1999-850kg`,
  against seed 42 on seed 1001 850 kg, three draws, both lifecycles): no stall.
  It walks with every other run through Hold (~0.62 m by 47.5 s), then after
  release falls backwards as `task_complete` ends the episode at 49.2 s: -0.63
  m/s, base 0.753 -> 0.715 m, right foot 0.49 -> 0.19 kN. The rerun ended at
  0.283 m (validation 0.152 m), its fresh twin at 0.396 m (validation 0.574 m).
  Probe `end-stability/` (600-900 kg every 50, seed 1001, 4 draws, both
  lifecycles, `--trace`): of 233 completions across zero, control-s43,
  `model_1180` and credit s42/s43/s44, only that draw on s44 ends faster than
  -0.15 m/s backwards (-0.99 fresh, -0.73 recycled); every other ends at
  -0.03 m/s or forwards. No completion criterion change.
- 2026-11-16 -- replaced a 95% jointly-completed ratio alone. It rejected
  credit-s43 (0.947; 0.94-0.97 at every mass including 400 kg, unchanged
  end time) for shorter strides, and could not see a stall: it compares only
  runs both arms complete, which excludes the heavy carts the credit gain comes
  from, and averages a single halt away.

## objective_audit

**Current:** `audit_locomanip_objective.py <probe>` ranks matched episodes per
condition: safe successes against failures and timeouts without completion, by
undiscounted total, discounted return from the start and from fresh bilateral
Hold, each with and without a steady-state bootstrap on truncated endings
(completion and time limit are both `time_out=True`). Objectives: current,
candidate (DCM replaced by `is_alive` at 1.0), and both without residual costs.
Admission rule: a defect in more than half of the pairs of some measure under the
current objective, and none left under the candidate. The termination penalty is
scaled by the 0.02 s step: one fall costs -4.0, not -200.

**Re-measure if:** reward terms, weights, step size, gamma (0.997) or the
termination time-out flags change.

**History:**
- 2026-10-26 — on `phase-smoke` (700 kg), zero and `original` failures outrank
  constant arms -1 successes under both objectives because the constant request
  pays -24.6 residual magnitude over 49 s; without residual costs the current
  objective still prefers the failures on every discounted measure while the
  alive objective does not. Constant requests are not a learned policy; the
  verdict waits for the S4 nominal traces.

## study_scenarios

**Current:** `--scenario` applies one sensitivity setting to both arms: encoder
bias (with encoder-draw cohorts), actor white noise, both, base-velocity bias
(+/-0.02, +/-0.05 m/s per axis), IMU mounting rotation of base velocities and
gravity (+/-1, +/-2 deg roll or pitch), Ornstein-Uhlenbeck velocity error
(0.02/0.05 m/s RMS, 0.1/0.5 s), installed PD gains x0.9/1.1 (scaled once after
the action term installs `PDgains_sim`, never the armature defaults), actuator
delay 2/4/10 ms, foot friction x0.9/1.1 (foot geoms and floor together, since
contacts take the larger coefficient) and cart pair friction x0.9/1.1.
Observation corruption is declared through `noise`, which the policy interface
excludes, so checkpoints still validate. White and correlated noise use immutable
condition/channel streams indexed by episode time (`df799f8`); repeated reads,
batch ordering and partial resets cannot advance surviving rows' noise. The
controller's own IMU feed is not rotated. Earlier noisy sensitivity runs used
the global generator and cannot establish matched-noise effects.

**Re-measure if:** observation terms, actuator configs or contact definitions
change.

**History:**
- 2026-10-26 16:48-17:06 — Hold handover (`handover/`, `07b2f84`, 700/800 kg,
  fresh and recycled, nominal): executed residual is exactly 0 before fresh
  bilateral Hold in every handover episode. Arms -1 from Hold entry only
  completes all four conditions (sustained-Hold tilt 0.084-0.137 rad, against
  0.594-0.602 for zero); `original` from Hold entry reproduces its nominal
  outcomes (700 kg collapse, 800 kg tilt fall). Command: `uv run python
  scripts/probe_locomanip_phases.py --output logs/locomanip-study/handover
  --masses 700,800 --lifecycles fresh,recycled --references
  logs/locomanip-study/references.json --groups arms --levels -1 --handover
  --arms zero,handover/control/arms/-1,handover/original`.
- 2026-10-26 15:57-16:15 — `check_worker_replacement.py` (`d8df874`): SIGKILL
  of worker `0_1_0` 60 s into the reference arm of the smoke cohort; exactly its
  two 400 kg conditions reported worker failures and were retried in attempt 1;
  12/12 records measured, evaluator exit 0, and outcomes agree with the earlier
  zero runs (8 sources, displacement spread 0.017 m, time 0.06 s). The first
  harness attempt crashed on `/proc` names with spaces and is not a result.
- 2026-10-26 17:05-18:10 — remaining sensitivity (`sensitivity/`, one fresh
  nominal condition per mass): 10 ms delay and foot friction x0.9 leave every arm
  at its nominal limit (references 650 kg, combined -1 all of 600-800); velocity
  bias x +/-0.05 m/s, IMU pitch +/-2 deg, velocity error 0.05 m/s/0.5 s and white
  noise leave `original` and `arms_2x` completing 600 and 650 kg.
- 2026-10-26 17:05- — gain sensitivity (`sensitivity/`, `51c3d61`, fresh,
  nominal, one condition per mass): installed gains x0.9 make zero and both
  references fail at every mass from 600 kg (nominally they complete 600, and the
  references 650), while combined -1 completes 600-800 kg; gains x1.1 let zero
  and the references complete 600-700 kg and fail at 800, combined -1 again
  completes all four. Outcomes are very sensitive to +/-10% on the installed gains.
- 2026-10-26 16:17-17:04 — scenario smoke (`8f81e2b`), zero versus `original`
  at 650 kg fresh (`docs/locomanip-study-scenario-smoke.json`; one condition each,
  so no rate is estimated). `original` completes (49.3 s) under 10 ms delay, foot
  friction x1.1, cart friction x0.9, IMU pitch +2 deg, velocity bias x +0.05 m/s,
  velocity error 0.05 m/s/0.5 s and white noise; installed gains x0.9 make it fall
  (46.1 s). Zero ignores observations, so the observation scenarios leave it at
  its nominal collapse (47.7-48.0 s); cart friction x0.9 lets zero complete. Each
  run's `applied` record shows the change installed (friction 1.0 -> scaled on
  both feet and the terrain; cart pair tangential [0.5, 0.05]).

## identification

**Current:** `IdentificationLog` is the shared format (seconds, radians, N m;
`joint_names` fixes column order; frames declared; strict validation;
compressed `.npz` with a JSON header). Fits: whole-sample delay plus first-order
lag (grid then local refinement), free-decay frequency and damping, static-push
stiffness, single-frequency gain and phase; step and sine probe generators;
held-out prediction error. Synthetic recovery within 1 ms delay, 10% lag, 2%
frequency, 10% damping. `LagCompliance` stays the identity unless given a
calibration whose SHA-256 matches and whose `source` is `robot`; its lag uses
exact discretization (stable for every tau > 0) and compliance subtracts
effort/stiffness from the motor angle. Simulator check on the 700 kg zero trace
(`identify_joint_dynamics.py`, first half fitted, second half predicted): delays
0-4 ms, several time constants at the 0.43 ms floor, held-out RMSE 0.007-0.078
rad, dominated by load droop a pure lag cannot represent.

**Re-measure if:** a robot log is supplied, or the PD path or physics step
changes.

Calibration procedure (not performed; no robot data exists): record each joint
with `step_probe`/`sine_probe` residuals of a few hundredths of a radian while
the robot stands supported, in the shared log with motor and, where available,
link encoders; fit on alternate segments and accept only if held-out RMSE stays
within the fit RMSE; write `{"source": "robot", "joints": {...}}`, hash it and pass
the hash to `load_calibration`.

## S1 implementation record

**Current:** `locomanip_study` registers an independent original-scale control;
production and frozen safety are untouched. `freeze_locomanip_references.py`
records exact checkpoint/configuration hashes, dependency revisions and external
controller provenance without constructing an environment. Provenance comparison
does not count as a successful runner load.

**Re-measure if:** references, installed controller inputs or dependencies change.

**History:**
- 2026-10-26 — `uv run pytest -q tests/test_locomanip_study.py`: 1 passed;
  original authority and both production robot registrations checked. Targeted
  Ruff passed. Plan commit: `a707545`. Existing tmux `mc_mjlab_training:1.1` is
  TensorBoard, not training; `mc_mjlab_training:2.1` is an idle shell. No campaign
  job launched. Next: freeze inventory, then validate actual runner loads with
  separate-arm S2 rollouts.
