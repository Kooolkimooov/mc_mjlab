# Locomanip training configuration review

A reading of the HRP5P position-residual configuration at `ea6c006`, 2026-11-10,
from the source, the notes in this directory and the campaign reports under
`logs/locomanip-study/`. Nothing was trained or rolled out for it. Each section
separates what earlier measurements already show from what is only inferred;
the inferred parts are proposals, not results, and none of them amends
[locomanip-study-plan.md](locomanip-study-plan.md) until its owner says so.

## Review verdict

**Current:** the objective is the most likely bottleneck, ahead of action space
and observation history. Two full action-space screens were negative under it,
and the reward audit already recorded that it ranks failures above successes.
The order this review would spend compute in:

1. Close the coordinated screen as rejected
   ([campaign-coordinated-s42 final validations](#campaign-coordinated-s42-final-validations)).
2. One objective run before history-10/20
   ([request cost against the alive reward](#request-cost-against-the-alive-reward),
   [S7 admission rule](#s7-admission-rule)).
3. Narrow the payload draw ([CART_MASS_RANGE_KG](#cart_mass_range_kg)) and cut
   the validation cost ([validation cost](#validation-cost)) so later variants
   are cheaper to reject.

**Re-measure if:** any learned policy completes above 700 kg, which would be the
first evidence against this ordering.

**History:** 2026-11-10 -- written from a code and artifact review.

## Request cost against the alive reward

**Current:** mjlab scales every reward by `step_dt = 0.02`, which puts the terms
of [`_rewards`](../src/mc_mjlab/tasks/locomanip/locomanip_residual_env_cfg.py)
on this footing (arithmetic from the configured weights, not a new measurement):

| Term | Per step | Per ~50 s episode |
| --- | --- | --- |
| `contact_dcm_stability`, weight 1.0, measured mean 0.46-0.58 | about +0.01 | about +25 |
| `residual_magnitude`, -0.05, ten arm joints requested at -1 | -0.01 | -24.6 (measured, objective audit) |
| `termination_penalty`, -200, once | -- | -4 |

`requested_action_l2` sums squares over joints, so the cost grows with the
number of saturated joints. The one behaviour the probes found that carries
800 kg -- arms at a constant -1 -- therefore cancels the whole positive reward
and costs about six falls. At the production 2x arm scale the same radians cost
a quarter (-0.0025 per step), which is still a quarter of the alive reward.

Measurements already in this directory that agree:

- [Objective ranking audit](locomanip-study-plan.md#objective-ranking-audit):
  failures score at least the matched success in 354/541 pairs discounted, and
  411/541 with residual costs removed, so the DCM term prefers the failing runs
  on its own.
- [residual_scale_gains](locomanip.md#residual_scale_gains): within run
  `2026-10-23_17-39-18_arm-scale-2x`, `model_1999` against `model_1280` raised
  `contact_dcm_stability` 0.576 -> 0.726 while the completion edge fell
  687 -> 672 kg (576 episodes per arm). The policy optimised what it is paid for.
- No policy or baseline completes above 700 kg, although constant arms -1
  completes to 800 kg.

**Proposal (untested):** one run with `is_alive` at 1.0 replacing
`contact_dcm_stability`, `residual_rate` kept, and `residual_magnitude` either
removed or not charged while both hands are in Hold. `model_1660` (magnitude
cost removed, DCM kept; edge 671 kg against 682 kg) does not test this: it kept
the term the audit says misranks.

**Re-measure if:** a reward weight, `step_dt`, the residual scale or the joint
count of the residual changes; redo the table before reading it.

**History:** 2026-11-10 -- derived during the review.

## S7 admission rule

**Current:** S7 rejected the `is_alive` candidate because it "still leaves
312/541" misranked pairs, while the same audit reports 0/541 for the candidate
without residual costs. The remainder comes from the saturation-level request
cost the constant-request successes pay. The rule required one candidate to
clear two separate defects -- the DCM term's ranking and the magnitude term's
price -- and read the second as a failure of the first. The rejection is
correct under the rule as written; the rule tested a narrower change than the
evidence supports.

The audit's own caveat ("which a learned success would not necessarily pay")
cuts the other way here: the probes show no success above 700 kg *without* a
sustained large arm request, so a learned success probably does pay it.

**Re-measure if:** the plan's owner amends S7, or a learned policy completes
heavy loads without sustained requests.

**History:** 2026-11-10 -- noted during the review; the plan is unchanged.

## campaign-coordinated-s42 final validations

**Current:** the three validations the study ledger still lists as pending are
on disk, and `status.json` reads `run_finished` (2026-10-30 17:23 +09:00,
`training_exit_code` 0, no missing evaluations). All three fail the completion
and failure/incomplete gates, with no worker failures; same cohort as the first
seven (480 episodes per arm, 15 masses, reference `model_1180`).

| Checkpoint | Full-range gain, points (paired 95% CI) | Transition-weight gain, points (paired 95% CI) | Early controller failures | Displacement ratio |
| --- | --- | --- | --- | --- |
| 1600 | -6.04 [-8.96, -3.33] | -10.07 [-14.93, -5.56] | 9 | 1.0137 |
| 1800 | -9.79 [-13.13, -6.46] | -15.63 [-21.18, -10.42] | 8 | 1.0123 |
| 1999 | -12.92 [-16.88, -9.17] | -20.83 [-26.74, -14.93] | 9 | 1.0067 |

Report SHA-256, under `logs/locomanip-study/campaign-coordinated-s42/`:

| Artifact | SHA-256 |
| --- | --- |
| `validation-1600/report.json` | `74363c43646778ab405804a8eeb56d99436dccce00d6a0cfd746867f6f2a4fb8` |
| `validation-1800/report.json` | `a8127668f0a716bf1dd92a646b08ebd2a5992c9097b43c33cdc71819c2c686d3` |
| `validation-1999/report.json` | `fee54dd1a04aab10a84110629fa71633529b00b66cde91238324d65e2e7d59c4` |

With the seven earlier cohorts (-11.88 at 200, best -5.21 at 1400) no checkpoint
is eligible and the last 600 iterations move away from the reference. One
training seed; the cohorts share conditions and are not independent replications.

**Re-measure if:** checkpoint, cohort or statistics semantics change.

**History:** 2026-11-10 -- read from the reports; the ledger rows in
[locomanip-study-plan.md](locomanip-study-plan.md#coordinated-validation-milestones)
have not been updated with them.

## CART_MASS_RANGE_KG

**Current:** `(400, 900)` kg, flat. In every validation cohort so far all
policies complete 32/32 at 400-550 kg and 0/32 at 775-900 kg (see
[validation-200](locomanip-study-plan.md#validation-200) for the per-mass
table), and constant arms -1 tops out at 800 kg. So roughly 30% of training
episodes cannot fail, 25% cannot succeed and pay an unavoidable fall, and only
about 600-750 kg separates policies.

**Proposal (untested):** draw from about 550-800 kg, or weight the transition
band with the existing `payload_mixture`. The existing note is
[cart_mass_range_kg](locomanip.md#cart_mass_range_kg); this changes the training
contract, so it is a new run, not a resume.

**Re-measure if:** friction, the controller or the residual authority moves the
completion edge.

**History:** 2026-11-10 -- proposed during the review.

## Validation cost

**Current:** ten validations per run at about 2 h 40 min each is roughly 27 h,
against 6.4 h of training. Two things in the reports suggest it can shrink:

- The reference arm is re-run for every checkpoint and lands on 234-238/480
  each time. Caching one reference cohort would halve the cost, provided the
  matched-condition keying still pairs it with each candidate.
- Eight of the fifteen masses give identical counts for every policy. A
  transition-band screen (600-750 kg) at three checkpoints would reject a
  variant in a few hours; the full cohort is only needed for a candidate that
  passes it.

**Re-measure if:** the evaluator's pairing or cohort definition changes.

**History:** 2026-11-10 -- proposed during the review.

## Actor observations

**Current:** three smaller points, none measured.

- The actor never sees the robot's own hand force sensors. `FORCE_SENSORS` in
  `locomanip_residual_env_cfg.py` is referenced only by a test, and
  `hand_contact_force` is critic-only ground truth. Payload is the dominant
  source of return variance, and the hand wrench is the direct onboard signal
  for it; that is a more targeted change than history-10/20, which lengthen
  channels that carry the payload only indirectly through `joint_torque`.
- `manipulation_phase` passes raw labels 0-4 through the running normaliser.
  A one-hot encoding would not impose an ordering on the phases.
- `test_observed_evidence_carries_its_history` intersects its list with the
  terms present, and `foot_normal_forces`, `foot_load_share` and
  `controller_pos_error` are no longer in the actor, so it asserts nothing for
  them. [locomanip safety objective](locomanip.md#locomanip-safety-objective)
  still describes them as observed.

**Re-measure if:** the observation set changes.

**History:** 2026-11-10 -- noted during the review.

## Exploration and seeds

**Current:** hypotheses only.

- `std_range = (0.05, 0.15)` with a zero-initialised mean and per-step
  independent noise at 50 Hz: the known solution is a sustained offset of
  -0.5 to -1 held through Hold, which this noise does not sample and the PD
  loop low-passes. Under the current objective that offset is also priced out,
  so exploration cannot be judged until the objective changes.
- Every conclusion so far is seed 42. The 5 kg edge difference between
  `model_1180` and `model_1280` is inside what one seed can resolve.

**Re-measure if:** the objective run above produces a policy that uses the arm
range, or a second seed is trained.

**History:** 2026-11-10 -- noted during the review.
