# A6 generalization study: plan and execution

Budget: 68 H100-hours. Deadline: Nov 19, 1:00pm PT. Cost unit **U** = one dense d8, 32 epochs × 30k
chunks (983M token exposures). U is unknown until preflight measures it. The A5 native trainer
implies about 0.75 h; the uncompiled A6 loop may need up to about 1.1 h.

## What is free (supplied data, analysis only)

| Subpart | Source | Report content |
|---|---|---|
| 1(a) | `parameter_scaling.json` | L(N) fit, leave-one-out sensitivity, epochs and FLOPs vs size |
| 2(a)(i) | `lr_wd_runs.json` | Quadratic contour, loss vs LR×WD, best WD / 0.1 |
| 2(b)(ii) | `ensemble_chunks.npz` | L(K) fits (several forms and ranges), chunk bootstrap, cost |
| 3(a) | `schedules.json` | Linear vs constant over horizons; sharpness reasoning |
| 3(b) | `batch_scaling.json` + checkpoints | NLL and sharpness vs B; B=64 sharpness measured in preflight |
| Controls | `wd_tuning.json`, ensemble seed 43 | AdamW WD 0.1 / 3.2; paired dense d8 at seed 43 (1.26295) |
| 4(a/b) scratch, 30k × 16 passes | `lr_wd_runs.json` (WD 3.2) | Scratch 16-pass cell (LR .001/.003/.01) |

## Mechanical training (tiers A and B; about 49 U)

| Subpart | Selection runs (seed 42) | Derived runs (coordinator) | Units |
|---|---|---|---|
| 0 loop fidelity | dense d8 repro (+ logits) | dense seed 43 only if repro is off by more than 0.0015 | 1 (+1) |
| 1(b) MoE | LR .001 / .003 / .01 | best LR at seed 43 | 5.4 |
| 1(c) loop | LR .001 / .003 / .01 | best LR at seed 43 | 4.0 |
| 2(a)(ii) Hyperball | LR .003 / .01 / .03 (WD 0) | edge extension, then seed 43 | 4.4 |
| 2(b)(i) dropout | p = .05 / .15 / .25 (+ logits) | best p at seed 43 | 4.0 |
| 2(b)(iii) composition | — | best p, seeds 44–46 (+ logits), then a 5-member ensemble analysis | 3.0 |
| 3(c) SAM | rho .01 / .05 | best rho at seed 43 | 6.0 |
| 4(a) | 4 starts × 1/4/16 passes × LR grid (scratch 16 supplied) | each cell at seed/order 43; edge extensions | 10.8 |
| 4(b) | 4 starts × 1k/3k/10k × LR grid at 16 passes | each cell at seed/order 43 | 4.2 |
| 4(c) | — | at related LR*: WD 0/.32/1/10; decay-to-init λ 1/3.2/10; frozen head; frozen body LR 1e-3/1e-2; best variant at 43 | 5.3 |

Fine-tuning LR grids: related {1e-4, 3e-4, 1e-3, 3e-3}, DCLM {3e-4 … 1e-2}, noise and scratch
{1e-3, 3e-3, 1e-2}. WD is held at 3.2 for every start so that only the initialization and the
LR differ; 4(c) then tunes WD.

## Exploration (tier C; about 11.5 U, trimmed first if U is high)

* 1(d): depth-recurrent d8 (`loop2`). All eight blocks are stored and the middle six run twice
  (14 applications). Same parameters as d8, about 1.75× the compute. Two LRs, then seed 43.
* 3(d): Muon on the hidden matrices, with decay matched to AdamW's per-step shrink. Two LRs,
  an edge extension, then seed 43.
* 3(a) optional: two constant-LR 32-epoch checkpoints, for direct sharpness comparison. Trimmed first.
* 4(d): related-DNA fine-tunes at seed/order 44 and 45, giving a K=4 ensemble with 42 and 43.

## Execution

```bash
.venv/bin/python -m experiments.a6_generalization.run_assignment --preflight  # ~0.3 GPU-h, ~10 min
.venv/bin/python -m experiments.a6_generalization.run_assignment --launch
.venv/bin/python -m experiments.a6_generalization.run_assignment --status     # any time
.venv/bin/python -m experiments.a6_generalization.report_assignment           # after --collect/--status
```

1. **Preflight** runs these on one H100:
   * the A6 unit tests in the Modal image
   * our sharpness probe on all five supplied batch checkpoints, checked against the supplied numbers
   * 48-step timing for every family (eager and compiled dense, MoE, loop, loop2, SAM, Hyperball, Muon, frozen body, DCLM)
   * one end-to-end run with logits and the probe

   It writes `results/study/costs.json`: U, per-family multipliers, and whether to compile. It
   also prints the projected total.
2. **Launch** projects the typical plan. If the projection exceeds 61 h, it trims the optional
   tier-C runs. It then submits wave 1 (102 runs packed into about 40 containers, longest first)
   and a CPU coordinator.
3. **Coordinator** polls about every minute. When a selection group is settled (all members
   done and no edge extension due), it derives the follow-ups: confirmations, the dropout bank,
   the 4(c)/(d) runs. It admits them in order A, B, D, C, under ceilings of 66 / 66 / 63 / 61
   GPU-h counted as spent plus committed. It then runs the ensemble analyses on CPU. Skipped
   runs are recorded, not silently dropped.
4. **Wall clock**: with 12 containers, about 3 U for wave 1 plus about 2 U for derived waves.
   The critical path is SAM followed by its seed-43 repeat, about 4 U. Expect 5–7 hours.

## Report (`results/study/report/assignment6_report.pdf`)

Organized by subpart. Each subpart has its figure(s), a table, computed findings and an
intuition paragraph. Unfinished evidence renders as a visible PENDING box. The appendix covers
protocol, the loop-fidelity check, the budget ledger, failed runs and runs not admitted. A
difference counts as reliable only if it exceeds the single-seed SD (0.0009 nats, five supplied
seeds) in the same direction on both seeds.
