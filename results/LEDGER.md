# Experiment ledger – MiniPLE Challenge, Track A

Group: Daniela Madonna, Alessia Manfredi, Margherita Guerrieri, Matteo Schirru.

This file lists every run we started, including the failed pilots, every GPU hour we paid for, and every change to the plan in `templates/PROPOSAL.md` with its reason. The raw files of each run are in `results/runs/<run name>/`. The `result.json` files write the paths as `runs/...`, which was the path on the GPU machine; in this repository the same files are in `results/runs/...`.

GPU: one RTX 3090 (24 GB) rented on Vast.ai (instance 63487263) at 0.282 $/h, switched on from 1 December 2026 11:45 to 3 December 2026 17:46 (CET). Times below are CET and come from the first and last line of each `metrics.jsonl`.

## 1. All runs

ΔCE is the final validation cross-entropy minus the control with the same seed. Pre-registered margin: 0.005.

| Run (folder) | Change | Seed | Updates | Start → end | GPU-h | Final CE | ΔCE | Status |
|---|---|---:|---:|---|---:|---:|---:|---|
| control (supplied, `baselines/3b`) | none | 1337 | 18,310 | instructor's run | 10.58* | 3.0082440 | – | reused, not trained by us |
| `control_rerun` | none | 1337 | – | 1 Dec | in setup | 3.0082440 | 0 | supplied checkpoint re-evaluated on our GPU: CE and benchmarks identical |
| `pilot_ple80` | PLE 64 → 80 | 1337 | 3,120 | 1 Dec 14:57 → 16:46 | 1.80 | – | – | meant to stop at 1,000; stopped by hand at 3,120 (the `status` file still says "training") |
| `pilot_ff3504` | FFN 3,072 → 3,504 | 1337 | 1,000 | 1 Dec 16:54 → 17:33 | 0.80 | – | – | stopped by hand with Ctrl+C after update 1,000, as planned (`status`: failed, exit 130) |
| `candidate_ple80` | PLE 64 → 80 | 1337 | 18,310 | 1 Dec 17:45 → 2 Dec 04:29 | 10.72 | 3.0031307 | −0.00511 | complete |
| `ablation_ff3504` | FFN 3,072 → 3,504 | 1337 | 18,310 | 2 Dec 04:29 → 16:22 | 11.89 | 2.9972491 | −0.01099 | complete; stopped by mistake near update 7,970 and resumed from update 7,000 |
| `control_seed1338` | none | 1338 | 18,310 | 2 Dec 18:59 → 3 Dec 05:38 | 10.65 | 3.0076065 | – | complete |
| `candidate_ple80_seed1338` | PLE 64 → 80 | 1338 | 18,310 | 3 Dec 05:38 → 16:19 | 10.68 | 3.0077720 | +0.00017 | complete |

\* Instructor's GPU time, not paid by us and not counted in our total.

Pilot results (update 1,000): control 83,243 tokens/s (supplied log); candidate 81,674 tokens/s, peak 19.42 GiB; ablation 77,595 tokens/s, peak 20.53 GiB. Both fit in 24 GB, so we kept PLE 80 and FFN 3,504 as planned.

## 2. Checkpoints

Checkpoints (about 1.4 GB each) are not in Git. SHA256 values are in `results/runs/checkpoints.sha256`; each one was computed on the GPU and again after the download to our PC, with the same result.

| Run | Checkpoint | SHA256 |
|---|---|---|
| control (supplied) | `baselines/3b/final_l3_mix.pt` (release v1.1.0, `miniple-3b.pt`) | `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a` |
| candidate_ple80 | `final_l3_mix.pt` | `f001db51aab4b5ad97ab60fa1898a559e98ff9b3eb573f1ede8aa3b2b4a36011` |
| ablation_ff3504 | `final_l3_mix.pt` | `dd440b0c3ce5fe7b20bacd411773479171324e94362f4f54d7e69f554b748eb4` |
| control_seed1338 | `final_l3_mix.pt` | `c783fb0a0e3891701b253efcc5896859b8efc971ea3c37f0a8f51d95dd330a8e` |
| candidate_ple80_seed1338 | `final_l3_mix.pt` | `09c05e13cb8e84a4eadebe9baa5de00036aa67fbafe1a0cd947d0fae6f26f4a6` |

## 3. Every GPU hour

The machine was billed whenever it was on, so idle time is counted.

| Activity | GPU-hours | Cost ($) | Note |
|---|---:|---:|---|
| Setup, install, tests, control re-evaluation | 0.50 | 0.14 | control CE reproduced to every digit |
| Training-data preparation (`prepare_data.py`) | 0.94 | 0.27 | 56 min 12 s; all 6 SHA256 matched (`runs/data_sha256_check.txt`) |
| Machine idle (1 Dec) | 2.00 | 0.56 | waiting between steps |
| Pilot PLE 80 | 1.80 | 0.51 | about 1 hour more than planned |
| Pilot FFN 3,504 | 0.80 | 0.23 | |
| Candidate PLE 80, seed 1337 | 10.72 | 3.02 | |
| Ablation FFN 3,504, seed 1337 | 11.89 | 3.35 | includes about 0.55 h of repeated updates |
| Evaluations, benchmarks, downloads, seed patch (2 Dec) | 2.60 | 0.73 | |
| Control, seed 1338 | 10.65 | 3.00 | |
| Candidate PLE 80, seed 1338 | 10.68 | 3.01 | |
| Final evaluations, benchmarks, downloads, idle (3 Dec) | 1.35 | 0.38 | |
| **Total** | **53.93** | **15.21** | billed by Vast.ai: **15.23 $** (including traffic) |

The proposal estimated about 30 GPU-hours. The difference comes from the seed-1338 pair (21.3 h), the longer PLE pilot and the idle time. No teacher model, no external data and no inherited pretraining were used.

## 4. Failures and interruptions

- **PLE pilot too long.** It should have stopped at update 1,000 but ran to update 3,120 before we stopped it by hand: about 1 extra GPU-hour, no effect on results.
- **Ablation interrupted.** An accidental Ctrl+C stopped the ablation near update 7,970 (last logged update). It was resumed with the same options from `latest.pt` (update 7,000: weights, optimizer state and data position). Updates 7,001–7,970 were computed twice: at least 158,924,800 tokens; the log has one line every 10 updates, so up to 9 more updates (1,474,560 tokens) may have run. The original `metrics.jsonl` keeps both segments; for the plot, only the last value for each update is used.
- **Main failure case of the experiment.** With seed 1337 the candidate passed the margin (−0.00511), but the seed-1338 replicate showed no gain (+0.00017). With only one seed, as in the proposal, we would have reported a success that does not repeat.

## 5. Changes to the plan (`templates/PROPOSAL.md`) and reasons

| Date | Change | Reason |
|---|---|---|
| 1 Dec | Supplied control reused, not retrained | all SHA256 of our rebuilt data matched `baselines/3b/data.sha256`, as the proposal allowed |
| 1 Dec | PLE 80 and FFN 3,504 kept after the pilots | speed and memory were as expected and both fit in 24 GB |
| 2 Dec 12:30 | Interpretation rule for the ablation written down (candidate − ablation: below −0.005 PLE helped more; within ±0.005 no difference; above +0.005 FFN helped more) | written before the ablation result was known |
| 2 Dec | `SEED` option added to `scripts/train.sh` (commit ece1602, default 1337) and a seed-1338 pair added (our own control and candidate) | the seed-1337 candidate passed the margin by only 0.0001, too close to call with one seed |
| after the first result | Verdict based on the mean of the two seeds (−0.00247, inside ±0.005 → **inconclusive**) | this rule and the replicate were decided after seeing the seed-1337 result, and we say so in the report |
| – | FFN ablation kept at one seed | budget; its result (−0.01099) is labelled preliminary |

## 6. Final verdict

PLE 64 → 80: inconclusive (−0.00511 with seed 1337, +0.00017 with seed 1338, mean −0.00247). FFN 3,072 → 3,504: better than both control and candidate (one seed). Benchmarks (HellaSwag, PIQA, ARC-Easy, ARC-Challenge): no difference larger than two standard errors. The final pre-registered model is `candidate_ple80`; the best model we trained is `ablation_ff3504`.
