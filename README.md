# MiniPLE Challenge – Track A: wider per-layer embeddings (PLE 64 → 80)

**Group:** Daniela Madonna (2332770), Alessia Manfredi (2333310), Margherita Guerrieri (2332706), Matteo Schirru (2333311).
Course: Fundamentals of Data Science, Sapienza, Prof. Indro Spinelli.

**Report:** [report_latex/main.pdf](report_latex/main.pdf)

This repository is our copy of the course assignment [spindro/miniple-challenge](https://github.com/spindro/miniple-challenge) at **v1.1.0** (commit `9d61d150b88e394cb5d67ce49965136ca7e7f387`), with our experiment added. The original assignment text is kept unchanged [further down this page](#original-assignment-readme).

## Question and result

Track A: lower validation loss at the same budget of 2,999,910,400 training tokens, from random weights.
We asked whether about 10M extra parameters are better spent on **wider per-layer embeddings** (PLE 64 → 80: memory, almost no extra compute per token) or on a **wider feed-forward network** (FFN 3,072 → 3,504: compute on every token). Pre-registered success margin: CE more than 0.005 below the control.

| Run | Seed | Parameters | Final validation CE | ΔCE vs control (same seed) |
|---|---:|---:|---:|---:|
| Control (supplied, not trained by us) | 1337 | 146,496,016 | 3.00824 | – |
| Control | 1338 | 146,496,016 | 3.00761 | – |
| Candidate, PLE 80 | 1337 | 156,486,448 | 3.00313 | −0.00511 |
| Candidate, PLE 80 | 1338 | 156,486,448 | 3.00777 | +0.00017 |
| Ablation, FFN 3,504 | 1337 | 156,449,296 | 2.99725 | −0.01099 |

**Verdict.** Wider PLE: **inconclusive** (two-seed mean −0.00247, inside the ±0.005 margin; the seed-1337 gain did not repeat). Wider FFN: better than both (one seed only, preliminary). Benchmarks (HellaSwag, PIQA, ARC-Easy, ARC-Challenge): no distinguishable difference. Total cost: 53.93 GPU-hours on one rented RTX 3090 (15.23 $).

## Where things are

| What | Where |
|---|---|
| Report (2 pages + references) | [`report_latex/main.pdf`](report_latex/main.pdf), LaTeX source in `report_latex/` |
| Proposal (written before the runs) | [`templates/PROPOSAL.md`](templates/PROPOSAL.md) |
| Experiment ledger: all runs, failed pilots, GPU hours, changes to the plan | [`results/LEDGER.md`](results/LEDGER.md) |
| Raw results of each run (`metrics.jsonl`, `result.json`, `validation.json`, `evaluation.json`, logs) | `results/runs/<run name>/` |
| Data check, environment, checkpoint hashes | `results/runs/data_sha256_check.txt`, `results/runs/environment.txt`, `results/runs/checkpoints.sha256` |
| Training CE by phase (10,240 / 14,336 candidates, full softmax) and validation CE, one plot per run, made with `loss_plots.py` | `results/losses_<run name>.png` (supplied control: `baselines/3b/losses.png`) |
| Figure 1 of the report and the script that made it | `report_latex/figures/` |

The `presentation/` folder contains the instructor's challenge slides, not our presentation.

The `result.json` files write paths as `runs/...`, as on the GPU machine; in this repository the same files are in `results/runs/...`.

## What we changed in the code

Only these files differ from v1.1.0 (besides the documents and results above):

- `train.py`: two new options, `--ple-dim` (default 64) and `--d-ff` (default 3072). With the defaults the model is the unchanged control. On `--resume` the trainer stops if the sizes do not match the checkpoint.
- `scripts/train.sh`: environment variables `PLE_DIM`, `D_FF` and `SEED` (defaults 64, 3072, 1337) passed to `train.py`.
- `tests/test_ple_dims.py`: checks parameter counts of the three arms, the defaults, the launcher and a checkpoint round trip (CPU only).
- `pilota_cpu.py`: our CPU check run before renting the GPU (parameter counts, causality, save/reload, a tiny training run). Run it with `python pilota_cpu.py`.

## How to reproduce

On a Linux machine with one RTX 3090, following `docs/SETUP.md`:

```bash
git clone https://github.com/guerrieri2332706/miniple-gruppo.git
cd miniple-gruppo
bash scripts/install.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
python -u prepare_data.py --out-dir data/ultrafineweb_3b
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)

# the runs (about 10.7 GPU-hours each)
PLE_DIM=80 OUT_DIR=runs/candidate_ple80 bash scripts/train.sh
D_FF=3504  OUT_DIR=runs/ablation_ff3504 bash scripts/train.sh
SEED=1338  OUT_DIR=runs/control_seed1338 bash scripts/train.sh
SEED=1338 PLE_DIM=80 OUT_DIR=runs/candidate_ple80_seed1338 bash scripts/train.sh

# evaluation of one run
python scripts/evaluate_loss.py --checkpoint runs/candidate_ple80/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 --out runs/candidate_ple80/validation.json
python -m pip install -r requirements-eval.txt
python scripts/evaluate.py --checkpoint runs/candidate_ple80/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 --out runs/candidate_ple80/evaluation.json
```

The control with seed 1337 is the supplied one (`miniple-3b.pt`, release v1.1.0): it can be reused because all our rebuilt data files matched `baselines/3b/data.sha256`.

## Checkpoints

The final checkpoints (about 1.4 GB each) are not in Git. Their SHA256 values are in `results/runs/checkpoints.sha256` and in `results/LEDGER.md`. **Download:** [Google Drive folder](https://drive.google.com/drive/folders/1Ar60lioebxyUGhF1PNFG70KJaQEzhjx2?usp=drive_link), one file per run, named `<run>_final_l3_mix.pt` (the supplied seed-1337 control is `miniple-3b.pt` in [release v1.1.0](https://github.com/spindro/miniple-challenge/releases/tag/v1.1.0)). To check and evaluate a downloaded file, rename it to `final_l3_mix.pt` and put it in `runs/<run name>/`, compare it with `sha256sum`, then run the evaluation commands above. The evaluation scripts read the model sizes from the checkpoint, so no extra option is needed.

---

# Original assignment README


Build and test an improvement to a **146,496,016-parameter language model** on **one NVIDIA RTX 3090 (24 GB)**. Choose one main track, state a hypothesis, run controlled experiments, and explain what the evidence supports. A well-explained negative result is a valid research outcome.

**3B and 50B refer to training tokens, not model parameters.** Both supplied checkpoints have the same 146.5M-parameter architecture. The default command trains a new model from random initialization for approximately 3B tokens. It does not load either supplied checkpoint.

## Source code and optional checkpoints

Get the source from the public [spindro/miniple-challenge repository](https://github.com/spindro/miniple-challenge) and the optional checkpoints from [release v1.1.0](https://github.com/spindro/miniple-challenge/releases/tag/v1.1.0). The source checkout includes code, documents, assignment and historical results, and the **frozen validation file and tokenizer**. The two full training checkpoints are separate release assets. **Scratch training needs neither checkpoint.** Training data is reconstructed locally and is not distributed.

Start with **source release v1.1.0** and follow [the installation guide](docs/SETUP.md): create the environment, verify the bundled references, prepare the training data, and launch your first experiment. The supplied requirements include the verified data-preparation dependency, `datasets==5.0.1`.

Follow [the download and distribution guide](docs/DISTRIBUTION.md). No GitHub account or invitation is required to download the public assignment. Download only what your experiment uses:

```bash
# Reference evaluation: download only the 3B-token checkpoint.
python3 scripts/download_checkpoints.py --checkpoint 3b
python3 scripts/verify_artifacts.py --checkpoints 3b

# E/F adaptation: use --checkpoint 50b and verify --checkpoints 50b instead.
```

The downloader reads its repository and release tag from `distribution.json` and verifies each checkpoint against the supplied SHA256 manifest before installing it.

## Choose a track

| Track | Main question | Starting point | Primary result |
|---|---|---|---|
| A — Quality at equal tokens | Can you learn a better model from the same token budget? | Random initialization | Lower fixed held-out next-token loss at 2,999,910,400 tokens |
| B — Token efficiency | Can you reach the baseline quality with fewer tokens? | Random initialization | Fewer tokens to validation loss ≤ 3.0082439556717873 |
| C — Training speed | Can you reach that quality sooner on one 3090? | Random initialization | Less elapsed training time to the same target |
| D — Data mixtures | Can better data selection or ordering improve learning? | Random initialization | A declared A, B, or C objective, with the model recipe controlled |
| E — Instruction tuning | Can you turn the 50B base model into a useful instruction follower? | Supplied 50B checkpoint | Held-out instruction-following quality and retained base capabilities |
| F — Italian | Can you produce a useful Italian model? | 50B checkpoint for adaptation, or a separately reported 3B scratch run | Italian quality, token efficiency, and English retention |

Architecture, optimizer, and systems ideas include MoEs, n-gram features, learning-rate or optimizer changes, training-speedrun techniques, and multi-token prediction. These are options, not a required checklist. See [the complete track briefs](docs/TRACKS.md).

## Start here

1. Read [setup and commands](docs/SETUP.md), then inspect [the baseline](docs/BASELINE.md).
2. Read [comparison rules](docs/PROTOCOL.md) before choosing your metric.
3. Study [how the code works](docs/CODE_GUIDE.md) and the [reading guide](docs/READING.md).
4. Fill in [your experiment proposal](templates/PROPOSAL.md) and make one small, testable change.
5. Submit the [report](templates/REPORT.md), raw results, code, and model artifacts described in [deliverables](docs/DELIVERABLES.md).

Agents working in this folder should read [AGENTS.md](AGENTS.md). Course staff should read [INSTRUCTOR.md](docs/INSTRUCTOR.md).

The [classroom presentation](presentation/README.md) includes an editable PowerPoint with speaker notes and a PDF copy.

## First commands

On the allocated Linux machine, clone the assignment and prepare the environment and data:

```bash
git clone --branch v1.1.0 https://github.com/spindro/miniple-challenge.git
cd miniple-challenge
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
bash scripts/install.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
python -u prepare_data.py --out-dir data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
```

After preparation and parity checks, make and record your experimental change before launching your candidate on an allocated GPU. Reproducing the unchanged baseline is optional when the supplied control meets your track's parity conditions:

```bash
GPU_ID=0 OUT_DIR=runs/my_candidate_3b bash scripts/train.sh
```

Preparation uses CPU, network, and disk. For A/B, you may use the supplied assignment baseline as the unchanged control without retraining it after all four full training-stream SHA256s match its canonical data manifest. Keep the frozen tokenizer/validation, source order, mixture, token accounting and seed 1337 fixed, and disclose software and numerical differences. Otherwise run an unchanged control on your corpus. For C, use the supplied timing only when the documented hardware, software, cache state, timer boundaries and comparison endpoint match; otherwise run a matched reference. The supplied complete-run endpoint is not a verified earliest saved time-to-target. For D, the supplied default-data run may be the control arm when other conditions match; otherwise run a control that isolates the intentional data change. See [the baseline](docs/BASELINE.md) and [setup](docs/SETUP.md).

## Supplied reference results

| Reference | Parameters | Predicted training tokens | Fixed L2 validation CE ↓ | Perplexity ↓ |
|---|---:|---:|---:|---:|
| Assignment 3B | 146,496,016 | 2,999,910,400 | 3.008244 | 20.251806 |
| 50B | 146,496,016 | 49,999,872,000 | 2.799718 | 16.440013 |

![Assignment 3B training and validation curves](baselines/3b/losses.png)

The training plot includes sampled-softmax objectives with different candidate counts. Their losses are diagnostic curves; **the common comparison metric is full-vocabulary next-token cross-entropy on the frozen validation set**. Auxiliary MTP or MoE losses must be reported separately.

## Folder contents

```text
AGENTS.md                 Instructions for coding agents
docs/                     Track briefs, protocol, setup, background, readings
templates/                Proposal, report, and machine-readable result template
model.py, train.py, ...   Editable training implementation
scripts/                  Install, train, check, evaluate, generate
distribution.json         Repository and release used by the checkpoint downloader
tests/                    Small CPU checks for the added loss evaluator
data/ultrafineweb_3b/      Created locally by prepare_data.py; not distributed
baselines/3b/             Assignment control, canonical data hashes, optional checkpoint
baselines/historical_3b_20261022/  Archived original 3B evidence
baselines/50b/            Original results/provenance; optional downloaded checkpoint
baselines/validation/     Frozen validation set and tokenizer, included in Git
runs/                     Your experiments; create a fresh directory for each run
```

The default size band is **131,846,415–161,145,617 total parameters** (±10%). Every stored expert and learned lookup entry counts. See the protocol for tied weights, auxiliary heads, and adaptation tracks. Dates, team size, and the available GPU-hour budget are supplied by the instructor; no deadline or allocation is implied by these files.

The supplied A/B control need not be retrained when the documented parity conditions hold. The classroom slides retain historical reference figures; this README and the protocol define the current target.
