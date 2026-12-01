# Experiment proposal – MiniPLE Challenge

**Team / authors:** [Alessia Manfredi], [Daniela Madonna], [Margherita Guerrieri], [Matteo Schirru]

> This proposal states our hypothesis, our work plan and the control constraints we will respect. Operational values, such as the exact PLE size and the number and length of the runs, are a starting plan. If the pilot runs show that a different value is more sensible or more sustainable with our GPU budget, we will update it and record the change and its reason in the experiment ledger.

---

## 1. Idea and objective

**Primary track.** We choose Track A: our goal is a lower validation loss at the same token budget as the baseline, 2,999,910,400 tokens, starting from random weights.

**Research question.** We want to know whether spending about 10 million extra parameters on cheap per-token memory, that is, larger Per-Layer Embeddings (PLE), lowers the validation cross-entropy, and whether it does so as much as spending the same number of parameters on compute-heavy FFN width.

**Hypothesis and mechanism.** The idea comes from the "Possible experiments" of Track A in `docs/TRACKS.md`, which mentions changing *"PLE dimensions … within the parameter budget"*, and from the *Architecture* family of slide 9. PLE is the component MiniPLE is named after; in `model.py` it is described as "Gemma-4-inspired", following the Per-Layer Embeddings introduced in Google's Gemma models (see the Gemma 3n model overview). In this mechanism, every token has a small learned vector for each of the 18 layers, stored in a table. In each layer the model gates this vector with the current context and adds it to its hidden state, so larger vectors let each token carry more layer-specific information. What makes the experiment interesting is the cost of these parameters. Almost all the new PLE parameters are in a lookup table, where only one row is read for each token, so they add memory but almost no computation. The same number of parameters placed in the FFN, instead, is used on every token. In numbers, the control (`ple_dim` 64, `d_ff` 3072) has 146,496,016 parameters, of which 108,748,432 are used per token. The planned candidate, with PLE size increased from 64 to 80, has 156,486,448 parameters, of which 109,301,968 are used per token. The planned ablation, with FFN width increased from 3072 to 3504, has 156,449,296 parameters, of which 118,701,712 are used per token. Parameters used per token are our own computation: total parameters minus the PLE table, plus the single PLE row read for each token. All arms stay inside the allowed range of 131,846,415 to 161,145,617 parameters. Our hypothesis is that the candidate reaches a lower final validation cross-entropy than the control. The hypothesis is refuted if the candidate's cross-entropy is equal to or higher than the control's, that is, if the difference stays within our threshold.

**Primary metric and success criterion.** The primary metric is the full-vocabulary validation cross-entropy on the frozen 128 × 2048 validation targets, measured on the final checkpoint with `scripts/evaluate_loss.py`; the four zero-shot benchmarks are secondary metrics. The control value is 3.0082439556717873, from the supplied assignment baseline of repository version v1.1.0. We consider the experiment successful if the candidate's cross-entropy is lower than the control's by more than 0.005. This threshold is our own pre-declared choice and not a measured variability. Since each arm is trained with a single seed, the results will be preliminary.

**Control and treatment.** The control is the unchanged baseline. We reuse the supplied assignment baseline only if our rebuilt training data match the fingerprints in `baselines/3b/data.sha256`; otherwise, we train the control ourselves with unchanged code. In the treatment only the PLE size changes. We apply this change through a new option of `train.py`, `--ple-dim`, whose default value is 64, so that the control code stays identical. Everything else is kept fixed: the data and their order, the mixture, the tokenizer, the validation set, seed 1337, the token budget, the batch size, the optimizers, the learning-rate schedule and the rest of the model.

---

## 2. Technical figures and data

**Parameters & VRAM.** The parameter counts of each arm are given in the previous section, and no auxiliary parameters are added. We train on one RTX 3090 with 24 GB of memory. The baseline reached a peak of 19.25 GiB, while the memory use of the candidate and of the ablation will be measured in the pilots.

**Seed or checkpoint.** All models start from random initialization with seed 1337, and no checkpoint is loaded.

**Data.** We use the default corpus, rebuilt with `prepare_data.py` and checked with `sha256sum`, together with the frozen tokenizer of 32,768 tokens and the frozen validation file. The mixture is the default one, and no data are repeated.

**Token budget, evaluation grid and schedule.** Each run reads 2,999,910,400 tokens, in 18,310 updates of 163,840 tokens each. Validation is run every 250 updates, and the warmup–stable–cooldown learning-rate schedule is the unchanged one described in `docs/BASELINE.md`.

**GPU and hours.** All the runs we compare are done on an RTX 3090 rented on Vast.ai, as required by the instructor. A full run takes about 10.6 hours. Our current estimate is about 30 GPU-hours in total, covering setup and data preparation, pilots, candidate, ablation and evaluation, and it will be revised after the pilots.

---

## 3. Checks, evaluation and ledger

**Correctness checks.** Before the long runs we use the checks included in the repository (`check_starter.py`, `verify_artifacts.py`, the unit tests and `--validate-data-only`). We also verify the parameter count printed for each configuration, and with the default options it must still be 146,496,016. Finally, we check that a checkpoint can be saved, reloaded and evaluated.

**Pilots and ablation.** We plan short runs of about 1,000 updates for the candidate and for the ablation, to check speed, memory and the absence of errors before the full runs. On the basis of these pilots we may adjust the PLE size or the run plan. The ablation places the same number of extra parameters in the FFN instead of in the PLE, which tells us whether a possible gain comes from PLE specifically or simply from having more parameters.

**Stopping conditions.** Full runs always go to the full token budget, and the final checkpoint is the one we evaluate. A run is stopped only in case of a technical failure, and in that case it is resumed from `latest.pt`.

**Final evaluation.** For each run we will report the validation cross-entropy, the four complete benchmarks (HellaSwag, PIQA, ARC-Easy and ARC-Challenge, without `--limit`), the cross-entropy curves as a function of training tokens for all arms, and the speed, GPU-hours and peak memory. Since no separate test set is provided, the results will be reported on the validation set.

**References and code revision.** We refer to `README.md`, `docs/TRACKS.md`, `docs/PROTOCOL.md`, `docs/BASELINE.md` and `docs/READING.md`, and to Google's Gemma 3n model overview (https://ai.google.dev/gemma/docs/gemma-3n). Our code is `spindro/miniple-challenge` v1.1.0 (commit `9d61d150b88e394cb5d67ce49965136ca7e7f387`), copied into the group repository `guerrieri2332706/miniple-gruppo`.

**Known risks.** The main risk is that the effect may be smaller than our threshold, and with only one seed per arm the evidence is limited in any case. Rare tokens may leave part of the PLE table undertrained. Moreover, the PLE table is updated by AdamW while the FFN is updated by Muon, which is a second difference between the candidate and the ablation. Finally, if the data fingerprints do not match, we will also need our own control run, which costs about 10.6 extra GPU-hours.

---

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control | supplied baseline (if data SHA256 match) | 1337 | 2,999,910,400 | 0 | CE 3.008244 | – |
| pilot(s) | PLE 80 and FFN 3504, ~1,000 updates | 1337 | | | planned | |
| candidate | PLE 64 → 80 (may be revised after pilots) | 1337 | 2,999,910,400 | | planned | |
| ablation | FFN 3072 → 3504 (same extra parameters) | 1337 | 2,999,910,400 | | planned | |
