# Human work, AI assistance and verification

The course asks every milestone to state:
1. which parts used AI
2. which tools
3. how they were used
4. what was done primarily by humans
5. how we checked the results

This file is our running record. The midway report, poster and final summary draw on it. **Update it whenever AI is used.**

## Tools

- **Claude (Anthropic), in the Claude desktop app's Cowork mode.** It reads and writes files in the project folder, runs code in a cloud sandbox, and works in Colab-compatible notebooks.
- Planned for later stages, as the proposal states: GitHub Copilot or Claude for boilerplate (data loaders, plotting, Slurm scripts).

## Log

| Date | Component | What the AI did | What the team did | How it was verified |
|---|---|---|---|---|
| Nov 18 | **Dataset v1 generator and verifier** (`scripts/make_qr_dataset.py`, `verify_dataset.py`) | Wrote both scripts. Ran a 600-image pilot showing the proposal's blur left 100% of inputs decodable. Measured decode rates for three blur options. | Amey chose σ = k/3 with a full kernel from the measured options. | All 10k clean images decode (100%) and are binary. Payloads are unique. Aligned pairs match pixel for pixel. Identical fingerprints on two machines. |
| Nov 18 | **Repo set-up** | Created the repo structure, README and `.gitignore` (data excluded). Created the private GitHub repo in the browser after Amey signed in. | Amey chose private visibility, pushes the commits and manages collaborators. | Commit contents reviewed (`git log --stat`). |
| Nov 18 | **Evaluation script** (`scripts/eval_restoration.py`) | Wrote the DSR / PSNR / SSIM / latency / Facades / classical-baseline code. | Amey specified the metrics: DSR as primary, per-level breakdown, latency. | Clean images as predictions → 100% DSR and SSIM 1.000. Blurred inputs as predictions → the verifier's 47.5%. |
| Nov 18 | **Pix2Pix configuration and Colab notebook** (`notebooks/`) | Read the pix2pix repo to choose the flags. Built the notebook (resumable training, compute logging). Proposed using the released Facades checkpoint as the replication target. | Amey chose Colab Pro (A100) over the cluster for Pix2Pix and ran every cell. | Whole notebook run end to end in a CPU test mode (tiny data, 1 epoch, fake Facades) before using GPU time. Resume-from-checkpoint tested. |
| Nov 18 | **Classical baselines** | Ran Otsu and Wiener on v1. Flagged that Wiener reaches 96.9%, so v1 may be too easy. | The team chose to wait for the Pix2Pix result before redesigning. | Wiener balance tuned on val, reported on test. One-off noise-robustness checks (300 images each). |
| Nov 18–19 | **Colab run: Facades replication + Pix2Pix on v1** | Diagnosed the zbar install failure (Ubuntu 24.04 package rename). Pulled the tables and figures out of the executed notebook after Drive lost files. Interpreted the 100% result. | **Amey ran the full GPU pipeline** (1.66 A100-hours), fixed the runtime on the fly, and supplied the executed notebook. | The 100% DSR was checked against the training log (L1 → 0, discriminator at chance), the disjoint test payloads and the sample images before we accepted it. |
| Nov 19 | **Dataset v2 design and calibration** | Proposed the camera-capture pipeline. Built a prototype and calibrated severity on pilot payloads (3 offsets × 600 images). Caught a contrast-inversion bug in the prototype. | **The team reviewed and approved the v2 design** and the calibration target (≈ half the codes unreadable even for oracle Wiener). | Pilot payloads disjoint from the dataset. Calibration script kept in `experiments/` so it can be re-run. |
| Nov 19 | **Dataset v2 implementation** | Added `--degradation v2`, per-severity verification, true-kernel and blind Wiener baselines, and the notebook `DATASET` switch. | Amey requested the implementation; the team signed off on the design. | v1 regenerated and confirmed bit-identical after the change. All v2 checks pass. Same fingerprint on two x86 machines. The ARM difference was measured (≤2 grey levels) and traced stage by stage (`experiments/v2_platform_check.py`). Notebook re-tested in CPU mode. |
| Nov 19 | **Pix2Pix on v2: run and analysis** | Analyzed the per-image results (by severity, blur type, QR version, downsampling; overlap with Wiener; failure modes). Made the summary figure. Fixed the order of the notebook's export cell after the download hung. | **Amey ran the v2 training on Colab (L4)** and returned the results. | Colab's classical-baseline numbers are byte-identical to our local run, so the data matched. Every number in `analysis.md` was recomputed from the per-image CSVs. Failure modes checked visually on the sample figure. |
| Nov 19 | **Midway executive summary draft** (`reports/midway/`) | At Amey's request, drafted the full report from the repo records in the course LaTeX template: text, tables, figures, bibliography. Flagged two items it couldn't know (DDPM status, course price-sheet rates). | **To do before submission:** all three members review and edit the text, verify the bibliography entries, and fill in the TODOs. The report's AI section states that we did this. | Every number in the report was copied from `results/` files and cross-checked. The compiled PDF was inspected page by page for layout and length (body ≈3.5 pages). |
| Nov 19 | **Documentation** (README, `docs/`) | Drafted this log, the project log and the dataset card from the session's records. | Amey asked for TA/teammate-readable documentation. The team reviews it for accuracy. | Every number cross-checked against `results/` files and script outputs. |

## What is primarily human work

- **The project itself:** choosing the task, the models and the hypothesis, and writing the proposal.
- **Decisions at each fork:** the v1 blur setting, waiting for Pix2Pix before redesigning, approving the v2 design, Colab vs. cluster.
- **Running the GPU experiments** and monitoring them: Colab now, the Slurm cluster for the DDPM.
- **Interpreting results and writing the core technical prose** of the reports and poster. As our proposal states, the AI may prepare tables, figures and LaTeX scaffolding, but the text is ours.
- **Infrastructure:** the Slurm/GPU environment for the DDPM (Divyansh).

## How we keep AI-written code trustworthy

1. **Known-input tests** for anything that produces a number: clean → 100% DSR, blurred → the verifier's rate.
2. **Bit-level regression checks** when changing shared code: v1 fingerprints and the decode report must stay identical.
3. **End-to-end dry runs** on CPU before spending GPU time.
4. **Suspicious results are checked from several sides** before they're accepted, as with the 100% Pix2Pix result.
5. **Pilot experiments are scripts in `experiments/`,** so anyone can re-run the evidence behind a decision.
6. **Code review by a teammate** before training code is merged, as planned in the proposal.

> **Action for the team before the midway / poster Q&A.** The course may ask any of us to explain the code. Each member should read `scripts/make_qr_dataset.py` (especially `degrade_v2`), the `cmd_qr` and `cmd_classical` parts of `scripts/eval_restoration.py`, and the notebook's training cell, and be able to explain them in their own words.

## Planned AI use for the rest of the project

- **DDPM** (Divyansh, Sai): AI help for boilerplate only, such as the dataset/dataloader class, Slurm job scripts, DDIM sampling loops built on `diffusers` and plotting. The model design, training runs and hyperparameter choices are the team's. Verification: overfit a handful of images first, check the noise schedule and sample on known inputs, then evaluate with the same `eval_restoration.py qr` used for Pix2Pix.
- **Reports and poster:** AI for LaTeX structure, tables generated from `results/` files, figure scripts and bibliography formatting. The team writes all analysis and prose. Every number in the reports is copied from a results file, not retyped.
