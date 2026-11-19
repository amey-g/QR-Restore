# Project log: what we did and why

A chronological record of the decisions in this project and the evidence behind each one, written so a TA or teammate can follow the reasoning without having been in the room. Numbers come from the files under `results/` and the scripts under `experiments/`. Where a number is from a small pilot, the sample size is given.

**Contents**

0. [Starting point: the proposal](#0-starting-point-the-proposal)
1. [Building dataset v1 and calibrating the blur](#1-building-dataset-v1-and-calibrating-the-blur-nov-18)
2. [Verifying v1 and making it reproducible](#2-verifying-v1-and-making-it-reproducible-nov-18)
3. [Evaluation harness and Pix2Pix setup](#3-evaluation-harness-and-pix2pix-setup-nov-18)
4. [Classical baselines: an early warning](#4-classical-baselines-an-early-warning-nov-18)
5. [Colab run: Pix2Pix on v1 and the Facades replication](#5-colab-run-pix2pix-on-v1-and-the-facades-replication)
6. [Designing dataset v2](#6-designing-dataset-v2-nov-19)
7. [Implementing and verifying v2](#7-implementing-and-verifying-v2-nov-19)
8. [Reproducibility across CPU architectures](#8-reproducibility-across-cpu-architectures)
9. [Pix2Pix on v2](#9-pix2pix-on-v2-nov-19)
10. [Deviations from the proposal](#deviations-from-the-proposal)
11. [Open items](#open-items)

---

## 0. Starting point: the proposal

From [`proposal.pdf`](proposal.pdf), submitted Nov 5:
- **Task.** Paired restoration of Gaussian-blurred QR codes. The forward model is x = y ∗ k_g + n.
- **Synthetic dataset.** QR-Restore-10K: 10k payloads, 256×256, kernel sizes k = 5…15 plus minor noise, split 8k/1k/1k.
- **Models.** Pix2Pix as the baseline, a Palette-style conditional DDPM with DDIM {10, 25, 50} as the comparison.
- **Metrics.** DSR (primary), PSNR, SSIM, latency.
- **Replication.** Pix2Pix on CMP Facades.
- **Hypothesis.** The DDPM slightly beats Pix2Pix on DSR, but Pix2Pix is about 10× faster.

## 1. Building dataset v1 and calibrating the blur (Nov 18)

**Rendering choices** (`scripts/make_qr_dataset.py`):
- **Payloads.** Random `[A-Za-z0-9]` strings of 10–40 characters, all unique, so no payload is shared between splits. This gives QR versions 1–3 (16 / 39 / 45%).
- **Error correction.** ECC level M, the library default.
- **Drawing.** Modules are drawn at an integer pixel pitch (8 / 7 / 6 px for versions 1 / 2 / 3), with the standard 4-module quiet zone, centered on a white 256×256 canvas. No interpolation is used, so every ground-truth pixel is exactly 0 or 255.
- **Determinism.** Each sample uses its own RNG stream seeded by `(10423, index)`. The output is identical regardless of worker count or order.

**Problem: the proposal's blur was too weak.** We implemented the spec literally: a k×k Gaussian kernel with OpenCV's default σ, which is at most 2.6 px at k = 15. In a 600-image pilot, pyzbar decoded **100% of the blurred inputs** at every k. A restoration model could not improve DSR at all, so the primary metric would be meaningless.

**Calibration sweep** (`experiments/v1_blur_calibration.py`, 300 pilot payloads, no-restoration decode rate):

| Blur σ (px) | 2.6 | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|---|---|
| Noise std 0.02 | 100% | 76% | 31% | 11% | 0% | 0% |
| Noise std 0.05 | 21% | 0% | 0% | 0% | 0% | 0% |

The transition is sharp, between σ ≈ 2.6 and 4.5 px for module sizes of 6–8 px. pyzbar is also very sensitive to noise.

**Options considered** (decode rate of the unrestored input at k = 5/7/9/11/13/15):

| Option | Input DSR by k | Overall |
|---|---|---|
| As in the proposal (OpenCV default σ) | 100 / 100 / 100 / 100 / 100 / 100 | 100% |
| σ = k/3 with a literal k×k kernel (truncated) | 100 / 100 / 100 / 60 / 22 / 4 | ~64% |
| **σ = k/3 with a full ±3σ kernel** | 100 / 100 / 72 / 18 / 2 / 0 | **~49%** |

**Decision** (Amey): σ = k/3 with a full kernel. This keeps the proposal's k = 5…15 as severity labels and spans "always decodable" to "never decodable". The original spec is still available via `--sigma-rule opencv`.

## 2. Verifying v1 and making it reproducible (Nov 18)

`scripts/verify_dataset.py` checks:
- every clean image is 256×256 and strictly binary
- payloads are unique, so there's no leakage between splits
- the aligned `[blurred | clean]` images match the separate files pixel for pixel
- **pyzbar decodes 100% of clean images.** This is the harness test promised in the proposal's verification plan.

All checks passed. The input DSR on all 10k images is 48.2%: 100 / 100 / 74.3 / 17.0 / 1.4 / 0% by k. It is lower for smaller modules (v1 63%, v2 51%, v3 40%).

**Reproducibility.** We generated the dataset on a Linux x86 container and on Amey's Mac (arm64). Every folder's sha256 fingerprint matched, so teammates regenerate the data instead of passing 1 GB around.

## 3. Evaluation harness and Pix2Pix setup (Nov 18)

**`scripts/eval_restoration.py`** has four subcommands:
- **`qr`:** DSR, PSNR and SSIM per difficulty level and per QR version. DSR is computed on the raw output and after Otsu binarization (`DSR_bin`).
- **`classical`:** non-learned baselines.
- **`facades`:** L1 / PSNR / SSIM for the replication.
- **`latency`:** ms/image of a generator forward pass, batch 1, CUDA-synchronized.

**Check on known inputs.** Feeding the clean images as "predictions" gives 100% DSR and SSIM 1.0. Feeding the blurred inputs reproduces the verifier's 47.5% test DSR.

**Pix2Pix configuration.** We read the pix2pix repo (commit `2a7afba`) to choose the flags:
- `--preprocess none`: the default 286→256 resize-and-crop would interpolate the binary targets.
- `--no_flip`: a mirrored QR code is a different code.
- `--input_nc 1 --output_nc 1`: grayscale images.
- Everything else at the paper defaults: U-Net-256, 70×70 PatchGAN, batch norm, λ_L1 = 100, Adam 2e-4.
- Training schedule: 25 epochs (15 constant + 10 linear decay) instead of 200, to fit the compute budget.

**Replication target.** The proposal planned to match Pix2Pix's "published validation L1 error" on Facades. When setting this up we could not find a numeric Facades score in the paper; its quantitative evaluation uses other datasets, such as FCN scores on Cityscapes. We therefore compare **our retrain vs. the authors' released `facades_label2photo` checkpoint**, using the same metrics on the same test images. Facades has 400 train / 100 val / **106 test** images; the proposal said 100.

**Colab notebook** (`notebooks/colab_pix2pix.ipynb`). It:
1. regenerates the data and checks its fingerprint
2. trains and tests Pix2Pix
3. runs all evaluations
4. logs wall-clock time and GPU type per stage to `compute_log.json`, for the report's compute section

It resumes from Drive checkpoints after a disconnect. Before using GPU time, we ran the whole notebook end to end on CPU in a tiny test mode: 32 training images, 1 epoch, and fake Facades data. We also tested the resume logic.

## 4. Classical baselines: an early warning (Nov 18)

These were run before any GPU training, to have reference rows for the results table. v1 test split:

| Method | PSNR | SSIM | DSR | DSR at k=15 |
|---|---|---|---|---|
| No restoration | 12.55 | 0.564 | 47.5% | 0% |
| Otsu threshold | 10.69 | 0.687 | 34.6% | 0% |
| **Wiener deconvolution, true σ** (balance tuned on val) | 16.40 | 0.609 | **96.9%** | 85.2% |

Two more one-off checks:
- **Without the true σ.** Wiener tried at each of the 6 σ values used in v1, keeping any output that decodes, reaches 98.1%. The scripted blind baseline, which tries σ = 1…5 instead, reaches 98.6% (`results/classical/summary_all.json`).
- **More noise.** Wiener with the true σ still decodes 92.3% at noise std U[0.03, 0.06] and 83.0% at U[0.05, 0.10]. Tested on 300 images each.

**Interpretation.** A uniform, known-family Gaussian blur at low noise is nearly invertible, and the QR decoder's error correction absorbs the remaining errors. We flagged that learned models would probably saturate too, and laid out two options:
1. keep v1 and focus on image fidelity
2. build a harder dataset

The team decided to wait for the Pix2Pix numbers.

## 5. Colab run: Pix2Pix on v1 and the Facades replication

*Nov 18 evening (ET), Colab Pro, NVIDIA A100-SXM4-40GB, 1.66 GPU-hours in total.*

**Problems we hit and fixed:**
- **`pyzbar` couldn't find the zbar library.** Colab's image moved to Ubuntu 24.04, where the package is called `libzbar0t64`. The notebook now tries both names and fails early if neither installs.
- **Drive was missing most outputs after the run.** Colab uploads Drive writes in the background, and the runtime ended before the upload finished. The full results were recovered from the executed notebook (`results/pix2pix_v1/colab_run_executed.ipynb`). The notebook now ends by calling `drive.flush_and_unmount()` and downloading a results zip.

**Measured speed.** About 0.019 s per training iteration at batch 1, so ~2.5 min per QR epoch.

| Stage | A100 hours |
|---|---|
| Facades training (200 epochs) | 0.53 |
| QR training (25 epochs) | 1.03 |
| Everything else | ~0.1 |

**Facades replication: success.** Our retrain matches the released checkpoint to within 0.001 L1:

| | L1 ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|
| Released model | 0.1813 | 12.54 | 0.2363 |
| Our retrain | 0.1805 | 12.54 | 0.2360 |

**Pix2Pix on v1: perfect.**
- Test DSR is **100% at every k**, with PSNR 68.13 dB and SSIM 1.000.
- Latency is 2.7 ms/image (54.4M parameters).
- Samples are in `results/pix2pix_v1/qr_pix2pix_samples.png`.

**Is it a bug?** We checked before believing it:
- The training log shows the L1 term falling to ~0 within the first epochs. After that the discriminator sits at chance (G_GAN ≈ D_real ≈ D_fake ≈ ln 2 ≈ 0.693), which is what happens when outputs equal targets.
- The test payloads are disjoint from training, so the model can't memorize codes.
- The evaluation code had already passed the known-input checks (section 3).
- The sample figure shows module-exact reconstructions even at σ = 5 px.

**Why it is plausible.** At σ = 5 px, the QR pattern is attenuated to a few percent contrast, but the noise averaged over a 36–64 px module is smaller still. A model that knows the output is a binary grid can recover it. Wiener, which doesn't know that, already got 97%.

**Consequence.** On v1, Pix2Pix and any diffusion model will both score 100%, so the comparison the project is about can't be made there. This is a real finding, and the midway report uses it to motivate v2.

## 6. Designing dataset v2 (Nov 19)

**Goals:**
1. Realistic: simulate a phone photographing a QR code.
2. Not invertible by a known linear filter: unknown kernel type, plus nonlinear steps (JPEG, clipping) and information loss (low resolution).
3. Neither trivial nor impossible: a range of difficulty from mostly decodable to almost never decodable.
4. Pixel-aligned targets, which Pix2Pix and Palette both assume.

**Pipeline.** Each image draws a severity s ∈ {1…5}. Internally, the strength is L = s + offset.
1. **Lighting:** contrast loss and a linear shading gradient.
2. **Blur of a random type:** lens-defocus disk, camera-shake motion at a random angle, or Gaussian.
3. **Low-resolution capture:** area downsampling by up to 1 + 0.35L.
4. **Sensor noise:** read noise plus signal-dependent shot noise.
5. **JPEG:** quality decreasing with L.
6. **Resize back to 256.**

The exact formulas are in [`dataset.md`](dataset.md).

**Left out on purpose:** perspective and rotation. Warping the input but not the target would make the task rectification plus restoration, which neither model is designed for. It is listed as future work.

**Calibration.** We chose the offset on pilot payloads disjoint from the dataset (`experiments/v2_severity_calibration.py`, 120 images per severity). Decode rates:

| Offset | No restoration | Wiener, true kernel | Wiener, blind | No restoration, s=1 → s=5 |
|---|---|---|---|---|
| 0.0 | 51.2% | 81.5% | 70.2% | 100 → 3.3 |
| **1.5 (chosen)** | **24.3%** | **52.0%** | **40.7%** | **73.3 → 0** |
| 2.5 | 10.3% | 34.2% | 27.7% | 45.0 → 0 |

We chose offset 1.5:
- The easiest level is still mostly readable.
- The hardest level is unreadable for every classical method.
- Even an oracle that knows the exact blur kernel leaves about half the codes unreadable.

That leaves headroom for the learned models, and the per-level breakdown gives the main results plot.

**Bug caught in the prototype.** With unbounded contrast parameters, the black level could exceed the white level at high L, inverting the code. The final version caps the black level at 0.3 and the white level at no lower than 0.7.

**Decision.** The team reviewed the design and the calibration numbers and approved v2 as the benchmark for the rest of the project. v1 stays in the repo as the motivating result.

## 7. Implementing and verifying v2 (Nov 19)

- **Generator.** `make_qr_dataset.py --degradation v2`. Every sampled parameter is written to `metadata.csv`, and `make_kernel()` rebuilds the exact blur kernel from it.
- **v1 is untouched.** After the change we regenerated v1 and confirmed every folder fingerprint, `metadata.csv` and the decode report are bit-identical to before.
- **Verification.** All checks pass on v2: clean DSR 100%, binary targets, unique payloads, aligned pairs.

**No-restoration DSR, all 10k images:**

| | s=1 | s=2 | s=3 | s=4 | s=5 | All |
|---|---|---|---|---|---|---|
| Input DSR | 71.9% | 40.1% | 9.0% | 0.9% | 0.0% | 24.2% |

By blur type: defocus 30.0%, Gaussian 38.7%, motion 3.0%.

**Classical baselines on the v2 test split** (Wiener balance tuned on val):

| Method | DSR | s=1 | s=2 | s=3 | s=4 | s=5 | Defocus | Gaussian | Motion |
|---|---|---|---|---|---|---|---|---|---|
| No restoration | 24.0% | 73.6 | 40.0 | 9.6 | 0.5 | 0.0 | 25.6 | 39.7 | 4.8 |
| Otsu threshold | 12.2% | 53.2 | 8.3 | 0 | 0 | 0 | 15.8 | 16.3 | 3.8 |
| Wiener, true kernel | 51.9% | 100 | 85.0 | 56.8 | 18.9 | 7.0 | 51.2 | 64.3 | 38.9 |
| Wiener, blind | 42.3% | 79.6 | 67.8 | 46.7 | 17.9 | 6.1 | 44.9 | 70.0 | 8.6 |

**"Wiener, blind"** has no kernel knowledge. It tries Gaussian PSFs with σ = 1…5 and keeps the first output that decodes, so it uses the decoder as a checker. That makes it an optimistic baseline. It collapses on motion blur (8.6%), where the kernel shape is far from Gaussian.

The notebook now has a `DATASET` switch, defaulting to `"v2"`. It was re-tested end to end in CPU mode.

## 8. Reproducibility across CPU architectures

The v2 fingerprint matched on two x86-64 machines: the Linux container and Colab, `297b66cf0ba90150`. **Amey's Apple-silicon Mac produced a different one** (`038afbd4df42e0e0`), even though `metadata.csv`, and therefore every sampled parameter, was identical. Comparing 8 test images pixel by pixel: 13–22% of pixels differ, by at most 2 grey levels out of 255.

`experiments/v2_platform_check.py` hashes each pipeline stage. The RNG streams, blur kernels and JPEG codec agree between architectures. OpenCV's float32 `filter2D`, `INTER_AREA` downsample and uint8 `INTER_LINEAR` upsample round differently on ARM vs. x86 SIMD. v1 is unaffected because it uses no resizing and its single blur happened to round identically.

**Decision.** The differences are far below the image noise (std ≈ 1–17 grey levels), but for a clean comparison **all training and evaluation runs on x86** (Colab and the cluster). The notebook checks the fingerprint and warns if it differs.

## 9. Pix2Pix on v2 (Nov 19)

*Colab, NVIDIA L4 (no A100 was available), 25 epochs, 1.87 GPU-hours for training (1.93 h in total).*

The classical baselines computed on Colab came out byte-identical to our local x86 run, which confirms Colab used exactly the team's v2 data.

The last notebook cell's download hung in the browser. That cell had been set to save to Drive only *after* the download, so the stuck download blocked the save. The cell now saves to Drive first, keeps a copy of the zip on Drive, and downloads last.

**Results** (test split; full analysis in [`results/pix2pix_v2/analysis.md`](../results/pix2pix_v2/analysis.md)):

| Method | DSR | s=1 | s=2 | s=3 | s=4 | s=5 | Gaussian | Defocus | Motion |
|---|---|---|---|---|---|---|---|---|---|
| Wiener, true kernel | 51.9% | 100 | 85.0 | 56.8 | 18.9 | 7.0 | 64.3 | 51.2 | 38.9 |
| **Pix2Pix** | **58.1%** | 89.5 | 82.8 | 69.3 | 36.8 | 19.1 | 83.1 | 62.2 | 25.8 |

PSNR is 39.1 dB (Wiener: 11.2), SSIM 0.847, and latency 2.7 ms/image on the L4.

**What we learned:**
- **Pix2Pix is the strongest method overall.** It wins most at high severity, without kernel knowledge, and turns none of the 240 already-decodable inputs into failures.
- **It is weakest on motion blur.** All 52 of its failures at s ≤ 2 are motion blur, where oracle Wiener does better.
- **Failures are all-or-nothing hallucinations.** The output is a crisp QR code with correct finder patterns but wrong data modules: median PSNR 14 dB on failures vs. 68 dB on successes.
- **Pix2Pix and Wiener succeed on different images.** Either-one-decodes would be 65.8%.
- **Smaller modules (v3) and lower capture resolution hurt most.**

**Consequence for the DDPM.** v2 does what it was designed for: neither classical methods nor Pix2Pix saturate it. The comparison should focus on motion blur and s ≥ 4, and on whether a sampling model handles ambiguity better than a model that confidently hallucinates. A best-of-N evaluation with the decoder as a checker is a natural extra experiment for the DDPM. Pix2Pix keeps dropout on at test time, so it can be given the same treatment.

## Deviations from the proposal

| # | Proposal | What we did | Why | Where |
|---|---|---|---|---|
| 1 | Gaussian kernel k = 5…15, default σ | σ = k/3 with a full kernel (v1) | The original spec left 100% of inputs decodable, so DSR could not measure restoration | §1 |
| 2 | QR-Restore-10K (Gaussian blur) as the benchmark | **v2 camera-capture dataset** as the main benchmark; v1 kept as a motivating result | Pix2Pix scored 100% and Wiener 97% on v1, so it can't compare GAN vs. diffusion | §4–7 |
| 3 | Reproduce Pix2Pix's "published validation L1" on Facades | Retrain vs. the authors' released checkpoint, same metrics and images | We found no numeric Facades result in the paper to match | §3, §5 |
| 4 | Facades test set of 100 images | 106 test images (the official split) | The dataset's actual test split | §3 |
| 5 | Pix2Pix on the Slurm cluster | Pix2Pix on Colab Pro (A100 for v1 and Facades, L4 for v2); cluster kept for the DDPM | Faster to start; the DDPM needs the longer runs | §5, §9 |
| 6 | Pix2Pix default 200-epoch schedule (implicit) | 25 epochs (15 + 10 decay), batch 1 | Compute budget; L1 had converged on v1 | §3, §5 |
| 7 | Metrics: DSR, PSNR, SSIM, latency | Same, plus per-severity / per-blur-type breakdowns and **classical baselines** (Otsu, Wiener true-kernel, Wiener blind) | Reviewers will ask what a non-learned method achieves; per-level results show where methods differ | §4, §7 |

## Open items

- [x] **Pix2Pix on v2:** 58.1% DSR (§9).
- [ ] Optional: Pix2Pix best-of-N (dropout sampling + decoder check), for a fair comparison with DDPM sampling.
- [ ] **Conditional DDPM on v2** (Divyansh, Sai). Palette-style conditioning on the blurred image, DDIM sampling at 10/25/50 steps, then latency vs. DSR.
- [ ] **Midway executive summary**, due Fri Nov 20, 11:59pm. A draft is in `reports/midway/` (built from the course template); the team needs to review and edit it, and fill in its two red TODOs. It covers:
  - v1 finding
  - Facades replication
  - v2 design and baselines
  - skeleton tables for the DDPM
  - AI-use section (from [`ai_use.md`](ai_use.md))
  - compute section: 1.66 A100-hours + 1.93 L4-hours so far
- [ ] Optional real-world test set: photograph 50–100 printed QR codes. DSR needs only the payload, not a pixel-aligned target.
- [ ] Future work: perspective/rotation, which needs rectification or alignment-free losses.
