# QR-Restore: Generative Restoration of Blurred QR Codes

10-423/623/723 Generative AI (Fall 2026) course project. Team: Divyansh Sood, Sai Pothuri, Amey Gupta.

We treat QR deblurring as paired conditional image-to-image translation and compare two models:

- **Pix2Pix**, a conditional GAN. This is the baseline and the replication target.
- **A Palette-style conditional DDPM**, sampled with DDIM at T ∈ {10, 25, 50} steps.

Both are evaluated on PSNR, SSIM and, as the primary metric, **Decoding Success Rate (DSR)**: the share of outputs from which pyzbar recovers the exact payload. The full plan is in [`docs/proposal.pdf`](docs/proposal.pdf).

---

## Status (updated Nov 19)

| Item | Owner | Status |
|---|---|---|
| QR-Restore-10K generator + verification | Amey | ✅ Done ([details](docs/dataset.md)) |
| Evaluation script: DSR / PSNR / SSIM per k, latency, Facades metrics | Amey | ✅ `scripts/eval_restoration.py` |
| Classical baselines (no restoration / Otsu / Wiener) | Amey | ✅ [results below](#classical-baselines-read-this) |
| Colab notebook: Facades replication + QR Pix2Pix | Amey | ✅ `notebooks/colab_pix2pix.ipynb` |
| Pix2Pix replication on CMP Facades | Amey | ✅ **matches the released model** ([results](#first-results-nov-19-a100-166-gpu-hours)) |
| Pix2Pix baseline on QR-Restore-10K (v1) | Amey | ✅ **100% DSR at every blur level**: v1 is too easy |
| **Dataset v2 (camera capture): design, generator, verification, classical baselines** | All (design) / Amey | ✅ [details](#dataset-v2-current-qr-restore-10k-v2) |
| Pix2Pix baseline on v2 (Colab, `DATASET = "v2"`) | Amey | ⏳ next: ~1.2 h on an A100 |
| Slurm/GPU environment + DDPM setup (**train on v2**) | Divyansh | ⬜ |
| **Midway executive summary (due Fri Nov 20, 11:59pm)** | All | ⬜ |
| DDPM training, DDIM step ablation, latency logging | Divyansh, Sai | ⬜ |
| Poster (session Fri Dec 4) / final summary + code (Dec 10) | All | ⬜ |

---

## Repo layout

```
QR-Restore/
├── scripts/
│   ├── make_qr_dataset.py     # builds QR-Restore-10K v1 / v2 (deterministic, seed 10423)
│   ├── verify_dataset.py      # sanity checks + pyzbar decode stats
│   └── eval_restoration.py    # qr | classical | facades | latency evaluation
├── notebooks/
│   ├── colab_pix2pix.ipynb    # Colab: Facades replication + QR Pix2Pix train/test/eval
│   └── build_notebook.py      # regenerates the notebook from scripts/ (keeps them in sync)
├── docs/
│   ├── proposal.pdf
│   ├── dataset.md             # dataset card: generation, verification, usage
│   └── figures/               # qr_restore_samples.png (v1), qr_restore_v2_samples.png
├── results/
│   ├── dataset/ dataset_v2/   # decode_report.json + config.json from each generator run
│   ├── classical/ classical_v2/  # classical baseline results on each test split
│   └── pix2pix_v1/            # first Colab run: tables, figures, compute, executed notebook
└── data/                      # NOT tracked in git (~950 MB each); regenerate locally (below)
```

## Quickstart

```bash
git clone <this repo> && cd QR-Restore
pip install -r requirements.txt          # pyzbar also needs the zbar C library:
                                         #   macOS: brew install zbar   Ubuntu: apt install libzbar0
# v2 (current):
python scripts/make_qr_dataset.py --out data/QR-Restore-10K-v2 --degradation v2   # ~45 s on 4 cores
python scripts/verify_dataset.py  --root data/QR-Restore-10K-v2                    # ALL CHECKS PASSED
# v1 (original, solved):
python scripts/make_qr_dataset.py --out data/QR-Restore-10K
```

The data is **not in git**. It is deterministic, so everyone regenerates it rather than passing it around; the course also says not to upload data with the code. To check that your copy matches, run this inside the dataset folder:

```bash
cd train/blurred && ls | sort | xargs sha256sum | sha256sum | cut -c1-16
# macOS without coreutils: replace both `sha256sum` with `shasum -a 256`
```

| Dataset | Expected `train/blurred` fingerprint | Reproducibility |
|---|---|---|
| v1 | `03a7b3d2b48188f4` | bit-identical everywhere we tested (Linux x86, Colab, Apple-silicon Mac) |
| v2 | `297b66cf0ba90150` | bit-identical on x86 (Linux container, Colab). An Apple-silicon Mac gives `038afbd4df42e0e0`: identical parameters, but OpenCV's resize and blur round differently on ARM, so ~15–20% of pixels differ by 1–2 grey levels (out of 255). That's negligible next to the noise, but **train and evaluate on x86** (Colab / cluster) so everyone uses the same pixels. |

---

## Dataset v2 (current): QR-Restore-10K-v2

Pix2Pix scored 100% and Wiener 97% on v1 (results below), so the team switched to **v2, which simulates a phone capture**.
- Same 10,000 payloads, clean targets and 8k/1k/1k split as v1. Targets stay clean, binary and pixel-aligned.
- Each image draws a **severity s ∈ {1…5}** and goes through:
  1. **Lighting:** lower contrast and a linear shading gradient.
  2. **Blur of a random, unknown type:** lens-defocus disk (radius ≈ 3.5–9.3 px), camera-shake motion at a random angle (length ≈ 11–31 px), or Gaussian (σ ≈ 2.0–5.0 px).
  3. **Low-resolution capture:** downsampled by up to ~3.3×, then resized back to 256.
  4. **Sensor noise:** read noise plus signal-dependent shot noise, std up to ~0.07.
  5. **JPEG:** quality from ~63 down to 20.
- Every parameter is in `metadata.csv`. `make_kernel()` rebuilds the exact blur kernel, which is what "Wiener, true kernel" uses.
- No geometric warps, because Pix2Pix and Palette both assume pixel alignment. Listed as future work.

![v2 samples](docs/figures/qr_restore_v2_samples.png)

**Classical baselines on the v2 test split** (1,000 images; the Wiener balance was tuned on val):

| Method | PSNR | SSIM | DSR % | s=1 | s=2 | s=3 | s=4 | s=5 |
|---|---|---|---|---|---|---|---|---|
| No restoration | 9.94 | 0.495 | 24.0 | 73.6 | 40.0 | 9.6 | 0.5 | 0.0 |
| Otsu threshold | 7.59 | 0.552 | 12.2 | 53.2 | 8.3 | 0.0 | 0.0 | 0.0 |
| Wiener, true kernel | 11.15 | 0.375 | 51.9 | 100 | 85.0 | 56.8 | 18.9 | 7.0 |
| Wiener, blind (σ search + decoder check) | 10.07 | 0.398 | 42.3 | 79.6 | 67.8 | 46.7 | 17.9 | 6.1 |

**By blur type (DSR %):**

| Method | Defocus | Gaussian | Motion |
|---|---|---|---|
| No restoration | 25.6 | 39.7 | 4.8 |
| Wiener, true kernel | 51.2 | 64.3 | 38.9 |
| Wiener, blind | 44.9 | 70.0 | 8.6 |

Even with the true kernel, classical deconvolution leaves about half the codes unreadable. It fails almost completely at s = 4–5 and on motion blur when the kernel is unknown. Unlike v1, this leaves real room for the learned models.

The v2 calibration (the severity offset) was tuned on a separate 600-image pilot with different payloads, not on these test images.

## Dataset v1 (original, superseded)

10,000 pairs at 256×256 grayscale, split 8k train / 1k val / 1k test. Every payload is unique.

- **Clean images:** strictly binary QR codes (versions 1–3, ECC level M).
- **Blurred images:** Gaussian defocus at severity k ∈ {5, 7, …, 15} with σ = k/3, plus sensor noise with std 0.01–0.03.
- **Pix2Pix format:** an `aligned/` copy holds side-by-side `[blurred | clean]` images.

![samples](docs/figures/qr_restore_samples.png)

**No-restoration baseline.** This is the DSR of the blurred inputs themselves, and it should be the first row of the results table:

| k | 5 | 7 | 9 | 11 | 13 | 15 | all |
|---|---|---|---|---|---|---|---|
| Input DSR | 100% | 100% | 74.3% | 17.0% | 1.4% | 0.0% | 48.2% |

Clean images decode 100%, which confirms the evaluation harness works.

### ⚠️ Change from the proposal: please read

The proposal specified kernel sizes 5–15 with OpenCV's default σ, which is at most 2.6 px. In a 600-image pilot, **pyzbar decoded 100% of those blurred inputs**, so DSR could not show any improvement from restoration. We kept k = 5–15 as the severity levels but set **σ = k/3** (1.67–5 px) with a full Gaussian kernel. That spans "always decodable" at k ≤ 7 to "never decodable" at k = 15. The original spec can still be generated with `--sigma-rule opencv`. The midway report should mention this change.

## First results (Nov 19, A100, 1.66 GPU-hours)

Everything is in [`results/pix2pix_v1/`](results/pix2pix_v1/), including the executed notebook with its full logs.

**Facades replication.** Our retrain matches the authors' released checkpoint almost exactly (labels→photo, same 106 test images, same metrics):

| Facades labels→photo (106 test) | L1 ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|
| Released model (Isola et al.) | 0.1813 | 12.54 | 0.2363 |
| Our retrain (200 epochs, batch 1, repo defaults, 0.53 h on A100) | 0.1805 | 12.54 | 0.2360 |

**QR-Restore-10K v1, test split (1,000 images):**

| Method | PSNR | SSIM | DSR % | k=5 | k=7 | k=9 | k=11 | k=13 | k=15 | ms/img (A100) |
|---|---|---|---|---|---|---|---|---|---|---|
| No restoration (blurred input) | 12.55 | 0.564 | 47.5 | 100 | 100 | 75.2 | 15.9 | 2.0 | 0.0 | – |
| Otsu threshold | 10.69 | 0.687 | 34.6 | 100 | 100 | 15.2 | 0.0 | 0.0 | 0.0 | – |
| Wiener deconvolution (true σ) | 16.40 | 0.609 | 96.9 | 100 | 100 | 99.4 | 99.4 | 100 | 85.2 | – |
| **Pix2Pix** (25 epochs, batch 1, 1.03 h) | **68.13** | **1.000** | **100** | 100 | 100 | 100 | 100 | 100 | 100 | 2.7 |

![Pix2Pix samples](results/pix2pix_v1/qr_pix2pix_samples.png)

**What this means.** Pix2Pix recovers the exact ground truth: PSNR 68 dB means essentially every pixel is right. It does this even at σ = 5 px, where the blur is wider than a QR module.

The training log tells the same story. The L1 term drops to ~0 within the first epochs. The discriminator then sits at chance (all losses ≈ ln 2 ≈ 0.693) because the outputs can't be told apart from the targets.

This is a genuine deblurring result, not a bug:
- test payloads never appear in training
- the evaluation code was checked on known inputs
- the sample outputs match ground truth to the module

But it leaves **no room to compare GAN vs. diffusion on v1**: both will score 100%.

The midway report can use this as the motivating finding for **dataset v2**. That needs degradations that a fixed, invertible Gaussian blur at low noise doesn't cover, chosen so that no restoration gives low DSR and Pix2Pix doesn't saturate. Candidates:
- unknown kernels (disk defocus, motion blur)
- JPEG compression
- low-resolution capture
- perspective warps
- heavier noise

**Drive sync issue (fixed in the notebook):** after the run, Drive was missing most output files, because Colab ended the runtime before its background Drive upload finished. The notebook now ends with a cell that downloads a results zip and forces the Drive upload (`drive.flush_and_unmount()`).

## Classical baselines (read this)

These ran on the test split with `python scripts/eval_restoration.py classical --data data/QR-Restore-10K --out results/classical`. The Wiener balance was tuned on the val split.

| Method | PSNR | SSIM | DSR % | k=5 | k=7 | k=9 | k=11 | k=13 | k=15 |
|---|---|---|---|---|---|---|---|---|---|
| No restoration | 12.55 | 0.564 | 47.5 | 100 | 100 | 75.2 | 15.9 | 2.0 | 0.0 |
| Otsu threshold | 10.69 | 0.687 | 34.6 | 100 | 100 | 15.2 | 0.0 | 0.0 | 0.0 |
| Wiener deconvolution (true σ, balance 0.001) | 16.40 | 0.609 | **96.9** | 100 | 100 | 99.4 | 99.4 | 100 | 85.2 |

**⚠️ Classical deconvolution almost solves dataset v1.** With the true σ, Wiener reaches 96.9% DSR. It does nearly as well without being told σ. Trying Wiener at each of the 6 σ levels and keeping any result that decodes gives **98.1%** on test (one-off check, not in the script). Even with 3× more noise (std 0.05–0.10), Wiener with the true σ still gets 83%.

Uniform Gaussian blur plus mild Gaussian noise is a nearly invertible degradation, and the QR decoder's error correction does the rest. Pix2Pix and the DDPM will probably also land in the high 90s, so DSR alone won't separate them. Two ways to respond:

1. **Keep v1 and change the story.** Classical methods recover decodability but not the image: Wiener's PSNR is only 16 dB. The generative models should produce near-binary outputs with much higher PSNR/SSIM. In that framing, the hardest level (k = 15) and fidelity metrics are where models differ.
2. **Make dataset v2 harder in ways linear inversion can't undo.** Options: unknown non-Gaussian kernels (disk defocus, motion blur), JPEG compression, low-resolution capture (downsample then upsample), contrast/gamma changes, small perspective warps. This is the more convincing generative-modeling project but needs a team decision soon. The generator is one script, and the notebook takes `DATA_ARGS`.

Either way, include the Wiener row in the midway table. A reviewer will ask about it.

## Running Pix2Pix on Colab

1. Open `notebooks/colab_pix2pix.ipynb` in Colab (File → Upload notebook, or the GitHub tab with private repos enabled). `DATASET = "v2"` is the default. Facades and the pilot are switched off because they're already done.
2. Runtime → Change runtime type → **A100** (L4 also works).
3. Runtime → **Run all**, and approve Google Drive access.

The notebook:
- regenerates the dataset and checks its fingerprint
- trains Pix2Pix on Facades and compares it with the authors' released model
- runs a 1-epoch QR pilot that prints the estimated time for the full run
- trains the QR model for 25 epochs (15 at constant LR, 10 decaying)
- evaluates on the test set
- writes the results table, the replication table, loss curves, sample outputs and `compute_log.json` (for the report's compute section) to `MyDrive/QR-Restore-runs/`

**If Colab disconnects, Run all again.** Finished stages are skipped, and training resumes from the last saved epoch (saved every ≤5 epochs). Checkpoints take about 3 GB of Drive space.

The Pix2Pix paper gives no numeric Facades score. The replication table therefore compares **our retrain vs. the authors' released checkpoint**, with the same metrics on the same 106 test images.

## Notes for training

**Pix2Pix** ([junyanz/pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)):

```bash
python train.py --dataroot <path>/QR-Restore-10K/aligned --name qr_pix2pix --model pix2pix \
  --direction AtoB --input_nc 1 --output_nc 1 --preprocess none --no_flip
```

- Use `--preprocess none`. The default resize to 286 followed by a crop to 256 interpolates the binary target.
- `--input_nc 1 --output_nc 1` keeps the images grayscale.

**DDPM (diffusers):** condition on `{split}/blurred/NNNNNN.png` and predict `{split}/clean/NNNNNN.png`. Files are matched by name.

**Reporting:**
- Report DSR **per k** as well as overall. All the headroom is at k ≥ 9.
- `metadata.csv` also has `qr_version` / `module_px`, so results can be broken down by module size. Input DSR drops from 63% at v1 to 40% at v3.

---

## Human work & AI use log

The course requires this in the midway report, poster and final summary, so keep it updated as we go.

| Date | Component | AI tool | How AI was used | Human work | Verification |
|---|---|---|---|---|---|
| Nov 18 | Dataset generator + verifier (`scripts/`) | Claude (Cowork) | Wrote both scripts. Ran the pilot that showed the proposal's blur level was too mild. Measured decode rates across σ. Set up this repo. | Amey picked the final blur setting (σ = k/3, full kernel) from the measured options. The team will review it. | Clean DSR = 100% on all 10k. All clean images binary. No payload overlap between splits. Aligned images match pixel-for-pixel. Same hashes on two machines. |
| Nov 18 | Evaluation script, classical baselines, Colab notebook | Claude (Cowork) | Wrote `eval_restoration.py` and the notebook. Read the pix2pix repo to choose the right flags. Ran the classical baselines and flagged that Wiener nearly solves v1. | Amey chose Colab and the run plan. The team decides the v1 vs. v2 question. | Eval checked on known inputs: clean images as predictions give 100% DSR and SSIM 1.0, and blurred images reproduce the verifier's 47.5%. Whole notebook run end-to-end in a CPU test mode (tiny data, 1 epoch, fake Facades) before the GPU run. Resume-from-checkpoint tested. |
| Nov 19 | Analysis of the first Colab run | Claude (Cowork) | Pulled the tables and figures out of the executed notebook. Checked the training logs. Wrote up the results. Added the Drive flush and export cell. | Amey ran the full Colab pipeline on an A100 and checked that every cell finished. | Pix2Pix's perfect score was checked against the loss logs (L1 → 0, discriminator at chance) and the sample figure. Test payloads are disjoint from training. The eval code was already checked on known inputs. New notebook cell re-tested in CPU mode. |
| Nov 19 | Dataset v2 (camera capture) | Claude (Cowork) | Proposed the v2 design and calibrated it on a 600-image pilot. Implemented `--degradation v2`. Updated the verifier, the eval (true-kernel and blind Wiener) and the notebook. | The team reviewed and approved the v2 design before implementation. | v1 output checked bit-identical after the change (all hashes and the decode report). v2 verified: clean DSR 100%, binary targets, unique payloads, aligned pairs. Same v2 fingerprint on two x86 machines; the ARM difference was measured (≤2 grey levels) and documented. Notebook re-run end-to-end in CPU test mode. |
