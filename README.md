# QR-Restore: Generative Restoration of Blurred QR Codes

10-423/623/723 Generative AI (Fall 2026) course project. Team: Divyansh Sood, Sai Pothuri, Amey Gupta.

We treat QR deblurring as paired conditional image-to-image translation: blurred photo in, clean QR code out. We compare two generative models:

- **Pix2Pix**, a conditional GAN. This is the baseline and the replication target.
- **A Palette-style conditional DDPM**, sampled with DDIM at T ∈ {10, 25, 50} steps.

The primary metric is **Decoding Success Rate (DSR)**: the share of restored test images from which `pyzbar` recovers the exact payload. PSNR, SSIM and inference latency are secondary. The original plan is in [`docs/proposal.pdf`](docs/proposal.pdf).

## Reading guide (for TAs and teammates)

| If you want… | Read |
|---|---|
| The current state and headline numbers | this page, [Where we are](#where-we-are) and [Key results](#key-results-so-far) |
| *What we did and why*: every decision, with the evidence behind it | [`docs/project_log.md`](docs/project_log.md) |
| Where we changed the proposal and why | [`docs/project_log.md#deviations-from-the-proposal`](docs/project_log.md#deviations-from-the-proposal) |
| How the datasets are built and checked | [`docs/dataset.md`](docs/dataset.md) |
| What was human work, what used AI, and how we checked it | [`docs/ai_use.md`](docs/ai_use.md) |
| How to reproduce any number | [Reproducing the results](#reproducing-the-results) below |
| The pilot experiments behind our calibration choices | [`experiments/`](experiments/) |

## Where we are

*Updated Nov 19, 2026 (after the Pix2Pix v2 run).*

| Item | Owner | Status |
|---|---|---|
| Dataset v1 (Gaussian blur): generator + verification | Amey | ✅ done, then **superseded** (too easy, see below) |
| Pix2Pix replication on CMP Facades | Amey | ✅ **matches the authors' released model** |
| Pix2Pix baseline on v1 | Amey | ✅ 100% DSR at every blur level |
| Classical baselines (no restoration, Otsu, Wiener true-kernel / blind) | Amey | ✅ on v1 and v2 |
| **Dataset v2 (camera capture)**: design, generator, verification | Team design, Amey implementation | ✅ **current benchmark** |
| Pix2Pix baseline on v2 | Amey | ✅ **58.1% DSR**, the best method so far; weak on motion blur ([analysis](results/pix2pix_v2/analysis.md)) |
| Slurm/GPU environment + conditional DDPM (train on v2) | Divyansh | ⬜ |
| DDPM training, DDIM step ablation, latency vs. DSR | Divyansh, Sai | ⬜ |
| **Midway executive summary: due Fri Nov 20, 11:59pm** | All | 📝 draft in [`reports/midway/`](reports/midway/main.pdf): team review + 2 TODOs left |
| Poster (Fri Dec 4), final summary + code (Dec 10) | All | ⬜ |

## Key results so far

**1. Replication: Pix2Pix on CMP Facades.** Labels→photo, 106 test images. We found no numeric Facades score in the paper, so we compare our retrain against the authors' released checkpoint using the same metrics on the same images:

| | L1 ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|
| Released model (Isola et al.) | 0.1813 | 12.54 | 0.2363 |
| Our retrain (200 epochs, batch 1, repo defaults, 0.53 A100-h) | 0.1805 | 12.54 | 0.2360 |

**2. Dataset v1 is solved, which motivated v2.** v1 is Gaussian blur with σ = k/3 at k = 5…15, plus mild noise. Test DSR:

| Method | DSR | Hardest level (k=15) | PSNR |
|---|---|---|---|
| No restoration | 47.5% | 0% | 12.55 |
| Wiener deconvolution, true σ | 96.9% | 85.2% | 16.40 |
| **Pix2Pix** (25 epochs, 1.03 A100-h, 2.7 ms/img) | **100%** | **100%** | **68.13** |

Pix2Pix reproduces the targets essentially pixel for pixel, so v1 can't separate a GAN from a diffusion model. Details and sanity checks are in the [project log](docs/project_log.md#5-colab-run-pix2pix-on-v1-and-the-facades-replication).

**3. Dataset v2: a camera-capture benchmark with room to improve.** Each image gets a severity s = 1…5 and goes through:
- lower contrast and uneven shading
- a blur of random, unknown type: lens defocus, camera-shake motion or Gaussian
- low-resolution capture
- sensor noise
- JPEG compression

Classical baselines on the test set (1,000 images):

| Method | DSR % | s=1 | s=2 | s=3 | s=4 | s=5 |
|---|---|---|---|---|---|---|
| No restoration | 24.0 | 73.6 | 40.0 | 9.6 | 0.5 | 0.0 |
| Otsu threshold | 12.2 | 53.2 | 8.3 | 0.0 | 0.0 | 0.0 |
| Wiener, true kernel (oracle) | 51.9 | 100 | 85.0 | 56.8 | 18.9 | 7.0 |
| Wiener, blind (σ search + decoder check) | 42.3 | 79.6 | 67.8 | 46.7 | 17.9 | 6.1 |
| **Pix2Pix** (L4, 1.87 GPU-h, 2.7 ms/img) | **58.1** | 89.5 | 82.8 | **69.3** | **36.8** | **19.1** |
| Conditional DDPM (DDIM 10/25/50) | ⬜ | | | | | |

Pix2Pix beats every classical method overall, by 2–3× at s = 4–5, without knowing the blur kernel. It never breaks an image that already decodes.

Oracle Wiener still wins at s = 1 and on **motion blur** (38.9% vs. 25.8%). When Pix2Pix fails, it outputs a crisp but *wrong* QR code (median PSNR 14 dB vs. 68 dB when it succeeds). Motion blur and s ≥ 4 are where the DDPM comparison will be decided. Full analysis: [`results/pix2pix_v2/analysis.md`](results/pix2pix_v2/analysis.md).

![DSR by severity and blur type](results/pix2pix_v2/dsr_by_severity_and_blur_type_v2.png)

![v2 samples](docs/figures/qr_restore_v2_samples.png)

## Repo layout

```
QR-Restore/
├── README.md                  # you are here
├── docs/
│   ├── project_log.md         # research log: what we did, why, evidence, deviations from the proposal
│   ├── dataset.md             # dataset card for v1 and v2
│   ├── ai_use.md              # human work vs. AI assistance, and how each piece was verified
│   ├── proposal.pdf
│   └── figures/               # dataset sample figures (v1, v2)
├── scripts/
│   ├── make_qr_dataset.py     # dataset generator: --degradation v1 | v2 (deterministic, seed 10423)
│   ├── verify_dataset.py      # sanity checks + pyzbar decode statistics
│   └── eval_restoration.py    # evaluation: qr | classical | facades | latency
├── notebooks/
│   ├── colab_pix2pix.ipynb    # Colab: (Facades replication) + QR Pix2Pix train / test / eval
│   └── build_notebook.py      # rebuilds the notebook from scripts/ so the two never drift apart
├── experiments/               # small pilot scripts behind our calibration decisions
├── reports/midway/            # midway executive summary (LaTeX, course template) + compiled PDF
├── results/
│   ├── dataset/  dataset_v2/       # decode report + generator config of each dataset
│   ├── classical/  classical_v2/   # classical baselines on each test split
│   ├── pix2pix_v1/                 # Colab run #1: Facades + Pix2Pix on v1 (tables, figures, executed notebook)
│   └── pix2pix_v2/                 # Colab run #2: Pix2Pix on v2, with per-image scores and analysis.md
└── data/                      # NOT in git (~0.8–1 GB per dataset): regenerate with the scripts
```

## Reproducing the results

**Setup.** Python ≥ 3.10:

```bash
pip install -r requirements.txt
```

`pyzbar` also needs the zbar C library: `brew install zbar` on macOS, or `apt install libzbar0` (`libzbar0t64` on Ubuntu 24.04).

**Datasets.** These are deterministic, so regenerate them instead of downloading. The course also asks us not to upload data.

```bash
python scripts/make_qr_dataset.py --out data/QR-Restore-10K-v2 --degradation v2   # ~45 s
python scripts/verify_dataset.py  --root data/QR-Restore-10K-v2                    # → ALL CHECKS PASSED
python scripts/make_qr_dataset.py --out data/QR-Restore-10K                        # v1
```

**Check that your copy matches the team's.** Run this inside the dataset folder:

```bash
cd train/blurred && ls | sort | xargs sha256sum | sha256sum | cut -c1-16
```

On macOS without coreutils, use `shasum -a 256` in place of both `sha256sum`.

| Dataset | Expected fingerprint | Notes |
|---|---|---|
| v1 | `03a7b3d2b48188f4` | identical on every machine we tried |
| v2 | `297b66cf0ba90150` | identical on x86-64 (Linux, Colab). Apple-silicon Macs give `038afbd4df42e0e0`: OpenCV rounding differs by 1–2 grey levels on ~15–20% of pixels. **Train and evaluate on x86** ([why](docs/project_log.md#8-reproducibility-across-cpu-architectures)). |

**Every number on this page:**

| Result | Command / place |
|---|---|
| Dataset decode statistics | `python scripts/verify_dataset.py --root data/<dataset>` → `decode_report.json` (copies in `results/dataset*/`) |
| Classical baselines | `python scripts/eval_restoration.py classical --data data/<dataset> --out results/<dir>` |
| Pix2Pix (and Facades) | `notebooks/colab_pix2pix.ipynb` on a Colab A100 (instructions below) |
| Any model's outputs | `python scripts/eval_restoration.py qr --pred-dir <folder of restored PNGs> --pattern "{id}.png" --data data/<dataset> --method <name> --out <dir>` |

**Colab.**
1. Open `notebooks/colab_pix2pix.ipynb`.
2. Runtime → Change runtime type → **A100**.
3. Runtime → **Run all**.
4. **Keep the tab open** until the last cell downloads `qr_results_export.zip`.

Set `DATASET` (`"v2"` by default) and `RUN_FACADES` in the first cell. Outputs go to `MyDrive/QR-Restore-runs/`. If the session drops, Run all again: finished stages are skipped and training resumes from the last checkpoint.

**Pix2Pix flags we use, and why.** We use [junyanz/pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) at commit `2a7afba`:

```bash
python train.py --dataroot <data>/aligned --model pix2pix --direction AtoB \
  --input_nc 1 --output_nc 1 --preprocess none --no_flip --batch_size 1 --n_epochs 15 --n_epochs_decay 10
```

- `--preprocess none`: the default resize-to-286-then-crop would blur the binary targets.
- `--no_flip`: a flipped QR code is a different code.
- `--input_nc 1 --output_nc 1`: the images are grayscale.
- 25 epochs instead of the default 200: compute budget. The L1 loss had plateaued by then on v1.

**For the DDPM.** Condition on `<data>/<split>/blurred/NNNNNN.png` and predict `<data>/<split>/clean/NNNNNN.png`; files are matched by name. Report DSR per severity level and per blur type (`kernel_type` in `metadata.csv`) as well as overall.
