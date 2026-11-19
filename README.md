# QR-Restore: Generative Restoration of Blurred QR Codes

10-423/623/723 Generative AI (Fall 2026) course project. Team: Divyansh Sood, Sai Pothuri, Amey Gupta.

We treat QR deblurring as paired conditional image-to-image translation and compare two models:

- **Pix2Pix**, a conditional GAN. This is the baseline and the replication target.
- **A Palette-style conditional DDPM**, sampled with DDIM at T ∈ {10, 25, 50} steps.

Both are evaluated on PSNR, SSIM and, as the primary metric, **Decoding Success Rate (DSR)**: the share of outputs from which pyzbar recovers the exact payload. The full plan is in [`docs/proposal.pdf`](docs/proposal.pdf).

---

## Status (updated Nov 18)

| Item | Owner | Status |
|---|---|---|
| QR-Restore-10K generator + verification | Amey | ✅ Done ([details](docs/dataset.md)) |
| Pix2Pix replication on CMP Facades | Amey | ⬜ |
| Pix2Pix baseline on QR-Restore-10K | Amey | ⬜ |
| DSR / PSNR / SSIM evaluation of model outputs | Amey | ⬜ (`decode_ok()` in `scripts/verify_dataset.py` already implements the DSR criterion) |
| Slurm/GPU environment + DDPM setup | Divyansh | ⬜ |
| **Midway executive summary (due Fri Nov 20, 11:59pm)** | All | ⬜ |
| DDPM training, DDIM step ablation, latency logging | Divyansh, Sai | ⬜ |
| Poster (session Fri Dec 4) / final summary + code (Dec 10) | All | ⬜ |

---

## Repo layout

```
QR-Restore/
├── scripts/
│   ├── make_qr_dataset.py     # builds QR-Restore-10K (deterministic, seed 10423)
│   └── verify_dataset.py      # sanity checks + pyzbar decode stats
├── docs/
│   ├── proposal.pdf
│   ├── dataset.md             # dataset card: generation, verification, usage
│   └── figures/qr_restore_samples.png
├── results/
│   └── dataset/               # decode_report.json + config.json from the generator run
└── data/                      # NOT tracked in git (~950 MB); regenerate locally (below)
```

## Quickstart

```bash
git clone <this repo> && cd QR-Restore
pip install -r requirements.txt          # pyzbar also needs the zbar C library:
                                         #   macOS: brew install zbar   Ubuntu: apt install libzbar0
python scripts/make_qr_dataset.py --out data/QR-Restore-10K      # ~30-60 s on 4 cores
python scripts/verify_dataset.py  --root data/QR-Restore-10K     # should print ALL CHECKS PASSED
```

The data is **not in git**. It is deterministic, so everyone regenerates the identical dataset rather than passing it around. A Mac (arm64) and a Linux x86 box produced bit-identical files. The course also says not to upload data with the code. To check that your copy matches, run this from inside `data/QR-Restore-10K`. It should print `fadbac1312ba5aa5`:

```bash
cd train/clean && ls | sort | xargs sha256sum | sha256sum | cut -c1-16
# macOS without coreutils: replace both `sha256sum` with `shasum -a 256`
```

---

## Dataset at a glance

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
