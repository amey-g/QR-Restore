# Pix2Pix on QR-Restore-10K-v2: results and analysis

**Run.** Colab, NVIDIA L4, Nov 19.
- **Data:** v2 test split, 1,000 images.
- **Training:** 25 epochs (15 constant LR + 10 linear decay), batch 1, flags as in the README. 1.87 GPU-hours on the L4.

**Data check.** The classical-baseline results computed on Colab are byte-identical to our local x86 run (`results/classical_v2/summary_all.json`). That confirms Colab generated exactly the team's v2 data.

**Files in this folder:**

| File | Contents |
|---|---|
| `qr_results_table_v2.md` | Main results table |
| `dsr_by_severity_and_blur_type_v2.png` | Main figure (below) |
| `qr_pix2pix_samples_v2.png` | One test example per severity |
| `qr_loss_curves_v2.png`, `loss_log.txt` | Training losses |
| `train_opt.txt` | Training options |
| `eval/qr_pix2pix_v2/` | Per-image scores and latency |
| `compute_summary.md` | GPU time per stage |

Classical per-image scores are in `../classical_v2/`.

![DSR by severity and blur type](dsr_by_severity_and_blur_type_v2.png)

## Main table (test split, 1,000 images)

| Method | PSNR | SSIM | DSR % | s=1 | s=2 | s=3 | s=4 | s=5 | ms/img |
|---|---|---|---|---|---|---|---|---|---|
| No restoration | 9.94 | 0.495 | 24.0 | 73.6 | 40.0 | 9.6 | 0.5 | 0.0 | – |
| Otsu threshold | 7.59 | 0.551 | 12.2 | 53.2 | 8.3 | 0.0 | 0.0 | 0.0 | – |
| Wiener, true kernel (oracle) | 11.15 | 0.375 | 51.9 | **100** | **85.0** | 56.8 | 18.9 | 7.0 | – |
| Wiener, blind (σ search + decoder check) | 10.07 | 0.398 | 42.3 | 79.6 | 67.8 | 46.7 | 17.9 | 6.1 | – |
| **Pix2Pix** | **39.07** | **0.847** | **58.1** | 89.5 | 82.8 | **69.3** | **36.8** | **19.1** | 2.7 (L4) |

## Findings

**1. Pix2Pix beats every classical method overall: 58.1% vs. 51.9% for oracle Wiener.** It does so *without* knowing the blur kernel, and it wins clearly at the hard levels: 2–3× the oracle's DSR at s = 4–5.

**2. But not at the easiest levels.** Oracle Wiener is better at s = 1 (100% vs. 89.5%) and slightly better at s = 2. All 52 Pix2Pix failures at s ≤ 2 are **motion blur**.

**3. Motion blur is Pix2Pix's main weakness.** DSR % by blur type:

| | Gaussian | Defocus disk | Motion |
|---|---|---|---|
| Pix2Pix | **83.1** | **62.2** | 25.8 |
| Wiener, true kernel | 64.3 | 51.2 | **38.9** |
| Wiener, blind | 70.0 | 44.9 | 8.6 |
| No restoration | 39.7 | 25.6 | 4.8 |

By blur type and severity (Pix2Pix / oracle Wiener, DSR %):

| | s=1 | s=2 | s=3 | s=4 | s=5 |
|---|---|---|---|---|---|
| Gaussian | 100 / 100 | 100 / 100 | 100 / 83 | 83 / 39 | 41 / 9 |
| Defocus disk | 100 / 100 | 100 / 89 | 85 / 59 | 26 / 12 | 13 / 10 |
| Motion | 69 / 100 | 46 / 63 | 14 / 24 | 0 / 5 | 0 / 1 |

Pix2Pix is essentially perfect on Gaussian and defocus blur up to s = 2–3. Motion blur has a random direction and a long, thin kernel, and that is where it falls behind an oracle that knows the kernel.

**4. Failures are all-or-nothing.** Median PSNR is 67.7 dB on decoded images vs. 14.2 dB on failures (SSIM 1.00 vs. 0.67). Otsu binarization doesn't change DSR (58.1% either way), because the outputs are already binary.

The failure mode can be seen in `qr_pix2pix_samples_v2.png`. Pix2Pix outputs a **crisp, plausible QR code with correct finder patterns but wrong data modules**: it hallucinates a valid-looking code rather than showing its uncertainty. Motion-blur outputs also show a faint periodic dot grid in the quiet zone, a typical artifact of the transposed-convolution decoder.

**5. It never makes things worse.** Of the 240 test images that already decode without restoration, Pix2Pix breaks **none**.

**6. Pix2Pix and Wiener fail on different images.**

| | Wiener ✓ | Wiener ✗ |
|---|---|---|
| **Pix2Pix ✓** | 442 | 139 |
| **Pix2Pix ✗** | 77 | 342 |

"Either one decodes" would give 65.8%.

**7. Smaller modules and lower capture resolution are harder.**
- By QR version: v1 82.8%, v2 63.9%, v3 45.7% (module sizes 8 / 7 / 6 px).
- By downsampling factor: ≤1.5× 71.9%, 1.5–2× 62.9%, 2–2.5× 48.5%, >2.5× 20.3%.

**8. Training curves.** With batch 1, each logged loss is a single image, so the curves are spiky. L1 is ≈0 on easy images and 10–25 on hard ones. On hard images the generator's adversarial loss spikes to 10–14 while D_real/D_fake stay near 0: the discriminator confidently spots those fakes. A validation-set curve would be smoother for the report.

**9. Latency.** 2.73 ms/image on an L4 (batch 1, 54.4M-parameter U-Net). That's about the same as on the A100 for v1 (2.66 ms), because batch-1 inference is dominated by per-layer overhead, not GPU throughput.

## What this means for the DDPM comparison

- **The headroom is in motion blur and at s ≥ 4.** Pix2Pix ≤ 37%, classical ≤ 19%. Report the DDPM per severity × blur type, not just overall.
- **Pix2Pix hallucinates confidently when the input is ambiguous.** This is exactly the situation the proposal's hypothesis is about: iterative denoising may handle ambiguity better.
- **A sampling model can try several restorations and keep one that decodes** (best-of-N with the decoder as a checker, like the blind Wiener baseline). Its DSR with 1 sample vs. N samples is a natural extra experiment. The pix2pix generator keeps dropout on at test time, so it could be evaluated the same way for a fair comparison.
