# Experiments

Small pilot scripts behind the design decisions in [`docs/project_log.md`](../docs/project_log.md). They use **pilot payloads that are disjoint from the dataset**, so they never touch test data.

Run them from the repo root. They need the `requirements.txt` packages and zbar.

| Script | Decision it supports | Log section | Runtime |
|---|---|---|---|
| `v1_blur_calibration.py` | v1 blur strength: σ = k/3 instead of the proposal's OpenCV default σ | §1 | ~1 min |
| `v2_severity_calibration.py [n] [offsets…]` | v2 severity offset of 1.5 | §6 | ~15 s per offset (n = 120) |
| `v2_platform_check.py` | Why v2 differs slightly on Apple silicon; train and evaluate on x86 | §8 | seconds |

These are exploratory tools. The datasets themselves come only from `scripts/make_qr_dataset.py`.
