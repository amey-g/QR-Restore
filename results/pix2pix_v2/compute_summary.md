| Stage | GPU | Minutes |
|---|---|---|
| generate dataset v2 | NVIDIA L4 | 0.4 |
| verify dataset v2 (pyzbar) | NVIDIA L4 | 0.2 |
| generate dataset v2 | NVIDIA L4 | 0.4 |
| verify dataset v2 (pyzbar) | NVIDIA L4 | 0.2 |
| train QR pix2pix | NVIDIA L4 | 112.1 |
| QR test inference | NVIDIA L4 | 1.5 |
| QR eval (pyzbar) | NVIDIA L4 | 0.1 |
| latency | NVIDIA L4 | 0.1 |
| classical baselines v2 | NVIDIA L4 | 0.5 |
| **Total (L4)** | | **116 min = 1.93 h** |

The dataset generation/verification stages appear twice because the notebook was restarted once before training.
