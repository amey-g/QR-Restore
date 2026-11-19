"""
Experiment behind the v1 blur-strength decision (Nov 18).

The proposal's spec (Gaussian kernel k = 5..15 with OpenCV's default sigma <= 2.6 px) left
100% of blurred inputs decodable by pyzbar. This sweeps a fixed blur sigma (full-support
kernel) at two noise levels and reports the pyzbar decode rate of the *unrestored* input,
overall and per QR version (module size 8 / 7 / 6 px). Used to pick sigma = k/3.

Run from the repo root:  python experiments/v1_blur_calibration.py   (~2 min, needs pyzbar)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import numpy as np
from make_qr_dataset import make_payloads, render_clean, degrade
from pyzbar.pyzbar import decode, ZBarSymbol

P = make_payloads(300, 10, 40, 999)                      # pilot payloads (not the dataset's)
rng = np.random.default_rng(0)
clean = [(p,) + render_clean(p, 256, "M", 4) for p in P]
for noise in (0.02, 0.05):
    for s in (2.6, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0):
        ok = {1: [], 2: [], 3: []}
        for p, c, v, b in clean:
            k = int(2 * np.ceil(3 * s) + 1)
            x = degrade(c, k, s, noise, rng)
            ok[v].append(any(r.data.decode() == p for r in decode(x, symbols=[ZBarSymbol.QRCODE])))
        allv = [o for l in ok.values() for o in l]
        print(f"noise={noise} sigma={s}: input DSR={np.mean(allv):.2f}  "
              f"v1={np.mean(ok[1]):.2f} v2={np.mean(ok[2]):.2f} v3={np.mean(ok[3]):.2f}", flush=True)
