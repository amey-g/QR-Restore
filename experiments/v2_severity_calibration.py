"""
Experiment behind the v2 severity calibration (Nov 19).

Uses the final v2 pipeline from scripts/make_qr_dataset.py on *pilot* payloads (seed 4242, disjoint
from the dataset) and reports, per severity level, how often pyzbar decodes:
  input          the degraded image as-is
  wiener_oracle  Wiener deconvolution with the true blur kernel (+ Otsu), best of two balances
  wiener_blind   Wiener with Gaussian PSFs sigma = 1..5 (+ Otsu), success if any decodes
for several values of V2_OFFSET (the shift from severity s to internal strength L = s + offset).
The dataset uses V2_OFFSET = 1.5: no-restoration DSR falls from ~75% (s=1) to 0% (s=5) and even
oracle Wiener leaves about half the codes undecodable.

Run from the repo root:  python experiments/v2_severity_calibration.py [n_per_level] [offsets...]
                         e.g. python experiments/v2_severity_calibration.py 120 0 1.5 2.5   (~1 min/offset)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from multiprocessing import Pool
import numpy as np, pandas as pd
import make_qr_dataset as m
from eval_restoration import decodes_to, otsu, wiener_psf, gaussian_psf

GS = [gaussian_psf(s, int(2 * np.ceil(3 * s) + 1)) for s in (1, 2, 3, 4, 5)]


def one(args):
    i, p, s, offset = args
    m.V2_OFFSET = offset
    rng = np.random.default_rng([4242, i])
    params = m.sample_v2_params(rng, s)
    clean, _, _ = m.render_clean(p, 256, "M", 4)
    x = m.degrade_v2(clean, params, rng)
    k = m.make_kernel(params["kernel_type"], params["blur_param"], params["motion_angle"])
    return {"severity": s, "kernel_type": params["kernel_type"],
            "input": decodes_to(x, p),
            "wiener_oracle": any(decodes_to(otsu(wiener_psf(x, k, b)), p) for b in (0.003, 0.03)),
            "wiener_blind": any(decodes_to(otsu(wiener_psf(x, g, b)), p) for g in GS for b in (0.003, 0.03))}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    offsets = [float(o) for o in sys.argv[2:]] or [0.0, 1.5, 2.5]
    P = m.make_payloads(5 * n, 10, 40, 4242)
    for off in offsets:
        jobs = [(i, P[i], 1 + i % 5, off) for i in range(5 * n)]
        with Pool(os.cpu_count()) as pool:
            df = pd.DataFrame(pool.map(one, jobs, chunksize=8))
        cols = ["input", "wiener_oracle", "wiener_blind"]
        print(f"\n=== V2_OFFSET = {off}  ({n} images per severity)")
        print((100 * df.groupby("severity")[cols].mean()).round(1).to_string())
        print("overall:", (100 * df[cols].mean()).round(1).to_dict())
