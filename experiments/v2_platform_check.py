"""
Why v2 is bit-identical on x86 but not on Apple-silicon (Nov 19).

Prints a short hash after every stage of the v2 pipeline for one sample. Run it on two machines and
compare: on x86 (Linux container) vs arm64 (Mac) the float32 blur (cv2.filter2D), the INTER_AREA
downsample and the final INTER_LINEAR upsample differ (SIMD rounding), while the RNG streams,
blur kernels and JPEG codec are identical. Net effect on the dataset: ~15-20% of pixels differ by
1-2 grey levels. We therefore train and evaluate on x86 only.

Run from the repo root:  python experiments/v2_platform_check.py
"""
import os, sys, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import numpy as np, cv2
import make_qr_dataset as m

h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:10]
rng = np.random.default_rng([10423, 9000])
p = m.sample_v2_params(rng, int(rng.integers(1, 6)))
clean, _, _ = m.render_clean("HelloQR123", 256, "M", 4)
H = 256
y = clean.astype(np.float32) / 255.0
y = p["contrast_lo"] + (p["contrast_hi"] - p["contrast_lo"]) * y;                       print("contrast   ", h(y))
yy, xx = np.mgrid[:H, :H].astype(np.float32) / H - 0.5
y = y * (1 + p["shading_amp"] * (np.cos(p["shading_angle"]) * xx + np.sin(p["shading_angle"]) * yy)); print("shading    ", h(y))
k = m.make_kernel(p["kernel_type"], p["blur_param"], p["motion_angle"]);                  print("kernel     ", h(k), p["kernel_type"])
y = cv2.filter2D(y, -1, k, borderType=cv2.BORDER_REPLICATE);                             print("filter2D   ", h(y))
hh = int(round(H / p["downsample"])); y = cv2.resize(y, (hh, hh), interpolation=cv2.INTER_AREA); print("resize_area", h(y))
n = rng.normal(0.0, 1.0, size=y.shape).astype(np.float32);                              print("noise      ", h(n))
s = p["noise_std"]; y = y + n * np.sqrt(s ** 2 + 0.01 * s * np.clip(y, 0, 1))
y8 = np.round(np.clip(y, 0, 1) * 255).astype(np.uint8);                                 print("uint8      ", h(y8))
j = cv2.imdecode(cv2.imencode(".jpg", y8, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg_quality"]])[1], cv2.IMREAD_GRAYSCALE); print("jpeg       ", h(j))
print("resize_lin ", h(cv2.resize(j, (H, H), interpolation=cv2.INTER_LINEAR)))
