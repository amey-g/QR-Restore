#!/usr/bin/env python3
"""
QR-Restore-10K: paired (clean, degraded) QR code dataset generator.

Forward corruption operator (proposal, Sec. 2):
    x = (y * k_g) + n,   k_g = isotropic Gaussian defocus kernel,  n ~ N(0, s^2 I)

Calibration note: the proposal's literal spec (k x k kernel, k in {5..15}, OpenCV's
default sigma <= 2.6 px) left 100% of blurred inputs decodable by pyzbar in a pilot,
so DSR could not measure restoration. The default here keeps k in {5,7,...,15} as
the severity level but uses sigma = k/3 (1.67-5.0 px) with an untruncated kernel,
which spans "always decodable" (k<=7) to "never decodable" (k=15) without restoration.
Use --sigma-rule opencv to reproduce the original spec.

v2 (--degradation v2, "QR-Restore-10K-v2"): v1 turned out to be solved by Wiener deconvolution
(96.9% DSR) and by Pix2Pix (100%), so v2 simulates a phone capture instead. Each image gets a
severity s in {1..5} and: lower contrast + linear shading, a blur of random unknown type
(lens-defocus disk, camera-shake motion at a random angle, or Gaussian), lower capture resolution
(down to 256/3.3 px, then resized back), signal-dependent sensor noise, and JPEG (quality down to
20). Targets stay clean, binary and pixel-aligned (no geometric warps). Every parameter is stored
in metadata.csv, and make_kernel() rebuilds the exact blur kernel from it.

Everything is seeded, and each sample uses its own RNG stream derived from
(seed, index), so the output is identical no matter how many worker processes
are used or which order samples are generated in.

Output layout (under --out):
    {train,val,test}/clean/NNNNNN.png     binary ground truth y (0/255, uint8)
    {train,val,test}/blurred/NNNNNN.png   degraded observation x (uint8)
    aligned/{train,val,test}/NNNNNN.png   [blurred | clean] side-by-side, 512x256,
                                          the format pytorch-CycleGAN-and-pix2pix
                                          expects for --dataset_mode aligned (AtoB)
    metadata.csv                          one row per sample, all generation params
    config.json                           the exact arguments used

Usage:
    python make_qr_dataset.py --out ../data/QR-Restore-10K
    python make_qr_dataset.py --out /tmp/pilot --n-train 200 --n-val 0 --n-test 0 --no-aligned
"""
import argparse
import csv
import json
import os
import string
from multiprocessing import Pool

import cv2
import numpy as np
import qrcode
from qrcode.constants import ERROR_CORRECT_L, ERROR_CORRECT_M, ERROR_CORRECT_Q, ERROR_CORRECT_H

ECC = {"L": ERROR_CORRECT_L, "M": ERROR_CORRECT_M, "Q": ERROR_CORRECT_Q, "H": ERROR_CORRECT_H}
ALPHABET = np.array(list(string.ascii_letters + string.digits))  # 62 symbols


def opencv_default_sigma(k: int) -> float:
    """Sigma OpenCV derives from kernel size when sigma=0 (cv2.getGaussianKernel docs)."""
    return 0.3 * ((k - 1) * 0.5 - 1) + 0.8


# --------------------------------------------------------------------------- payloads
def make_payloads(n: int, min_len: int, max_len: int, seed: int) -> list:
    """n unique random alphanumeric strings, drawn from a single seeded stream."""
    rng = np.random.default_rng([seed, 0xC0DE])
    seen, out = set(), []
    while len(out) < n:
        L = int(rng.integers(min_len, max_len + 1))
        s = "".join(rng.choice(ALPHABET, size=L))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


# --------------------------------------------------------------------------- rendering
def render_clean(payload: str, size: int, ecc: str, border: int):
    """Render a strictly binary QR image of size x size.

    Modules are drawn at an integer pixel pitch (no interpolation), then the
    symbol is centred on a white canvas, so every pixel is exactly 0 or 255.
    """
    qr = qrcode.QRCode(version=None, error_correction=ECC[ecc], box_size=1, border=border)
    qr.add_data(payload)
    qr.make(fit=True)
    m = np.array(qr.get_matrix(), dtype=bool)  # True = dark module; includes quiet zone
    n_mod = m.shape[0]
    box = size // n_mod
    if box < 1:
        raise ValueError(f"QR with {n_mod} modules does not fit in {size}px")
    sym = np.where(np.kron(m, np.ones((box, box), dtype=bool)), 0, 255).astype(np.uint8)
    canvas = np.full((size, size), 255, dtype=np.uint8)
    off = (size - sym.shape[0]) // 2
    canvas[off:off + sym.shape[0], off:off + sym.shape[1]] = sym
    return canvas, qr.version, box


# --------------------------------------------------------------------------- degradation
def degrade(clean: np.ndarray, k: int, sigma: float, noise_std: float, rng) -> np.ndarray:
    y = clean.astype(np.float32) / 255.0
    x = cv2.GaussianBlur(y, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    x = x + rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)
    x = np.clip(x, 0.0, 1.0)
    return np.round(x * 255.0).astype(np.uint8)


# --------------------------------------------------------------------------- v2: camera capture
# Severity s in {1..5} maps to an internal strength L = s + V2_OFFSET. The offset was calibrated
# on a 600-image pilot so that, with no restoration, decode rate falls from ~80% (s=1) to 0% (s=5)
# and Wiener deconvolution (even with the true kernel) leaves roughly half the codes undecodable.
V2_OFFSET = 1.5
KERNEL_TYPES = ("gauss", "disk", "motion")


def make_kernel(kind: str, param: float, angle: float = 0.0) -> np.ndarray:
    """Normalised blur kernel, fully determined by (kind, param, angle) so eval can rebuild it.

    gauss : param = sigma (px), support +-3 sigma
    disk  : param = radius (px), anti-aliased pillbox (lens defocus)
    motion: param = length (px), angle in radians (camera shake, linear path)
    """
    if kind == "gauss":
        n = int(2 * np.ceil(3 * param) + 1)
        g = cv2.getGaussianKernel(n, param).astype(np.float64)
        k = g @ g.T
    elif kind == "disk":
        n = int(2 * np.ceil(param) + 3)
        yy, xx = np.mgrid[:n, :n] - n // 2
        k = np.clip(param + 0.5 - np.sqrt(xx ** 2 + yy ** 2), 0, 1)
    elif kind == "motion":
        n = int(np.ceil(param)) | 1
        k = np.zeros((n, n))
        c = n // 2
        for t in np.linspace(-param / 2, param / 2, 4 * n):  # bilinear splat along the path
            x, y = c + t * np.cos(angle), c + t * np.sin(angle)
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            fx, fy = x - x0, y - y0
            for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                if 0 <= x0 + dx < n and 0 <= y0 + dy < n:
                    k[y0 + dy, x0 + dx] += w
    else:
        raise ValueError(kind)
    return (k / k.sum()).astype(np.float32)


def sample_v2_params(rng, severity: int) -> dict:
    L = severity + V2_OFFSET
    kind = KERNEL_TYPES[int(rng.integers(3))]
    if kind == "gauss":
        param = 0.8 + 0.6 * L + rng.uniform(-0.3, 0.3)
    elif kind == "disk":
        param = 1.0 + 1.2 * L + rng.uniform(-0.5, 0.5)
    else:
        param = 3.0 + 4.0 * L + rng.uniform(-2.0, 2.0)
    return {
        "severity": severity,
        "kernel_type": kind,
        "blur_param": float(param),                      # sigma / radius / length in px
        "motion_angle": float(rng.uniform(0, np.pi)) if kind == "motion" else 0.0,
        "contrast_lo": float(rng.uniform(0, min(0.08 * L, 0.3))),        # black level
        "contrast_hi": float(rng.uniform(max(1 - 0.08 * L, 0.7), 1.0)),  # white level
        "shading_amp": float(min(0.12 * L, 0.5)),        # linear illumination gradient
        "shading_angle": float(rng.uniform(0, 2 * np.pi)),
        "downsample": float(rng.uniform(1.0, 1.0 + 0.35 * L)),  # capture resolution = 256 / this
        "noise_std": float(rng.uniform(0.005, 0.01 + 0.008 * L)),
        "jpeg_quality": int(rng.integers(max(20, round(92 - 13 * L)), max(25, round(97 - 13 * L)))),
    }


def degrade_v2(clean: np.ndarray, p: dict, rng) -> np.ndarray:
    """illumination -> optics (blur) -> sensor (low res + noise) -> JPEG -> resize back to model size."""
    H = clean.shape[0]
    y = clean.astype(np.float32) / 255.0
    y = p["contrast_lo"] + (p["contrast_hi"] - p["contrast_lo"]) * y
    yy, xx = np.mgrid[:H, :H].astype(np.float32) / H - 0.5
    y = y * (1 + p["shading_amp"] * (np.cos(p["shading_angle"]) * xx + np.sin(p["shading_angle"]) * yy))
    k = make_kernel(p["kernel_type"], p["blur_param"], p["motion_angle"])
    y = cv2.filter2D(y, -1, k, borderType=cv2.BORDER_REPLICATE)
    h = int(round(H / p["downsample"]))
    y = cv2.resize(y, (h, h), interpolation=cv2.INTER_AREA)
    s = p["noise_std"]  # Poisson-Gaussian approximation: read noise + signal-dependent shot noise
    y = y + rng.normal(0.0, 1.0, size=y.shape).astype(np.float32) * np.sqrt(s ** 2 + 0.01 * s * np.clip(y, 0, 1))
    y8 = np.round(np.clip(y, 0, 1) * 255).astype(np.uint8)
    y8 = cv2.imdecode(cv2.imencode(".jpg", y8, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg_quality"]])[1], cv2.IMREAD_GRAYSCALE)
    return cv2.resize(y8, (H, H), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- worker
_ARGS = None


def _init(args):
    global _ARGS
    _ARGS = args
    cv2.setNumThreads(1)


def _work(job):
    idx, split, payload = job
    a = _ARGS
    rng = np.random.default_rng([a.seed, idx])  # per-sample stream -> order independent
    if a.degradation == "v2":
        return _work_v2(idx, split, payload, rng)
    k = int(rng.choice(np.arange(a.k_min, a.k_max + 1, 2)))  # blur severity level
    if a.sigma_rule == "k/3":
        # sigma = k/3, applied with a full-support kernel (+-3 sigma) so the blur is a
        # true, untruncated Gaussian. k is then a severity label, kernel_px the actual size.
        sigma = k / 3.0
        kernel_px = int(2 * np.ceil(3 * sigma) + 1)
    else:  # "opencv": literal k x k kernel with OpenCV's default sigma (the original proposal spec)
        sigma = opencv_default_sigma(k)
        kernel_px = k
    noise_std = float(rng.uniform(a.noise_min, a.noise_max))

    clean, version, box = render_clean(payload, a.size, a.ecc, a.border)
    blurred = degrade(clean, kernel_px, sigma, noise_std, rng)

    name = f"{idx:06d}.png"
    cv2.imwrite(os.path.join(a.out, split, "clean", name), clean)
    cv2.imwrite(os.path.join(a.out, split, "blurred", name), blurred)
    if a.aligned:
        cv2.imwrite(os.path.join(a.out, "aligned", split, name), np.hstack([blurred, clean]))

    return {
        "id": f"{idx:06d}", "split": split, "payload": payload, "payload_len": len(payload),
        "qr_version": version, "ecc": a.ecc, "module_px": box,
        "kernel_size": k, "blur_sigma": round(sigma, 4), "kernel_px": kernel_px,
        "noise_std": round(noise_std, 5),
    }


def _save(split, idx, clean, blurred):
    a = _ARGS
    name = f"{idx:06d}.png"
    cv2.imwrite(os.path.join(a.out, split, "clean", name), clean)
    cv2.imwrite(os.path.join(a.out, split, "blurred", name), blurred)
    if a.aligned:
        cv2.imwrite(os.path.join(a.out, "aligned", split, name), np.hstack([blurred, clean]))


def _work_v2(idx, split, payload, rng):
    a = _ARGS
    severity = int(rng.integers(1, 6))
    p = sample_v2_params(rng, severity)
    clean, version, box = render_clean(payload, a.size, a.ecc, a.border)
    _save(split, idx, clean, degrade_v2(clean, p, rng))
    row = {"id": f"{idx:06d}", "split": split, "payload": payload, "payload_len": len(payload),
           "qr_version": version, "ecc": a.ecc, "module_px": box, "degradation": "v2"}
    row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in p.items()})
    return row


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=10423)
    p.add_argument("--min-len", type=int, default=10, help="payload length range (chars)")
    p.add_argument("--max-len", type=int, default=40)
    p.add_argument("--ecc", choices=list(ECC), default="M")
    p.add_argument("--border", type=int, default=4, help="quiet zone in modules (spec minimum = 4)")
    p.add_argument("--degradation", choices=["v1", "v2"], default="v1",
                   help="v1: Gaussian blur + mild noise (QR-Restore-10K). v2: camera capture -- random "
                        "disk/motion/Gaussian blur, shading, low-res capture, shot noise, JPEG; 5 severity levels")
    p.add_argument("--k-min", type=int, default=5, help="blur severity levels k (odd), sampled uniformly")
    p.add_argument("--k-max", type=int, default=15)
    p.add_argument("--sigma-rule", choices=["k/3", "opencv"], default="k/3",
                   help="k/3: sigma=k/3 with full (+-3 sigma) kernel [default, calibrated]; "
                        "opencv: literal k x k kernel with OpenCV default sigma (proposal spec, "
                        "too mild: 100%% of blurred inputs still decode)")
    p.add_argument("--noise-min", type=float, default=0.01, help="noise std range, [0,1] intensity units")
    p.add_argument("--noise-max", type=float, default=0.03)
    p.add_argument("--no-aligned", dest="aligned", action="store_false")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args()
    assert args.k_min % 2 == 1 and args.k_max % 2 == 1, "kernel sizes must be odd"

    n_total = args.n_train + args.n_val + args.n_test
    payloads = make_payloads(n_total, args.min_len, args.max_len, args.seed)
    splits = ["train"] * args.n_train + ["val"] * args.n_val + ["test"] * args.n_test

    for s, n in (("train", args.n_train), ("val", args.n_val), ("test", args.n_test)):
        if n == 0:
            continue
        for sub in ("clean", "blurred"):
            os.makedirs(os.path.join(args.out, s, sub), exist_ok=True)
        if args.aligned:
            os.makedirs(os.path.join(args.out, "aligned", s), exist_ok=True)

    jobs = list(zip(range(n_total), splits, payloads))
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        rows = pool.map(_work, jobs, chunksize=64)

    with open(os.path.join(args.out, "metadata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    cfg = dict(vars(args))
    cfg.update(opencv=cv2.__version__, numpy=np.__version__)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"wrote {n_total} pairs to {args.out}")


if __name__ == "__main__":
    main()
