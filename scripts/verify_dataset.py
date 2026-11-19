#!/usr/bin/env python3
"""
Sanity checks + decoding statistics for QR-Restore-10K.

Checks
  1. every clean image is strictly binary (only 0/255) and 256x256
  2. payloads are unique, so no payload leaks across train/val/test
  3. aligned images (if present) are exactly [blurred | clean]
  4. pyzbar decodes 100% of clean images to the exact payload   (harness sanity check)
  5. Decoding Success Rate of the *unrestored* blurred inputs     (no-restoration lower bound)
     overall, per split, per blur level (v1: kernel size k, v2: severity + blur type) and per QR version

Writes decode_report.json and adds clean_decodes / blurred_decodes columns to
metadata_with_decodes.csv. Requires libzbar (macOS: `brew install zbar`).

Usage:  python verify_dataset.py --root ../data/QR-Restore-10K
"""
import argparse
import json
import os
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from pyzbar.pyzbar import decode, ZBarSymbol


def decode_ok(path: str, payload: str) -> bool:
    """DSR criterion: pyzbar returns a QR symbol whose data equals the ground-truth payload."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    for r in decode(img, symbols=[ZBarSymbol.QRCODE]):
        if r.data.decode("utf-8", errors="replace") == payload:
            return True
    return False


ROOT = None


def _check(row):
    split, i, payload = row
    clean_p = os.path.join(ROOT, split, "clean", f"{i}.png")
    blur_p = os.path.join(ROOT, split, "blurred", f"{i}.png")
    c = cv2.imread(clean_p, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(blur_p, cv2.IMREAD_GRAYSCALE)
    binary = c.shape == (256, 256) and set(np.unique(c).tolist()) <= {0, 255}
    aligned_ok = None
    ap = os.path.join(ROOT, "aligned", split, f"{i}.png")
    if os.path.exists(ap):
        a = cv2.imread(ap, cv2.IMREAD_GRAYSCALE)
        aligned_ok = a.shape == (256, 512) and np.array_equal(a[:, :256], b) and np.array_equal(a[:, 256:], c)
    return binary, aligned_ok, decode_ok(clean_p, payload), decode_ok(blur_p, payload)


def _init(root):
    global ROOT
    ROOT = root
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.root, "metadata.csv"), dtype={"id": str, "payload": str},
                     keep_default_na=False)
    jobs = list(zip(df.split, df.id, df.payload))
    with Pool(a.workers, initializer=_init, initargs=(a.root,)) as pool:
        res = pool.map(_check, jobs, chunksize=64)
    df["clean_binary"], df["aligned_ok"], df["clean_decodes"], df["blurred_decodes"] = zip(*res)

    rep = {
        "n": len(df),
        "split_sizes": df.split.value_counts().to_dict(),
        "all_clean_binary_256": bool(df.clean_binary.all()),
        "payloads_unique": bool(df.payload.is_unique),
        "aligned_all_match": None if df.aligned_ok.isna().all() else bool(df.aligned_ok.all()),
        "clean_DSR": float(df.clean_decodes.mean()),
        "blurred_DSR": float(df.blurred_decodes.mean()),
        "blurred_DSR_by_split": df.groupby("split").blurred_decodes.mean().round(4).to_dict(),
    }
    # v1 is stratified by Gaussian kernel size k, v2 by severity level (and blur type)
    for col, key in (("kernel_size", "kernel"), ("severity", "severity"), ("kernel_type", "kernel_type")):
        if col in df:
            rep[f"blurred_DSR_by_{key}"] = df.groupby(col).blurred_decodes.mean().round(4).to_dict()
    rep["blurred_DSR_by_version"] = df.groupby("qr_version").blurred_decodes.mean().round(4).to_dict()
    for col, key in (("kernel_size", "kernel"), ("severity", "severity"), ("kernel_type", "kernel_type")):
        if col in df:
            rep[f"count_by_{key}"] = df[col].value_counts().sort_index().to_dict()
    rep["count_by_version"] = df.qr_version.value_counts().sort_index().to_dict()
    rep["module_px_by_version"] = df.groupby("qr_version").module_px.first().to_dict()
    rep = json.loads(json.dumps(rep, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    with open(os.path.join(a.root, "decode_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    df.drop(columns=["clean_binary", "aligned_ok"]).to_csv(
        os.path.join(a.root, "metadata_with_decodes.csv"), index=False)
    print(json.dumps(rep, indent=2))

    assert rep["all_clean_binary_256"], "non-binary or wrong-size clean image found"
    assert rep["payloads_unique"], "duplicate payloads -> split leakage"
    assert rep["aligned_all_match"] in (None, True), "aligned image mismatch"
    assert rep["clean_DSR"] == 1.0, "decoder failed on a clean image -> harness bug"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
