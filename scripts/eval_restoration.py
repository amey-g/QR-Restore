#!/usr/bin/env python3
"""
Evaluation for QR-Restore experiments.

Subcommands
  qr         score restored test images: DSR (primary), PSNR, SSIM, per blur level k and QR version
  classical  non-learned baselines on the same split: no restoration, Otsu threshold,
             Wiener with the true blur kernel, blind Wiener (Gaussian sigma search + decoder check)
  facades    L1 / PSNR / SSIM of pix2pix outputs vs ground truth (CMP Facades replication)
  latency    ms/image of a pix2pix generator forward pass (batch 1, CUDA-synchronised)

DSR = fraction of test images from which pyzbar decodes exactly the ground-truth payload.
We report it on the raw model output ("DSR") and after Otsu binarisation ("DSR_bin").

Examples
  python eval_restoration.py qr --pred-dir results/qr_pix2pix/test_latest/images \
      --data data/QR-Restore-10K --method pix2pix --out results/qr_pix2pix_eval
  python eval_restoration.py classical --data data/QR-Restore-10K --out results/classical
  python eval_restoration.py facades --pred-dir results/facades_pix2pix/test_latest/images --out results/facades_ours
  python eval_restoration.py latency --p2p-repo pytorch-CycleGAN-and-pix2pix \
      --ckpt checkpoints/qr_pix2pix/latest_net_G.pth --nc 1
"""
import argparse
import warnings
import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

warnings.filterwarnings("ignore", message="divide by zero")

try:
    from pyzbar.pyzbar import decode, ZBarSymbol
except ImportError:  # only the qr / classical subcommands need it
    decode = None


# ----------------------------------------------------------------------------- helpers
def decodes_to(img_u8: np.ndarray, payload: str) -> bool:
    for r in decode(img_u8, symbols=[ZBarSymbol.QRCODE]):
        if r.data.decode("utf-8", errors="replace") == payload:
            return True
    return False


def otsu(img_u8: np.ndarray) -> np.ndarray:
    return cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def score(pred_u8: np.ndarray, clean_u8: np.ndarray, payload: str) -> dict:
    return {
        "psnr": peak_signal_noise_ratio(clean_u8, pred_u8, data_range=255),
        "ssim": structural_similarity(clean_u8, pred_u8, data_range=255),
        "dsr": decodes_to(pred_u8, payload),
        "dsr_bin": decodes_to(otsu(pred_u8), payload),
    }


def level_column(df: pd.DataFrame) -> tuple:
    """(column, short label) of the difficulty level: v1 = Gaussian kernel size k, v2 = severity s."""
    return ("severity", "s") if "severity" in df else ("kernel_size", "k")


def summarize(df: pd.DataFrame, method: str) -> dict:
    def agg(g):
        return {"n": int(len(g)), "DSR": round(100 * g.dsr.mean(), 2), "DSR_bin": round(100 * g.dsr_bin.mean(), 2),
                "PSNR": round(float(np.mean(np.minimum(g.psnr, 100))), 3), "SSIM": round(float(g.ssim.mean()), 4)}
    col, label = level_column(df)
    s = {
        "method": method,
        "level_column": col,
        "level_label": label,
        "overall": agg(df),
        "by_level": {int(k): agg(g) for k, g in df.groupby(col)},
        "by_version": {int(v): agg(g) for v, g in df.groupby("qr_version")},
    }
    if col == "kernel_size":
        s["by_kernel"] = s["by_level"]  # name used by the v1 results
    if "kernel_type" in df:
        s["by_kernel_type"] = {str(k): agg(g) for k, g in df.groupby("kernel_type")}
    return s


def markdown_row(s: dict) -> str:
    ks = sorted(s["by_level"])
    per_k = " | ".join(f"{s['by_level'][k]['DSR']:.1f}" for k in ks)
    o = s["overall"]
    return f"| {s['method']} | {o['PSNR']:.2f} | {o['SSIM']:.4f} | {o['DSR']:.1f} | {o['DSR_bin']:.1f} | {per_k} |"


def markdown_header(ks, label="k") -> str:
    cols = " | ".join(f"DSR {label}={k}" for k in ks)
    return (f"| Method | PSNR | SSIM | DSR % | DSR_bin % | {cols} |\n"
            f"|---|---|---|---|---|{'---|' * len(ks)}")


def load_meta(data_root: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(data_root, "metadata.csv"), dtype={"id": str, "payload": str},
                     keep_default_na=False)
    return df[df.split == split].reset_index(drop=True)


def write_outputs(per_image: pd.DataFrame, summary: dict, out: str):
    os.makedirs(out, exist_ok=True)
    per_image.to_csv(os.path.join(out, "per_image.csv"), index=False)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


# ----------------------------------------------------------------------------- qr
_G = {}


def _init(g):
    _G.update(g)
    cv2.setNumThreads(1)


def _qr_one(row):
    r = dict(row)
    clean = cv2.imread(os.path.join(_G["data"], _G["split"], "clean", f"{r['id']}.png"), cv2.IMREAD_GRAYSCALE)
    pred_path = os.path.join(_G["pred_dir"], _G["pattern"].format(id=r["id"]))
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)  # pix2pix saves 3-channel copies of 1-channel output
    if pred is None:
        raise FileNotFoundError(pred_path)
    if pred.shape != clean.shape:
        pred = cv2.resize(pred, clean.shape[::-1], interpolation=cv2.INTER_AREA)
    r.update(score(pred, clean, r["payload"]))
    return r


def cmd_qr(a):
    meta = load_meta(a.data, a.split)
    if a.limit:
        meta = meta.head(a.limit)
    g = dict(data=a.data, split=a.split, pred_dir=a.pred_dir, pattern=a.pattern)
    with Pool(a.workers, initializer=_init, initargs=(g,)) as p:
        rows = p.map(_qr_one, meta.to_dict("records"), chunksize=32)
    df = pd.DataFrame(rows)
    s = summarize(df, a.method)
    write_outputs(df, s, a.out)
    print(markdown_header(sorted(s["by_level"]), s["level_label"]))
    print(markdown_row(s))


# ----------------------------------------------------------------------------- classical
def gaussian_psf(sigma: float, size: int) -> np.ndarray:
    g = cv2.getGaussianKernel(size, sigma)
    return (g @ g.T).astype(np.float64)


def wiener_psf(blur_u8, psf, balance):
    from skimage.restoration import wiener
    x = blur_u8.astype(np.float64) / 255.0
    y = wiener(x, psf.astype(np.float64), balance=balance, clip=False)
    return np.round(np.clip(y, 0, 1) * 255).astype(np.uint8)


def wiener_restore(blur_u8, sigma, kernel_px, balance):
    return wiener_psf(blur_u8, gaussian_psf(sigma, kernel_px), balance)


def true_psf(r: dict) -> np.ndarray:
    """The exact blur kernel used to make this sample (rebuilt from metadata)."""
    if r.get("degradation") == "v2":
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from make_qr_dataset import make_kernel
        return make_kernel(r["kernel_type"], float(r["blur_param"]), float(r["motion_angle"]))
    return gaussian_psf(r["blur_sigma"], r["kernel_px"])


BLIND_SIGMAS = (1, 2, 3, 4, 5)


def blind_wiener(blur_u8, payload, balance):
    """No kernel knowledge: try Gaussian PSFs of several widths and keep the first output that decodes
    (raw or Otsu-binarised). Uses the decoder as a checker, so it is a strong, optimistic baseline."""
    outs = []
    for s in BLIND_SIGMAS:
        w = wiener_restore(blur_u8, s, int(2 * np.ceil(3 * s) + 1), balance)
        if decodes_to(w, payload):
            return w
        if decodes_to(otsu(w), payload):
            return otsu(w)
        outs.append(w)
    return outs[len(outs) // 2]


def _classical_one(row):
    r = dict(row)
    root, split = _G["data"], _G["split"]
    clean = cv2.imread(os.path.join(root, split, "clean", f"{r['id']}.png"), cv2.IMREAD_GRAYSCALE)
    blur = cv2.imread(os.path.join(root, split, "blurred", f"{r['id']}.png"), cv2.IMREAD_GRAYSCALE)
    out = {}
    if _G.get("only_wiener") is None:
        out["no_restoration"] = score(blur, clean, r["payload"])
        out["otsu"] = score(otsu(blur), clean, r["payload"])
    psf = true_psf(r)
    for b in _G["balances"]:
        out[f"wiener_b{b}"] = score(wiener_psf(blur, psf, b), clean, r["payload"])
    if _G.get("only_wiener") is None:
        out["blind_wiener"] = score(blind_wiener(blur, r["payload"], _G["balances"][0]), clean, r["payload"])
    return r, out


def _run_classical(meta, data, split, balances, workers, only_wiener=None):
    g = dict(data=data, split=split, balances=balances, only_wiener=only_wiener)
    with Pool(workers, initializer=_init, initargs=(g,)) as p:
        res = p.map(_classical_one, meta.to_dict("records"), chunksize=16)
    per_method = {}
    for r, out in res:
        for m, sc in out.items():
            per_method.setdefault(m, []).append({**r, **sc})
    return {m: pd.DataFrame(rows) for m, rows in per_method.items()}


def cmd_classical(a):
    balances = [float(b) for b in a.balances.split(",")]
    # 1) tune the Wiener balance on the validation split (by DSR_bin, tie-break PSNR)
    val = load_meta(a.data, "val")
    if a.limit:
        val = val.head(a.limit)
    tuned = _run_classical(val, a.data, "val", balances, a.workers, only_wiener=True)
    best = max(balances, key=lambda b: (tuned[f"wiener_b{b}"].dsr_bin.mean(), tuned[f"wiener_b{b}"].psnr.mean()))
    print("val DSR_bin by Wiener balance:",
          {b: round(100 * tuned[f'wiener_b{b}'].dsr_bin.mean(), 1) for b in balances}, "-> best", best)
    # 2) evaluate everything on the requested split
    meta = load_meta(a.data, a.split)
    if a.limit:
        meta = meta.head(a.limit)
    res = _run_classical(meta, a.data, a.split, [best], a.workers)
    names = {"no_restoration": "No restoration (blurred input)", "otsu": "Otsu threshold",
             f"wiener_b{best}": f"Wiener, true kernel (balance={best})",
             "blind_wiener": "Wiener, blind (sigma search + decoder check)"}
    summaries = []
    for key, label in names.items():
        s = summarize(res[key], label)
        summaries.append(s)
        write_outputs(res[key], s, os.path.join(a.out, key if key == "blind_wiener" else key.split("_b")[0]))
    with open(os.path.join(a.out, "summary_all.json"), "w") as f:
        json.dump({"wiener_balance_tuned_on_val": best, "rows": summaries}, f, indent=2)
    print(markdown_header(sorted(summaries[0]["by_level"]), summaries[0]["level_label"]))
    for s in summaries:
        print(markdown_row(s))


# ----------------------------------------------------------------------------- facades
def cmd_facades(a):
    fakes = sorted(glob.glob(os.path.join(a.pred_dir, "*_fake_B.png")))
    assert fakes, f"no *_fake_B.png in {a.pred_dir}"
    rows = []
    for fp in fakes:
        rp = fp.replace("_fake_B.png", "_real_B.png")
        f = cv2.imread(fp)[:, :, ::-1].astype(np.float64)
        r = cv2.imread(rp)[:, :, ::-1].astype(np.float64)
        rows.append({
            "image": os.path.basename(fp).replace("_fake_B.png", ""),
            "L1": np.abs(f - r).mean() / 255.0,                  # mean |G(x)-y| on a [0,1] scale
            "L1_pm1": 2 * np.abs(f - r).mean() / 255.0,          # same on pix2pix's [-1,1] training scale
            "PSNR": peak_signal_noise_ratio(r, f, data_range=255),
            "SSIM": structural_similarity(r, f, data_range=255, channel_axis=2),
        })
    df = pd.DataFrame(rows)
    s = {"pred_dir": a.pred_dir, "n": len(df), **{k: round(float(df[k].mean()), 4) for k in ["L1", "L1_pm1", "PSNR", "SSIM"]}}
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "per_image.csv"), index=False)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    print(json.dumps(s, indent=2))


# ----------------------------------------------------------------------------- latency
def cmd_latency(a):
    import sys
    import time
    import torch
    sys.path.insert(0, a.p2p_repo)
    from models import networks
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = networks.define_G(a.nc, a.nc, 64, "unet_256", norm="batch", use_dropout=True)
    sd = torch.load(a.ckpt, map_location="cpu")
    if hasattr(sd, "_metadata"):
        del sd._metadata
    net.load_state_dict(sd)
    net.to(dev)
    if a.eval_mode:
        net.eval()
    x = torch.randn(1, a.nc, 256, 256, device=dev)
    times = []
    with torch.no_grad():
        for i in range(a.warmup + a.n):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            net(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            if i >= a.warmup:
                times.append(1000 * (time.perf_counter() - t))
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    s = {"device": name, "ms_per_image_mean": round(float(np.mean(times)), 3),
         "ms_per_image_median": round(float(np.median(times)), 3), "n": a.n,
         "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2)}
    print(json.dumps(s, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(s, f, indent=2)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("qr")
    q.add_argument("--pred-dir", required=True, help="folder with restored images")
    q.add_argument("--pattern", default="{id}_fake_B.png", help="file name pattern of predictions")
    q.add_argument("--data", required=True)
    q.add_argument("--split", default="test")
    q.add_argument("--method", default="model")
    q.add_argument("--out", required=True)

    c = sub.add_parser("classical")
    c.add_argument("--data", required=True)
    c.add_argument("--split", default="test")
    c.add_argument("--balances", default="0.001,0.003,0.01,0.03,0.1")
    c.add_argument("--out", required=True)

    for sp in (q, c):
        sp.add_argument("--workers", type=int, default=os.cpu_count())
        sp.add_argument("--limit", type=int, default=0, help="debug: only the first N images")

    f = sub.add_parser("facades")
    f.add_argument("--pred-dir", required=True)
    f.add_argument("--out", required=True)

    l = sub.add_parser("latency")
    l.add_argument("--p2p-repo", required=True)
    l.add_argument("--ckpt", required=True)
    l.add_argument("--nc", type=int, default=1)
    l.add_argument("--n", type=int, default=200)
    l.add_argument("--warmup", type=int, default=20)
    l.add_argument("--eval-mode", action="store_true")
    l.add_argument("--out", default="")

    a = p.parse_args()
    {"qr": cmd_qr, "classical": cmd_classical, "facades": cmd_facades, "latency": cmd_latency}[a.cmd](a)


if __name__ == "__main__":
    main()
