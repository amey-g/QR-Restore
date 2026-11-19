"""Builds notebooks/colab_pix2pix.ipynb from the scripts in scripts/ (keeps them in sync)."""
import sys
import nbformat as nbf
from pathlib import Path

REPO = Path(sys.argv[1])  # QR-Restore repo root
OUT = REPO / "notebooks" / "colab_pix2pix.ipynb"
P2P_COMMIT = "2a7afba2895d52556dd5dfe07e8555ef657ced6f"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# QR-Restore: Pix2Pix on Colab

**Before running:** `Runtime → Change runtime type → A100 GPU` (L4 also works, ~2× slower). Then `Runtime → Run all` and approve the Google Drive prompt. **Keep the tab open** until the last cell finishes. That cell downloads a results zip and makes sure Drive has finished saving.

`DATASET` in the config cell picks the data:
- **`"v2"` (default): camera-capture degradations.** Random disk, motion or Gaussian blur, low-res capture, shading, shot noise and JPEG, at 5 severity levels.
- `"v1"`: the original Gaussian blur. Pix2Pix already scores 100% on it (results in `results/pix2pix_v1`).

What it does, in order:
1. Installs dependencies, clones `pytorch-CycleGAN-and-pix2pix` (pinned commit) and writes our scripts (identical to `scripts/` in the repo).
2. Regenerates the dataset locally (~1 min) and checks its fingerprint against the team's copy.
3. *(optional, off)* Facades replication. Already done; see `results/pix2pix_v1`.
4. *(optional, off)* Short timing pilot.
5. **QR Pix2Pix:** full training, test-set inference, DSR / PSNR / SSIM per difficulty level, generator latency.
6. Classical baselines (no restoration / Otsu / Wiener with the true kernel / blind Wiener) on the same test split, then a combined results table and figures.

Everything goes to `MyDrive/QR-Restore-runs/`, including checkpoints, results and `compute_log.json` for the report's compute section. **If Colab disconnects, just Run all again.** Finished stages are skipped and training resumes from the last saved epoch.

A100 time for v2: ≈ 1.1 h training (25 epochs × 8k images at ~2.5 min/epoch) + ≈ 10 min evaluation."""))

cells.append(code("""# ======================= CONFIG =======================
RUN_ROOT        = "/content/drive/MyDrive/QR-Restore-runs"  # on Drive so nothing is lost on disconnect
DATASET         = "v2"        # "v2" = camera-capture degradations (current) | "v1" = Gaussian blur (solved)
RUN_FACADES     = False       # CMP Facades replication -- already done (results/pix2pix_v1); True to redo
FACADES_EPOCHS  = (100, 100)  # (constant-LR, linear-decay) -- repo/paper default = 200 epochs total
RUN_PILOT       = False       # short timing run before the full QR training (A100: ~2.5 min/epoch)
QR_EPOCHS       = (15, 10)    # (constant-LR, linear-decay) epochs on 8,000 training pairs
QR_BATCH        = 1           # pix2pix default; if you raise it, say so in the report
QR_NAME         = f"qr_pix2pix_{DATASET}" if DATASET != "v1" else "qr_pix2pix"
NUM_TEST        = 1000        # QR test images to evaluate (all of them)
SMOKE           = False       # tiny end-to-end check on CPU (used to test this notebook)
# ======================================================"""))

cells.append(code(f"""import os, sys, json, time, re, subprocess, shutil
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
WORK = Path("/content")
P2P  = WORK / "pytorch-CycleGAN-and-pix2pix"
QR   = WORK / "QR-Restore"
DATA = WORK / "data" / ("QR-Restore-10K" if DATASET == "v1" else f"QR-Restore-10K-{{DATASET}}")
DATA_ARGS = "" if DATASET == "v1" else f"--degradation {{DATASET}}"
CLASSICAL = f"classical_{{DATASET}}" if DATASET != "v1" else "classical"
RUN  = Path(RUN_ROOT); CKPT = RUN / "checkpoints"; RES = RUN / "results"; EVAL = RUN / "eval"
for d in (QR / "scripts", CKPT, RES, EVAL):
    d.mkdir(parents=True, exist_ok=True)

if IN_COLAB:
    # zbar C library for pyzbar. Ubuntu 24.04 renamed the package to libzbar0t64, so try both.
    !apt-get -qq update > /dev/null
    !apt-get -qq install -y libzbar0 > /dev/null 2>&1 || apt-get -qq install -y libzbar0t64 > /dev/null
    !pip -q install qrcode pyzbar dominate wandb
    from pyzbar import pyzbar  # fails here (not 2 cells later) if zbar is still missing
if not P2P.exists():
    !git clone -q https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix.git {{P2P}}
    !cd {{P2P}} && git checkout -q {P2P_COMMIT}

import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print("Device:", GPU)
if not torch.cuda.is_available() and not SMOKE:
    raise RuntimeError("No GPU! Runtime -> Change runtime type -> A100/L4 GPU, then Run all again.")

COMPUTE_LOG = RUN / "compute_log.json"

def run(cmd, stage, cwd=None):
    \"\"\"Run a shell command with live output; append wall-clock time + GPU to compute_log.json.\"\"\"
    print(f"\\n$ {{cmd}}\\n", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "UserWarning" in line or "warnings.warn" in line or "errors_ret[name]" in line:
            continue
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed ({{stage}})")
    log = json.loads(COMPUTE_LOG.read_text()) if COMPUTE_LOG.exists() else []
    log.append({{"stage": stage, "seconds": round(time.time() - t0, 1), "gpu": GPU,
                "date": time.strftime("%Y-%m-%d %H:%M"), "cmd": cmd}})
    COMPUTE_LOG.write_text(json.dumps(log, indent=2))

def last_epoch(name):
    \"\"\"Highest epoch with a saved generator checkpoint (0 if none).\"\"\"
    eps = [int(p.name.split("_")[0]) for p in (CKPT / name).glob("*_net_G.pth") if p.name.split("_")[0].isdigit()]
    return max(eps, default=0)

def train(name, flags, epochs, stage):
    total = sum(epochs)
    done = last_epoch(name)
    if done >= total:
        print(f"[{{name}}] already trained ({{done}}/{{total}} epochs) -- skipping"); return
    resume = f"--continue_train --epoch {{done}} --epoch_count {{done + 1}}" if done else ""
    freq = max(f for f in range(1, 6) if total % f == 0)  # checkpoint every <=5 epochs, always incl. the last
    if done: print(f"[{{name}}] resuming after epoch {{done}}")
    run(f"python train.py --name {{name}} --checkpoints_dir {{CKPT}} --n_epochs {{epochs[0]}} "
        f"--n_epochs_decay {{epochs[1]}} --save_epoch_freq {{freq}} {{flags}} {{resume}}", stage, cwd=P2P)"""))

for script in ["make_qr_dataset.py", "verify_dataset.py", "eval_restoration.py"]:
    src = (REPO / "scripts" / script).read_text()
    cells.append(code(f"%%writefile /content/QR-Restore/scripts/{script}\n" + src))

cells.append(md("## 1. Regenerate the dataset and verify it"))
cells.append(code("""if not (DATA / "metadata.csv").exists():
    run(f"python {QR}/scripts/make_qr_dataset.py --out {DATA} {DATA_ARGS}", f"generate dataset {DATASET}")
# fingerprint of the degraded training inputs (reference values computed on x86-64 / OpenCV 5.0)
REF = {"v1": "03a7b3d2b48188f4", "v2": "297b66cf0ba90150"}
h = subprocess.run(f"cd {DATA}/train/blurred && ls | sort | xargs sha256sum | sha256sum | cut -c1-16",
                   shell=True, capture_output=True, text=True).stdout.strip()
print("train/blurred fingerprint:", h)
if h == REF.get(DATASET):
    print(f"OK: bit-identical to the team's reference copy of dataset {DATASET}")
elif DATASET == "v1":
    raise RuntimeError("v1 differs from the team's copy -- check numpy/opencv versions")
else:
    print("NOTE: not bit-identical to the reference. v2 uses resizing + JPEG, which differ by <=2 grey levels "
          "across CPU types / OpenCV builds (e.g. Apple-silicon vs x86). Fine for training; record this hash.")
if not (DATA / "decode_report.json").exists():
    run(f"python {QR}/scripts/verify_dataset.py --root {DATA}", f"verify dataset {DATASET} (pyzbar)")
print(json.dumps({k: v for k, v in json.load(open(DATA / "decode_report.json")).items()
                  if k in ("clean_DSR", "blurred_DSR") or k.startswith("blurred_DSR_by_")
                  and k not in ("blurred_DSR_by_split", "blurred_DSR_by_version")}, indent=1))"""))

cells.append(md("""## 2. Facades replication (paper recipe vs. the authors' released model)

The Pix2Pix paper reports no numeric score for Facades, so the replication target is the **authors' released PyTorch checkpoint** (`facades_label2photo`), scored with the same metrics on the same 106 test images as our retrained model. Labels → photo (`--direction BtoA`), batch 1, 200 epochs, default augmentation — i.e. the repo's documented recipe."""))
cells.append(code("""FAC = P2P / "datasets" / "facades"
FAC_PRE = CKPT / "facades_label2photo_pretrained" / "latest_net_G.pth"
if RUN_FACADES:
    if not FAC.exists():
        run("bash ./datasets/download_pix2pix_dataset.sh facades", "download facades", cwd=P2P)
    if not FAC_PRE.exists():
        FAC_PRE.parent.mkdir(parents=True, exist_ok=True)
        run(f"wget -q -O {FAC_PRE} http://efrosgans.eecs.berkeley.edu/pix2pix/models-pytorch/facades_label2photo.pth",
            "download released facades model")
    fac_flags = "--dataroot ./datasets/facades --model pix2pix --direction BtoA"
    extra = "--max_dataset_size 8 --print_freq 4" if SMOKE else ""
    train("facades_pix2pix", f"{fac_flags} {extra}", (1, 0) if SMOKE else FACADES_EPOCHS, "train facades pix2pix")
    for name in ("facades_pix2pix", "facades_label2photo_pretrained"):
        out = RES / name / "test_latest" / "images"
        if not out.exists():
            run(f"python test.py --name {name} {fac_flags} --checkpoints_dir {CKPT} --results_dir {RES} "
                f"--preprocess none --num_test 1000", f"test {name}", cwd=P2P)
        run(f"python {QR}/scripts/eval_restoration.py facades --pred-dir {out} --out {EVAL / name}", f"eval {name}")"""))

cells.append(md("## 3. QR pilot run (speed check)"))
cells.append(code("""QR_FLAGS = (f"--dataroot {DATA}/aligned --model pix2pix --direction AtoB --input_nc 1 --output_nc 1 "
            f"--preprocess none --no_flip --batch_size {QR_BATCH} --display_freq 4000 --update_html_freq 8000")
if RUN_PILOT and last_epoch(QR_NAME) == 0:
    n = 40 if SMOKE else 800
    shutil.rmtree(CKPT / "qr_pilot", ignore_errors=True)
    t0 = time.time()
    run(f"python train.py --name qr_pilot --checkpoints_dir {CKPT} {QR_FLAGS} --max_dataset_size {n} "
        f"--n_epochs 1 --n_epochs_decay 0 --print_freq {n // 4}", "QR pilot (800 imgs, 1 epoch)", cwd=P2P)
    sec_per_img = (time.time() - t0) / n   # includes start-up, so slightly pessimistic
    eta_h = sec_per_img * 8000 * sum(QR_EPOCHS) / 3600
    print(f"\\n~{sec_per_img * 1000:.0f} ms per training image -> ~{sec_per_img * 8000 / 60:.1f} min/epoch "
          f"-> full run ({sum(QR_EPOCHS)} epochs) ~ {eta_h:.1f} h on {GPU}")
    if eta_h > 4:
        print("That's long for one Colab session: consider QR_EPOCHS=(10, 5) or QR_BATCH=4 (report the change), "
              "or just let it resume after a disconnect.")"""))

cells.append(md("## 4. Train Pix2Pix on QR-Restore-10K"))
cells.append(code("""qr_extra = "--max_dataset_size 32 --print_freq 16" if SMOKE else "--print_freq 1000"
train(QR_NAME, f"{QR_FLAGS} {qr_extra}", (1, 0) if SMOKE else QR_EPOCHS, "train QR pix2pix")"""))

cells.append(md("## 5. Test-set inference, metrics, latency"))
cells.append(code("""qr_out = RES / QR_NAME / "test_latest" / "images"
if not qr_out.exists() or len(list(qr_out.glob("*_fake_B.png"))) < NUM_TEST:
    run(f"python test.py --name {QR_NAME} --checkpoints_dir {CKPT} --results_dir {RES} --dataroot {DATA}/aligned "
        f"--model pix2pix --direction AtoB --input_nc 1 --output_nc 1 --preprocess none --num_test {NUM_TEST}",
        "QR test inference", cwd=P2P)
run(f"python {QR}/scripts/eval_restoration.py qr --pred-dir {qr_out} --data {DATA} --method Pix2Pix "
    f"--limit {NUM_TEST} --out {EVAL / QR_NAME}", "QR eval (pyzbar)")
run(f"python {QR}/scripts/eval_restoration.py latency --p2p-repo {P2P} --ckpt {CKPT / QR_NAME / 'latest_net_G.pth'} "
    f"--n {5 if SMOKE else 200} --out {EVAL / QR_NAME / 'latency.json'}", "latency")"""))

cells.append(md("## 6. Classical baselines (CPU, ~1 min)"))
cells.append(code("""if not (EVAL / CLASSICAL / "summary_all.json").exists():
    lim = f"--limit {NUM_TEST}" if SMOKE else ""
    run(f"python {QR}/scripts/eval_restoration.py classical --data {DATA} --out {EVAL / CLASSICAL} {lim}",
        f"classical baselines {DATASET}")"""))

cells.append(md("## 7. Summary: tables, loss curves, sample outputs"))
cells.append(code("""import pandas as pd, numpy as np, cv2, matplotlib.pyplot as plt
SUM = RUN / "summary"; SUM.mkdir(exist_ok=True)

# --- main results table (markdown, paste into the report) ---
rows = json.load(open(EVAL / CLASSICAL / "summary_all.json"))["rows"] + [json.load(open(EVAL / QR_NAME / "summary.json"))]
lat = json.load(open(EVAL / QR_NAME / "latency.json"))
LV, LAB = rows[-1]["level_column"], rows[-1]["level_label"]   # kernel_size/"k" (v1) or severity/"s" (v2)
by = lambda r: r.get("by_level", r.get("by_kernel"))
ks = sorted(int(k) for k in by(rows[0]))
lines = [f"| Method ({DATASET}) | PSNR | SSIM | DSR % | " + " | ".join(f"{LAB}={k}" for k in ks) + " | ms/img |",
         "|---" * (5 + len(ks)) + "|"]
for r in rows:
    o = r["overall"]; ms = f"{lat['ms_per_image_mean']:.1f}" if r["method"] == "Pix2Pix" else "-"
    lines.append(f"| {r['method']} | {o['PSNR']:.2f} | {o['SSIM']:.3f} | {o['DSR']:.1f} | "
                 + " | ".join(f"{by(r)[str(k)]['DSR']:.1f}" for k in ks) + f" | {ms} |")
table = "\\n".join(lines); print(table); (SUM / f"qr_results_table_{DATASET}.md").write_text(table + "\\n")

# --- facades replication table ---
if (EVAL / "facades_pix2pix" / "summary.json").exists():
    fr = [("Released model (Isola et al.)", "facades_label2photo_pretrained"), ("Our retrain", "facades_pix2pix")]
    ft = ["| Facades labels→photo (106 test) | L1 ↓ | PSNR ↑ | SSIM ↑ |", "|---|---|---|---|"]
    for label, n in fr:
        s = json.load(open(EVAL / n / "summary.json"))
        ft.append(f"| {label} | {s['L1']:.4f} | {s['PSNR']:.2f} | {s['SSIM']:.4f} |")
    ft = "\\n".join(ft); print("\\n" + ft); (SUM / "facades_replication_table.md").write_text(ft + "\\n")

# --- training loss curves ---
def losses(name):
    pat = re.compile(r"epoch: (\\d+), iters: (\\d+).*?\\) , (.*)")
    recs = []
    for line in open(CKPT / name / "loss_log.txt"):
        m = pat.search(line)
        if m:
            d = {k: float(v) for k, v in (kv.split(": ") for kv in m.group(3).strip().split(", "))}
            d.update(epoch=int(m.group(1)), iters=int(m.group(2))); recs.append(d)
    return pd.DataFrame(recs)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
L = losses(QR_NAME); x = np.arange(len(L))
axes[0].plot(x, L.G_L1, color="#3366cc"); axes[0].set_title(f"QR Pix2Pix ({DATASET}): G L1 loss (λ=100)"); axes[0].set_xlabel("log step")
for c, col in [("G_GAN", "#3366cc"), ("D_real", "#dc3912"), ("D_fake", "#ff9900")]:
    axes[1].plot(x, L[c], label=c, color=col, lw=1)
axes[1].legend(frameon=False); axes[1].set_title("Adversarial losses"); axes[1].set_xlabel("log step")
for a in axes: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(SUM / f"qr_loss_curves_{DATASET}.png", dpi=150); plt.show()

# --- sample outputs: one test image per blur level ---
per = pd.read_csv(EVAL / QR_NAME / "per_image.csv", dtype={"id": str})
fig, ax = plt.subplots(3, len(ks), figsize=(2.2 * len(ks), 6.8))
for j, k in enumerate(ks):
    sub = per[per[LV] == k]
    if sub.empty: continue
    r = sub.iloc[0]
    ims = [cv2.imread(str(DATA / "test" / "blurred" / f"{r.id}.png"), 0),
           cv2.imread(str(qr_out / f"{r.id}_fake_B.png"), 0),
           cv2.imread(str(DATA / "test" / "clean" / f"{r.id}.png"), 0)]
    for i, im in enumerate(ims):
        ax[i, j].imshow(im, cmap="gray", vmin=0, vmax=255); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    ax[0, j].set_title(f"k={k}  σ={k/3:.2f}" if LV == "kernel_size" else f"severity {k} ({r.kernel_type})", fontsize=10)
    ax[1, j].set_xlabel("decodes ✓" if r.dsr else "fails ✗", fontsize=9)
for i, lab in enumerate(["blurred input", "Pix2Pix", "ground truth"]):
    ax[i, 0].set_ylabel(lab, fontsize=10)
plt.tight_layout(); plt.savefig(SUM / f"qr_pix2pix_samples_{DATASET}.png", dpi=150); plt.show()

# --- compute summary for the report (Section 7) ---
log = pd.DataFrame(json.load(open(COMPUTE_LOG)))
cs = log.groupby("stage", sort=False).agg(hours=("seconds", lambda s: round(s.sum() / 3600, 2)), gpu=("gpu", "first"))
print(cs.to_string()); print(f"\\nTotal: {log.seconds.sum() / 3600:.2f} GPU-session hours")
cs.to_csv(SUM / "compute_summary.csv")
print(f"\\nEverything is in {RUN}")"""))

cells.append(md("""## 8. Save to Drive and download the results

Colab uploads Drive writes in the background. If the runtime ends before the upload queue drains, files can go missing from Drive. This cell:
1. zips everything except checkpoints and test images (a few MB)
2. puts a copy of the zip on Drive
3. **forces the Drive upload** (can take a few minutes)
4. downloads the zip last, so a stuck browser download can't block the Drive save

If the download doesn't start, get the zip from Drive (`QR-Restore-runs/qr_results_export.zip`) or from Colab's file browser (`/content`)."""))
cells.append(code("""exp = WORK / "qr_results_export"
shutil.rmtree(exp, ignore_errors=True)
n = 0
for p in RUN.rglob("*"):
    if p.is_file() and p.suffix != ".pth" and "/web/" not in str(p) and "/results/" not in str(p) and p.suffix != ".zip":
        out = exp / p.relative_to(RUN); out.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, out); n += 1
zip_path = shutil.make_archive(str(WORK / "qr_results_export"), "zip", exp)
shutil.copy2(zip_path, RUN / "qr_results_export.zip")
print(f"{n} files, {os.path.getsize(zip_path) / 1e6:.1f} MB -> {zip_path} and {RUN / 'qr_results_export.zip'}")
if IN_COLAB:
    print("Flushing Drive (uploads any pending checkpoints/results; may take a few minutes)...", flush=True)
    drive.flush_and_unmount()
    print("Drive flushed. Everything is saved in MyDrive/QR-Restore-runs.", flush=True)
    from google.colab import files
    files.download(zip_path)    # last: a stuck browser download no longer blocks the Drive save
    print("Download started. If it doesn't appear, use the copy on Drive.")"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT)
