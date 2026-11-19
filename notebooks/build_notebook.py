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

cells.append(md("""# QR-Restore: Pix2Pix on Colab (Facades replication + QR-Restore-10K baseline)

**Before running:** `Runtime → Change runtime type → A100 GPU` (L4 also works, ~2× slower; T4 ~3× slower). Then `Runtime → Run all` and approve the Google Drive prompt.

What it does, in order:
1. Installs dependencies, clones `pytorch-CycleGAN-and-pix2pix` (pinned commit), writes our scripts (identical to `scripts/` in the repo).
2. Regenerates **QR-Restore-10K** locally (~1 min) and checks it is bit-identical to everyone else's copy.
3. **Facades replication:** trains pix2pix on CMP Facades with the default recipe (200 epochs) and scores it against the authors' released `facades_label2photo` model on the same 106 test images (L1 / PSNR / SSIM).
4. **QR pilot:** 1 epoch on 800 images to measure speed and print an ETA for the full run.
5. **QR Pix2Pix:** full training, test-set inference, DSR / PSNR / SSIM per blur level, generator latency.
6. Classical baselines (no restoration / Otsu / Wiener) on the same test split, and a combined results table + figures.

Everything that matters (checkpoints, results, logs, `compute_log.json` for the report's compute section) is written to `MyDrive/QR-Restore-runs/`. **If Colab disconnects, just Run all again** — finished stages are skipped and training resumes from the last saved epoch.

Rough A100 times (estimates — the pilot cell prints the real ETA): Facades ≈ 45–90 min, QR (25 epochs, batch 1) ≈ 1.5–2.5 h, evaluation ≈ 5 min."""))

cells.append(code("""# ======================= CONFIG =======================
RUN_ROOT        = "/content/drive/MyDrive/QR-Restore-runs"  # on Drive so nothing is lost on disconnect
RUN_FACADES     = True        # CMP Facades replication
FACADES_EPOCHS  = (100, 100)  # (constant-LR, linear-decay) -- repo/paper default = 200 epochs total
RUN_PILOT       = True        # short timing run before the full QR training
QR_EPOCHS       = (15, 10)    # (constant-LR, linear-decay) epochs on 8,000 training pairs
QR_BATCH        = 1           # pix2pix default; if you raise it, say so in the report
QR_NAME         = "qr_pix2pix"
DATA_ARGS       = ""          # extra flags for make_qr_dataset.py; "" = dataset v1 exactly as in the repo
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
DATA = WORK / "data" / "QR-Restore-10K"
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

cells.append(md("## 1. Regenerate QR-Restore-10K and verify it"))
cells.append(code("""if not (DATA / "metadata.csv").exists():
    run(f"python {QR}/scripts/make_qr_dataset.py --out {DATA} {DATA_ARGS}", "generate QR-Restore-10K")
h = subprocess.run(f"cd {DATA}/train/clean && ls | sort | xargs sha256sum | sha256sum | cut -c1-16",
                   shell=True, capture_output=True, text=True).stdout.strip()
print("train/clean fingerprint:", h)
if not DATA_ARGS:
    assert h == "fadbac1312ba5aa5", "dataset differs from the team's copy -- check numpy/opencv versions"
    print("OK: identical to the team's QR-Restore-10K")
if not (DATA / "decode_report.json").exists():
    run(f"python {QR}/scripts/verify_dataset.py --root {DATA}", "verify dataset (pyzbar)")
print(json.dumps({k: v for k, v in json.load(open(DATA / "decode_report.json")).items()
                  if k in ("clean_DSR", "blurred_DSR", "blurred_DSR_by_kernel")}, indent=1))"""))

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
cells.append(code("""if not (EVAL / "classical" / "summary_all.json").exists():
    lim = f"--limit {NUM_TEST}" if SMOKE else ""
    run(f"python {QR}/scripts/eval_restoration.py classical --data {DATA} --out {EVAL / 'classical'} {lim}",
        "classical baselines")"""))

cells.append(md("## 7. Summary: tables, loss curves, sample outputs"))
cells.append(code("""import pandas as pd, numpy as np, cv2, matplotlib.pyplot as plt
SUM = RUN / "summary"; SUM.mkdir(exist_ok=True)

# --- main results table (markdown, paste into the report) ---
rows = json.load(open(EVAL / "classical" / "summary_all.json"))["rows"] + [json.load(open(EVAL / QR_NAME / "summary.json"))]
lat = json.load(open(EVAL / QR_NAME / "latency.json"))
ks = sorted(int(k) for k in rows[0]["by_kernel"])
lines = ["| Method | PSNR | SSIM | DSR % | " + " | ".join(f"k={k}" for k in ks) + " | ms/img |",
         "|---" * (5 + len(ks)) + "|"]
for r in rows:
    o = r["overall"]; ms = f"{lat['ms_per_image_mean']:.1f}" if r["method"] == "Pix2Pix" else "-"
    lines.append(f"| {r['method']} | {o['PSNR']:.2f} | {o['SSIM']:.3f} | {o['DSR']:.1f} | "
                 + " | ".join(f"{r['by_kernel'][str(k)]['DSR']:.1f}" for k in ks) + f" | {ms} |")
table = "\\n".join(lines); print(table); (SUM / "qr_results_table.md").write_text(table + "\\n")

# --- facades replication table ---
if RUN_FACADES:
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
axes[0].plot(x, L.G_L1, color="#3366cc"); axes[0].set_title("QR Pix2Pix: G L1 loss (λ=100)"); axes[0].set_xlabel("log step")
for c, col in [("G_GAN", "#3366cc"), ("D_real", "#dc3912"), ("D_fake", "#ff9900")]:
    axes[1].plot(x, L[c], label=c, color=col, lw=1)
axes[1].legend(frameon=False); axes[1].set_title("Adversarial losses"); axes[1].set_xlabel("log step")
for a in axes: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(SUM / "qr_loss_curves.png", dpi=150); plt.show()

# --- sample outputs: one test image per blur level ---
per = pd.read_csv(EVAL / QR_NAME / "per_image.csv", dtype={"id": str})
fig, ax = plt.subplots(3, len(ks), figsize=(2.2 * len(ks), 6.8))
for j, k in enumerate(ks):
    sub = per[per.kernel_size == k]
    if sub.empty: continue
    r = sub.iloc[0]
    ims = [cv2.imread(str(DATA / "test" / "blurred" / f"{r.id}.png"), 0),
           cv2.imread(str(qr_out / f"{r.id}_fake_B.png"), 0),
           cv2.imread(str(DATA / "test" / "clean" / f"{r.id}.png"), 0)]
    for i, im in enumerate(ims):
        ax[i, j].imshow(im, cmap="gray", vmin=0, vmax=255); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    ax[0, j].set_title(f"k={k}  σ={k/3:.2f}", fontsize=10)
    ax[1, j].set_xlabel("decodes ✓" if r.dsr else "fails ✗", fontsize=9)
for i, lab in enumerate(["blurred input", "Pix2Pix", "ground truth"]):
    ax[i, 0].set_ylabel(lab, fontsize=10)
plt.tight_layout(); plt.savefig(SUM / "qr_pix2pix_samples.png", dpi=150); plt.show()

# --- compute summary for the report (Section 7) ---
log = pd.DataFrame(json.load(open(COMPUTE_LOG)))
cs = log.groupby("stage", sort=False).agg(hours=("seconds", lambda s: round(s.sum() / 3600, 2)), gpu=("gpu", "first"))
print(cs.to_string()); print(f"\\nTotal: {log.seconds.sum() / 3600:.2f} GPU-session hours")
cs.to_csv(SUM / "compute_summary.csv")
print(f"\\nEverything is in {RUN}")"""))

cells.append(md("""## 8. Save to Drive and download the results

Colab uploads Drive writes in the background. If the runtime ends before the upload queue drains, files can go missing from Drive. This cell forces the upload, then zips everything except checkpoints and test images (a few MB) and downloads it."""))
cells.append(code("""exp = WORK / "qr_results_export"
shutil.rmtree(exp, ignore_errors=True)
n = 0
for p in RUN.rglob("*"):
    if p.is_file() and p.suffix != ".pth" and "/web/" not in str(p) and "/results/" not in str(p) and p.suffix != ".zip":
        out = exp / p.relative_to(RUN); out.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, out); n += 1
zip_path = shutil.make_archive(str(WORK / "qr_results_export"), "zip", exp)
print(f"{n} files, {os.path.getsize(zip_path) / 1e6:.1f} MB")
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
    drive.flush_and_unmount()   # make sure checkpoints and results actually reach Drive
    print("Drive flushed. Wait for the download, then you can close the tab.")"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT)
