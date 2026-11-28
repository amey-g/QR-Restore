"""Build the editable 24-by-49-inch QR-Restore poster from the exported scores."""

import csv
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WIDTH, HEIGHT = 24, 49
EMU = 914_400

NAVY = "244562"
NAVY_INK = "153148"
BLUE = "2E698F"
MAROON = "A83C51"
OLIVE = "536D36"
OCHRE = "9B682B"
SLATE = "718091"
INK = "22313C"
MUTED = "455D6E"
GRID = "D7E0E6"
FROST = "F1F6F8"
ROSE = "FCF2F2"
WHITE = "FFFFFF"

METHODS = {
    "blurred_input": ("Blurred input", SLATE),
    "pix2pix": ("Pix2Pix", MAROON),
    "velocity_ddpm_ddim10": ("Velocity DDPM", BLUE),
    "direct_unet": ("Direct U-Net", OLIVE),
}
DIRECT = "direct_unet"
DIFFUSION = "velocity_ddpm_ddim10"
PIX2PIX = "pix2pix"

with ZipFile(PROJECT / "qr-v2-heldout-benchmark.zip") as results:
    summary = {row["method"]: row for row in csv.DictReader(results.read("summary.csv").decode().splitlines())}
    severity = {(r["method"], int(r["severity"])): float(r["DSR"])
                for r in csv.DictReader(results.read("by_severity.csv").decode().splitlines())}
    blur = {(r["method"], r["blur"]): float(r["DSR"])
            for r in csv.DictReader(results.read("by_blur.csv").decode().splitlines())}
    comparisons = {(r["method"], r["against"]): r
                   for r in csv.DictReader(results.read("paired_dsr.csv").decode().splitlines())}
with ZipFile(PROJECT / "ddpm-expanded-pilot.zip") as results:
    pilot = list(csv.DictReader(results.read("summary.csv").decode().splitlines()))

assert set(summary) == set(METHODS)
assert {row["n"] for row in summary.values()} == {"1000"}
assert summary[PIX2PIX]["source"] == "archived_exact_inputs"
unet_ms = float(summary[DIRECT]["mean_ms_per_image"])
ddpm_ms = float(summary[DIFFUSION]["mean_ms_per_image"])
speedup = ddpm_ms / unet_ms
win = comparisons[(DIRECT, DIFFUSION)]
diffusion_gain = float(comparisons[(DIFFUSION, PIX2PIX)]["difference_pp"])
noise_count = max(int(row["raw_correct"]) for row in pilot if row["model"] == "epsilon")
velocity_count = max(int(row["raw_correct"]) for row in pilot
                     if row["phase"] == "selection" and row["model"] == "v_prediction")
shuffled_row = next(row for row in pilot if row["conditioning"] == "shuffled")
paired_row = next(row for row in pilot if row["phase"] == "confirmation" and row["model"] == "v_prediction"
                  and row["conditioning"] == "paired" and row["training_pairs"] == shuffled_row["training_pairs"])


def unit(inches):
    return round(inches * EMU)


def fill(hex_color):
    return f'<a:solidFill><a:srgbClr val="{hex_color}"/></a:solidFill>' if hex_color else "<a:noFill/>"


def transform(x, y, width, height, flags=""):
    return (f'<a:xfrm{flags}><a:off x="{unit(x)}" y="{unit(y)}"/>'
            f'<a:ext cx="{max(1, unit(width))}" cy="{max(1, unit(height))}"/></a:xfrm>')


class Poster:
    def __init__(self):
        self.items = []
        self.blocks = [self.items]
        self.next_id = 2
        self.image = PROJECT / "results/pix2pix_v2/qr_pix2pix_samples_v2.png"

    def name(self, label):
        value = f'id="{self.next_id}" name={quoteattr(label)}'
        self.next_id += 1
        return value

    def append(self, element):
        self.blocks[-1].append(element)

    @contextmanager
    def panel(self, title, x, y, width, height):
        identity = self.name(title)
        children = []
        self.blocks.append(children)
        yield
        self.blocks.pop()
        group_bounds = (f'<a:off x="{unit(x)}" y="{unit(y)}"/>'
                        f'<a:ext cx="{unit(width)}" cy="{unit(height)}"/>')
        inner_bounds = group_bounds.replace("<a:off", "<a:chOff").replace("<a:ext", "<a:chExt")
        self.append(f'<p:grpSp><p:nvGrpSpPr><p:cNvPr {identity}/><p:cNvGrpSpPr/><p:nvPr/>'
                    f'</p:nvGrpSpPr><p:grpSpPr><a:xfrm>{group_bounds}{inner_bounds}</a:xfrm></p:grpSpPr>'
                    f'{"".join(children)}</p:grpSp>')

    def box(self, x, y, w, h, color=None, edge=None, *, label="Shape", radius=False):
        geometry = ("roundRect" if radius else "rect")
        adjustment = '<a:gd name="adj" fmla="val 4300"/>' if radius else ""
        stroke = f'<a:ln w="33020">{fill(edge)}</a:ln>' if edge else "<a:ln><a:noFill/></a:ln>"
        self.append(f'<p:sp><p:nvSpPr><p:cNvPr {self.name(label)}/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                    f'<p:spPr>{transform(x, y, w, h)}<a:prstGeom prst="{geometry}"><a:avLst>{adjustment}'
                    f'</a:avLst></a:prstGeom>{fill(color)}{stroke}</p:spPr></p:sp>')

    def dot(self, x, y, diameter, color):
        self.append(f'<p:sp><p:nvSpPr><p:cNvPr {self.name("Chart marker")}/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                    f'<p:spPr>{transform(x, y, diameter, diameter)}<a:prstGeom prst="ellipse"><a:avLst/>'
                    f'</a:prstGeom>{fill(color)}<a:ln><a:noFill/></a:ln></p:spPr></p:sp>')

    def line(self, x1, y1, x2, y2, color, points=2):
        flags = ' flipV="1"' if (x2 - x1) * (y2 - y1) < 0 else ""
        xfrm = transform(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1), flags)
        self.append(f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr {self.name("Line")}/><p:cNvCxnSpPr/><p:nvPr/>'
                    f'</p:nvCxnSpPr><p:spPr>{xfrm}<a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
                    f'<a:ln w="{round(points * 12700)}" cap="rnd">{fill(color)}</a:ln></p:spPr></p:cxnSp>')

    def text(self, x, y, w, h, value, size=28, color=INK, *, bold=False, align="l", font="Arial", anchor="t"):
        size = round(size * 100)
        definition = (f'lang="en-US" sz="{size}" b="{int(bold)}"')
        paragraphs = []
        for line in value.split("\n"):
            paragraphs.append(
                f'<a:p><a:pPr algn="{align}"><a:lnSpc><a:spcPct val="100000"/></a:lnSpc>'
                f'<a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft>'
                f'</a:pPr><a:r><a:rPr {definition}>{fill(color)}<a:latin typeface={quoteattr(font)}/></a:rPr>'
                f'<a:t>{escape(line)}</a:t></a:r><a:endParaRPr {definition}/></a:p>'
            )
        self.append(f'<p:sp><p:nvSpPr><p:cNvPr {self.name(value.splitlines()[0][:75])}/>'
                    f'<p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>{transform(x, y, w, h)}'
                    f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>'
                    f'<p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="{anchor}">'
                    f'<a:noAutofit/></a:bodyPr><a:lstStyle/>{"".join(paragraphs)}</p:txBody></p:sp>')

    def picture(self, x, y, side, label, crop):
        x0, y0, x1, y1 = crop
        edges = (x0 / 1650, y0 / 1020, (1650 - x1) / 1650, (1020 - y1) / 1020)
        crop_attributes = " ".join(f'{key}="{round(value * 100000)}"' for key, value in zip("ltrb", edges))
        self.append(f'<p:pic><p:nvPicPr><p:cNvPr {self.name(label)}/><p:cNvPicPr><a:picLocks noChangeAspect="1"/>'
                    f'</p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rId2"/>'
                    f'<a:srcRect {crop_attributes}/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
                    f'<p:spPr>{transform(x, y, side, side)}<a:prstGeom prst="rect"><a:avLst/>'
                    f'</a:prstGeom><a:ln w="18000">{fill(GRID)}</a:ln></p:spPr></p:pic>')


p = Poster()

with p.panel("Header and authors", .5, .5, 23, 5.5):
    p.box(.5, .5, 23, 5.5, NAVY, label="Navy masthead")
    for x in range(14, 24):
        p.line(x, .55, x, 5.95, "325471", 1.2)
    for y in (1.35, 2.24, 3.13, 4.02, 4.91, 5.80):
        p.line(13.3, y, 23.45, y, "325471", 1.2)

    p.text(1.06, .92, 17, .42, "CARNEGIE MELLON UNIVERSITY  •  GENERATIVE AI  •  FALL 2026", 20, "CADAE5", bold=True)
    p.text(1.02, 1.63, 18.2, 1.28, "RESTORING BLURRED QR CODES", 73, WHITE, bold=True)
    p.text(1.08, 3.03, 16.4, 1, "Direct, adversarial, and diffusion models on a paired camera-capture benchmark",
           32, WHITE)
    p.line(1.08, 4.47, 17.27, 4.47, "62809A", 2)
    p.text(1.08, 4.82, 17.2, .65, "Divyansh Sood  ·  Sai Pothuri  ·  Amey Gupta", 29, WHITE, bold=True)

    # Three QR finder patterns form the editable header motif.
    for x, y in ((19.42, 1.57), (21.14, 1.57), (19.42, 3.29)):
        p.box(x, y, 1.44, 1.44, "E1ECF3")
        p.box(x + .26, y + .26, .92, .92, NAVY)
        p.box(x + .45, y + .45, .54, .54, "E1ECF3")
    for col, row in ((0, 0), (2, 0), (1, 1), (3, 1), (0, 2), (2, 2), (3, 3)):
        p.box(21.16 + .33 * col, 3.31 + .33 * row, .27, .27, "A6CADC")

tiles = [
    (OLIVE, f'{float(summary[DIRECT]["DSR"]):.1f}%', "Exact payload recovery\nDirect U-Net"),
    (BLUE, f'{float(summary[DIFFUSION]["DSR"]):.1f}%', "Exact payload recovery\nVelocity DDPM"),
    (MAROON, f"+{diffusion_gain:.1f} pp", "DDPM gain over\nPix2Pix"),
    (OCHRE, f"{speedup:.1f}×", "Direct U-Net speedup\nversus DDPM on T4"),
]
for index, (color, value, label) in enumerate(tiles):
    x = .5 + index * 5.86
    with p.panel(label.replace("\n", " "), x, 6.47, 5.42, 2.69):
        p.box(x, 6.47, 5.42, 2.69, color)
        p.text(x + .09, 6.69, 5.24, 1.10, value, 63, WHITE, bold=True, align="ctr")
        p.text(x + .16, 7.96, 5.10, .96, label, 26, WHITE, bold=True, align="ctr")

for x, title, body in (
    (.5, "THE PROBLEM",
     "A blurry QR code can look recognizable and still fail to scan. Finder patterns help locate the code. Data modules carry the payload.\n\nOur primary metric is the share of outputs that recover the exact original text."),
    (12.21, "THE DATASET",
     "QR-Restore v2 contains 10,000 paired, pixel-aligned 256 × 256 images with unique payloads and five severity levels.\n\n8,000 train  ·  1,000 validation  ·  1,000 test\nU-Net and DDPM checkpoints selected on 256 validation pairs."),
):
    with p.panel(title, x, 9.57, 11.29, 3.94):
        p.box(x, 9.57, 11.29, 3.94, ROSE, "BF6474", radius=True)
        p.text(x + .37, 9.85, 10.55, .58, title, 39, INK, bold=True)
        p.text(x + .37, 10.72, 10.55, 2.39, body, 23, MUTED)

with p.panel("Benchmark pipeline and test example", .5, 13.91, 23, 9.55):
    p.box(.5, 13.91, 23, 9.55, FROST, "7192A7", radius=True)
    p.text(.94, 14.23, 22.1, .69, "FROM CLEAN CODE TO EXACT PAYLOAD", 41, NAVY_INK, bold=True)
    for i, (title, body) in enumerate((
        ("Render", "Binary QR target with a\nknown alphanumeric payload"),
        ("Degrade", "Shading, disk/motion/Gaussian\nblur, downsampling, noise, JPEG"),
        ("Restore", "Pix2Pix GAN, direct U-Net\n(pixel BCE), velocity DDPM\n(10 DDIM steps)"),
        ("Decode", "ZBar checks exact payload.\nPSNR and SSIM score pixels."),
    )):
        x = .94 + i * 5.56
        p.box(x, 15.45, 5.07, 2.10, WHITE, GRID, radius=True)
        p.text(x + .22, 15.68, 4.65, .48, title, 29, NAVY, bold=True)
        p.text(x + .22, 16.31, 4.64, .92, body, 21, MUTED)
        if i < 3:
            p.text(x + 5.08, 16.08, .47, .58, "→", 31, BLUE, align="ctr")

    for i, (label, bounds) in enumerate((
        ("Blurred input", (1015, 47, 1304, 336)),
        ("Pix2Pix output", (1015, 378, 1304, 667)),
        ("Clean target", (1015, 708, 1304, 997)),
    )):
        x = 1.02 + i * 3.94
        p.picture(x, 17.96, 3.60, label, bounds)
        p.text(x, 21.70, 3.60, .50, label, 22, INK, bold=True, align="ctr")

    p.box(13.06, 17.96, 9.96, 4.61, "DFEAF0", radius=True)
    p.text(13.43, 18.30, 9.16, .44, "V2 TEST EXAMPLE  ·  MOTION BLUR, SEVERITY 4", 20, BLUE, bold=True)
    p.text(13.43, 19.12, 8.94, 1.10, "Sharp edges can hide\nincorrect QR modules", 34, NAVY_INK, bold=True)
    p.text(13.43, 20.57, 8.92, 1.62, "Pix2Pix restored recognizable finder patterns in this example. The decoder still failed to recover the payload.",
           25, MUTED)

with p.panel("Held-out recovery, image quality, and timing", .5, 23.86, 23, 6.87):
    p.box(.5, 23.86, 23, 6.87, WHITE, "7192A7", radius=True)
    p.text(.94, 24.16, 22, .65, "HELD-OUT RESULTS  ·  1,000 TEST IMAGES", 41, NAVY_INK, bold=True)
    p.text(.98, 25.14, 10.65, .50, "EXACT PAYLOAD RECOVERY", 25, MUTED, bold=True)
    p.line(12.06, 25.15, 12.06, 30.10, GRID, 2.5)
    for index, key in enumerate((DIRECT, DIFFUSION, PIX2PIX, "blurred_input")):
        label, color = METHODS[key]
        value = float(summary[key]["DSR"])
        y = 25.91 + .97 * index
        p.text(.98, y + .01, 2.94, .51, label, 23, INK, bold=key == DIRECT)
        p.box(4.04, y + .07, 6.12, .35, "EFF3F5")
        p.box(4.04, y + .07, 6.12 * value / 100, .35, color)
        p.text(10.21, y - .01, 1.38, .52, f"{value:.1f}%", 23, INK, bold=True, align="r")

    p.text(12.53, 25.14, 4.3, .5, "MODEL", 23, MUTED, bold=True)
    p.text(17.06, 25.14, 2.9, .50, "PSNR (dB)", 23, MUTED, bold=True, align="r")
    p.text(20.16, 25.14, 2.7, .50, "SSIM", 23, MUTED, bold=True, align="r")
    for index, key in enumerate((DIRECT, DIFFUSION, PIX2PIX)):
        y = 25.84 + .85 * index
        label, color = METHODS[key]
        row = summary[key]
        p.line(12.53, y - .09, 22.89, y - .09, GRID, 1.7)
        p.box(12.53, y + .05, .13, .31, color)
        p.text(12.78, y, 4.48, .50, label, 23, INK, bold=key == DIRECT)
        p.text(17.44, y, 2.52, .50, f'{float(row["PSNR"]):.2f}', 24, INK, bold=key == DIRECT, align="r")
        p.text(20.46, y, 2.40, .50, f'{float(row["SSIM"]):.4f}', 24, INK, bold=key == DIRECT, align="r")

    p.box(12.53, 28.64, 10.35, 1.47, FROST, radius=True)
    p.text(12.79, 28.83, 9.83, .47, f"T4 latency  ·  {unet_ms:.1f} ms direct  /  {ddpm_ms:.1f} ms DDPM",
           25, NAVY, bold=True)
    p.text(12.79, 29.45, 9.76, .36, "Batch 1, FP32, mean of 200 timed calls. Pix2Pix quality is archived on identical inputs.",
           16.5, MUTED)

with p.panel("Accuracy by severity", .5, 31.12, 12.55, 7.70):
    p.box(.5, 31.12, 12.55, 7.70, FROST, "7192A7", radius=True)
    p.text(.94, 31.41, 11.6, .69, "RECOVERY BY SEVERITY", 38, NAVY_INK, bold=True)
    p.text(1.01, 32.19, 11.4, .42, "Exact payload recovery (%)", 22, MUTED)
    origin_x, top, axis_w, axis_h = 1.92, 32.93, 10.40, 4.05
    for tick in (0, 25, 50, 75, 100):
        y = top + axis_h * (1 - tick / 100)
        p.line(origin_x, y, origin_x + axis_w, y, GRID, 1.5)
        p.text(.99, y - .19, .72, .38, str(tick), 18, MUTED, align="r")
    for level in range(1, 6):
        x = origin_x + (level - 1) * axis_w / 4
        p.text(x - .28, 37.10, .56, .35, str(level), 18, MUTED, align="ctr")
    for key in METHODS:
        label, color = METHODS[key]
        positions = [(origin_x + i * axis_w / 4, top + axis_h * (1 - severity[(key, i + 1)] / 100))
                     for i in range(5)]
        for start, end in zip(positions, positions[1:]):
            p.line(*start, *end, color, 3.3)
        for x, y in positions:
            p.dot(x - .075, y - .075, .15, color)
    for i, key in enumerate((DIRECT, DIFFUSION, PIX2PIX, "blurred_input")):
        label, color = METHODS[key]
        x = 1.02 + i * 3.00
        p.box(x, 37.94, .22, .22, color)
        p.text(x + .33, 37.87, 2.59, .41, label, 17.5, INK)

with p.panel("Motion blur results", 13.44, 31.12, 10.06, 7.70):
    p.box(13.44, 31.12, 10.06, 7.70, FROST, "7192A7", radius=True)
    p.text(13.84, 31.41, 9.30, .69, "MOTION BLUR", 38, NAVY_INK, bold=True)
    p.text(13.86, 32.19, 9.10, .42, "314 test images  ·  exact payload recovery", 22, MUTED)
    for i, key in enumerate((DIRECT, DIFFUSION, PIX2PIX)):
        label, color = METHODS[key]
        value = blur[(key, "motion")]
        y = 33.02 + i * 1.26
        p.text(13.86, y, 5.10, .54, label, 25, INK, bold=key == DIRECT)
        p.text(20.78, y - .02, 2.24, .55, f"{value:.1f}%", 28, INK, bold=True, align="r")
        p.box(13.87, y + .52, 9.12, .31, "E2EAEE")
        p.box(13.87, y + .52, 9.12 * value / 100, .31, color)
    p.line(13.86, 37.04, 22.99, 37.04, "C7D8E1", 2)
    p.text(13.86, 37.37, 9.13, .90, "Only 4.8% of motion-blurred inputs decoded before restoration.", 22, MUTED)

with p.panel("Validation experiments and limitation", .5, 39.23, 23, 4.67):
    p.box(.5, 39.23, 23, 4.67, WHITE, "7192A7", radius=True)
    p.text(.94, 39.53, 22, .72, "WHAT CHANGED DURING THE EXPERIMENTS", 38, NAVY_INK, bold=True)
    info = [
        ("Noise → velocity", f"Best validation recovery rose from {noise_count}/128 to {velocity_count}/128 after changing the diffusion target."),
        ("Conditioning matters", f"With matching inputs, DDPM decoded {paired_row['raw_correct']}/256. Shuffled inputs gave {shuffled_row['raw_correct']}/256."),
        ("Hard cases remain", f"Direct U-Net recovered {severity[(DIRECT, 5)]:.2f}% at severity 5. The benchmark uses simulated, aligned captures."),
    ]
    for i, (title, body) in enumerate(info):
        x = .94 + i * 7.48
        p.box(x, 40.64, 7.12, 2.83, FROST, GRID, radius=True)
        p.text(x + .23, 40.90, 6.66, .55, title, 27, NAVY, bold=True)
        p.text(x + .23, 41.62, 6.66, 1.52, body, 24, MUTED)

with p.panel("Main takeaway and disclosures", .5, 44.31, 23, 4.19):
    p.box(.5, 44.31, 23, 4.19, "E7EEF3", "7192A7", radius=True)
    p.text(.93, 44.62, 18, .64, "DIRECT U-NET VS. VELOCITY DDPM", 35, NAVY_INK, bold=True)
    p.text(.93, 45.46, 21.97, .90,
           f'Direct U-Net retained all DDPM successes and recovered {win["newly_correct"]} additional payloads.',
           37, INK, bold=True)
    p.text(.95, 46.36, 22, .45,
           f'Paired gain over DDPM  +{float(win["difference_pp"]):.1f} percentage points'
           f'  ·  95% bootstrap CI  [{float(win["ci95_low_pp"]):.1f}, {float(win["ci95_high_pp"]):.1f}]',
           22, MUTED)
    p.line(.95, 46.99, 23.00, 46.99, "BACCD8", 2)
    p.text(.95, 47.18, 22.02, .63,
           "Human and AI work  ·  The team chose the task and evaluation and ran Colab experiments. Claude helped with data and evaluation code. "
           "Codex helped with DDPM notebooks, checking results, and this poster. We verified clean decodes and per-image score counts.",
           17.5, MUTED)
    p.text(.95, 47.89, 22.02, .36,
           "Methods  ·  Isola et al. (Pix2Pix, 2017)  ·  Ho et al. (DDPM, 2020)  ·  Song et al. (DDIM, 2021)  ·  Saharia et al. (Palette, 2022)",
           16, MUTED)

P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS = f'xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}"'
PACKAGE_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
GROUP = '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
CLR = ('bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
       'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"')
OVERRIDE = "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>"


def write_pptx(destination):
    parts = {
        "ppt/presentation.xml": "presentation.main", "ppt/slides/slide1.xml": "slide",
        "ppt/slideMasters/slideMaster1.xml": "slideMaster", "ppt/slideLayouts/slideLayout1.xml": "slideLayout",
        "ppt/theme/theme1.xml": "theme",
    }
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        def xml(path, value):
            ET.fromstring(value)
            archive.writestr(path, '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' + value)

        def rel(path, *entries):
            records = "".join(f'<Relationship Id="rId{i}" Type="{R}/{kind}" Target="{target}"/>'
                              for i, kind, target in entries)
            xml(path, f'<Relationships xmlns="{PACKAGE_REL}">{records}</Relationships>')

        rel("_rels/.rels", (1, "officeDocument", "ppt/presentation.xml"))
        rel("ppt/_rels/presentation.xml.rels", (1, "slideMaster", "slideMasters/slideMaster1.xml"),
            (2, "slide", "slides/slide1.xml"))
        rel("ppt/slideMasters/_rels/slideMaster1.xml.rels", (1, "slideLayout", "../slideLayouts/slideLayout1.xml"),
            (2, "theme", "../theme/theme1.xml"))
        rel("ppt/slideLayouts/_rels/slideLayout1.xml.rels", (1, "slideMaster", "../slideMasters/slideMaster1.xml"))
        rel("ppt/slides/_rels/slide1.xml.rels", (1, "slideLayout", "../slideLayouts/slideLayout1.xml"),
            (2, "image", "../media/test-example.png"))

        xml("ppt/presentation.xml", f'<p:presentation {NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/>'
            f'</p:sldMasterIdLst><p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst>'
            f'<p:sldSz cx="{unit(WIDTH)}" cy="{unit(HEIGHT)}" type="custom"/><p:notesSz cx="6858000" cy="9144000"/>'
            f'</p:presentation>')
        xml("ppt/slideMasters/slideMaster1.xml", f'<p:sldMaster {NS}><p:cSld><p:spTree>{GROUP}</p:spTree></p:cSld>'
            f'<p:clrMap {CLR}/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
            f'</p:sldMaster>')
        xml("ppt/slideLayouts/slideLayout1.xml", f'<p:sldLayout {NS} type="blank" preserve="1">'
            f'<p:cSld name="Blank"><p:spTree>{GROUP}</p:spTree></p:cSld>{OVERRIDE}</p:sldLayout>')
        xml("ppt/slides/slide1.xml", f'<p:sld {NS}><p:cSld name="QR-Restore research poster"><p:spTree>'
            f'{GROUP}{"".join(p.items)}</p:spTree></p:cSld>{OVERRIDE}</p:sld>')
        archive.write(p.image, "ppt/media/test-example.png")

        colors = dict(dk1=INK, lt1=WHITE, dk2=NAVY, lt2=FROST, accent1=BLUE, accent2=OLIVE, accent3=MAROON,
                      accent4=OCHRE, accent5=SLATE, accent6="7192A7", hlink=BLUE, folHlink=MAROON)
        scheme = "".join(f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>' for k, v in colors.items())
        fonts = "".join(f'<a:{name}Font><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/>'
                        f'</a:{name}Font>' for name in ("major", "minor"))
        default_fill = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        lines = "".join(f'<a:ln w="{w}">{default_fill}<a:prstDash val="solid"/></a:ln>' for w in (9525, 25400, 38100))
        effects = "<a:effectStyle><a:effectLst/></a:effectStyle>" * 3
        xml("ppt/theme/theme1.xml", f'<a:theme xmlns:a="{A}" name="QR-Restore"><a:themeElements>'
            f'<a:clrScheme name="QR-Restore">{scheme}</a:clrScheme><a:fontScheme name="Arial">{fonts}</a:fontScheme>'
            f'<a:fmtScheme name="QR-Restore"><a:fillStyleLst>{default_fill * 3}</a:fillStyleLst>'
            f'<a:lnStyleLst>{lines}</a:lnStyleLst><a:effectStyleLst>{effects}</a:effectStyleLst>'
            f'<a:bgFillStyleLst>{default_fill * 3}</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>')
        overrides = "".join(f'<Override PartName="/{part}" ContentType="application/vnd.openxmlformats-officedocument.'
                            f'{"theme" if kind == "theme" else "presentationml." + kind}+xml"/>'
                            for part, kind in parts.items())
        xml("[Content_Types].xml", f'<Types xmlns="{TYPES}">'
            f'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            f'<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
            f'{overrides}</Types>')


if __name__ == "__main__":
    write_pptx(HERE / "QR-Restore-poster.pptx")
