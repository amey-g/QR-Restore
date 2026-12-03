"""Fill the nine content slides in the course's landscape poster template."""

from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from build_poster import (
    A, BLUE, DIFFUSION, DIRECT, FROST, GRID, HERE, INK, MAROON, METHODS, MUTED,
    NAVY, NAVY_INK, OLIVE, P, PACKAGE_REL, PIX2PIX, PROJECT, R, ROSE, TYPES, WHITE,
    Poster, blur, ddpm_ms, diffusion_gain, noise_count, paired_row, severity,
    shuffled_row, speedup, summary, unet_ms, velocity_count, win,
)

TEMPLATE = PROJECT / "Project 3x3 Template.pptx"
OUTPUT = HERE / "QR-Restore - Course Poster.pptx"
ART_RELATIONSHIP = "rId3"

ET.register_namespace("p", P)
ET.register_namespace("a", A)
ET.register_namespace("r", R)


def tag(namespace, name):
    return f"{{{namespace}}}{name}"


def slide(title, subtitle, color=NAVY):
    canvas = Poster()
    canvas.next_id = 200
    canvas.box(.36, .36, 10.28, 7.78, "FBFCFD", GRID)
    canvas.box(.36, .36, 10.28, .12, color)
    canvas.text(.68, .70, 9.67, .61, title, 33, NAVY_INK, bold=True)
    canvas.text(.70, 1.50, 9.57, .56, subtitle, 17, MUTED)
    return canvas


def callout(canvas, x, y, width, height, title, body, *, color=NAVY, background=FROST, size=17):
    with canvas.panel(title, x, y, width, height):
        canvas.box(x, y, width, height, background, GRID, radius=True)
        canvas.text(x + .19, y + .17, width - .38, .40, title, 19, color, bold=True)
        canvas.text(x + .19, y + .73, width - .38, height - .82, body, size, INK)


def kpi(canvas, x, y, width, value, label, color):
    with canvas.panel(label, x, y, width, 1.37):
        canvas.box(x, y, width, 1.37, color, radius=True)
        canvas.text(x + .12, y + .11, width - .24, .70, value, 36, WHITE, bold=True, align="ctr")
        canvas.text(x + .12, y + .87, width - .24, .35, label, 14, WHITE, align="ctr")


def crop(i, row):
    x = (55, 375, 695, 1015, 1335)[i]
    y = (47, 378, 708)[row]
    return x, y, x + 289, y + 289


def labeled_image(canvas, x, y, side, label, column, row):
    canvas.picture(x, y, side, label, crop(column, row))
    canvas.text(x, y + side + .13, side, .36, label, 15, INK, bold=True, align="ctr")


def percent(method):
    return f'{float(summary[method]["DSR"]):.1f}%'


def make_panels():
    panels = []

    canvas = slide("Can we recover the original QR payload?",
                   "QR-Restore compares single-pass and diffusion models under the same synthetic camera degradations.")
    labeled_image(canvas, .75, 2.32, 2.5, "Blurred input", 2, 0)
    labeled_image(canvas, 3.80, 2.32, 2.5, "Ground truth", 2, 2)
    callout(canvas, 6.80, 2.31, 3.42, 3.15, "The task",
            "Recover the exact text encoded before blur. The finder patterns locate the symbol. The data modules carry the payload.",
            size=17)
    kpi(canvas, .75, 6.20, 4.57, percent("blurred_input"), "Blurred input  ·  exact recovery", METHODS["blurred_input"][1])
    kpi(canvas, 5.57, 6.20, 4.65, percent(DIRECT), "Direct U-Net  ·  exact recovery", OLIVE)
    panels.append(("Motivation", canvas, (
        "Point to the QR pair, then go straight to the results chart. Say: We wanted to recover the exact text inside a blurry QR code. "
        "A restoration can look sharp and still fail to scan, so we checked whether a decoder returned the original text. "
        "On the same 1,000 test images, the blurred inputs got 24.0%, Pix2Pix got 58.1%, diffusion got 75.6%, "
        "and our direct U-Net got 86.3%. Then point to the methods diagram to explain how we got there.")))

    canvas = slide("A controlled camera-capture benchmark",
                   "10,000 aligned 256 × 256 pairs with unique payloads and five severity levels.")
    for x, value, label, color in (
        (.73, "8,000", "Training pairs", NAVY),
        (3.95, "1,000", "Validation pairs", BLUE),
        (7.17, "1,000", "Held-out test pairs", OLIVE),
    ):
        kpi(canvas, x, 2.25, 3.04, value, label, color)
    callout(canvas, .73, 4.06, 9.48, 1.55, "How we simulate capture",
            "Contrast and shading → Gaussian, disk, or motion blur → downsampling → sensor noise → JPEG → resize.")
    callout(canvas, .73, 5.91, 4.58, 1.78, "Difficulty calibration",
            "Raw test recovery falls from 73.6% at severity 1 to 0% at severity 5.", color=BLUE)
    callout(canvas, 5.59, 5.91, 4.62, 1.78, "Scope",
            "Aligned simulation lets us control blur. Testing on real photos and perspective distortion remains future work.",
            color=MAROON, background=ROSE, size=16)
    panels.append(("Dataset", canvas, (
        "Explain why we needed a harder benchmark. Pix2Pix decoded all v1 test codes, so v2 introduced three blur types and "
        "several camera effects. Distinct payloads prevent overlap across the data splits. V2 measures controlled synthetic "
        "degradation. This experiment does not establish performance on real camera photos.")))

    canvas = slide("A sharp QR image can still fail",
                   "Exact-payload recovery is measured by decoding the output and matching its original text.")
    for i, (label, row) in enumerate((("Blurred input", 0), ("Pix2Pix output", 1), ("Clean target", 2))):
        labeled_image(canvas, .77 + 3.24 * i, 2.32, 2.90, label, 3, row)
    callout(canvas, .73, 5.96, 9.50, 1.70, "One test case · motion blur, severity 4",
            "Pix2Pix restored the finder patterns in this example, but the output still failed to decode. "
            "PSNR and SSIM measure pixel fidelity. Exact decoding measures whether the code works.",
            background=ROSE, color=MAROON, size=17)
    panels.append(("Evaluation metric", canvas, (
        "Point from the blurred input to the Pix2Pix output and then the clean target. The output looks sharp, but the data "
        "modules differ from the target. A raw restoration succeeds only when ZBar reads the exact reference payload. "
        "We also recorded decoding after Otsu thresholding, PSNR, and SSIM.")))

    canvas = slide("Three ways to restore the same input",
                   "The same blurred QR image guides each model. The same decoder scores each restoration.")
    methods = (
        ("Pix2Pix GAN", "The generator restores the image", "1 pass", MAROON),
        ("Direct U-Net", "Predicts white-pixel probabilities", "1 pass", OLIVE),
        ("Conditional DDPM", "Starts from noise and refines the image", "10 updates", BLUE),
    )
    middle_y = 4.12
    canvas.line(2.52, middle_y, 2.83, middle_y, MUTED, 1.5)
    canvas.line(2.83, middle_y - 1.46, 2.83, middle_y + 1.46, MUTED, 1.5)
    canvas.line(8.09, middle_y - 1.46, 8.09, middle_y + 1.46, MUTED, 1.5)
    canvas.line(8.09, middle_y, 8.32, middle_y, MUTED, 1.5)
    for i, (title, body, count, color) in enumerate(methods):
        center_y = middle_y + (i - 1) * 1.46
        y = center_y - .56
        canvas.text(2.84, center_y - .20, .23, .36, "→", 15, MUTED, align="ctr")
        canvas.line(7.79, center_y, 8.09, center_y, MUTED, 1.5)
        with canvas.panel(title, 3.07, y, 4.72, 1.12):
            canvas.box(3.07, y, 4.72, 1.12, WHITE, GRID, radius=True)
            canvas.box(3.08, y + .09, .07, .94, color)
            canvas.text(3.26, y + .13, 2.94, .32, title, 17, color, bold=True)
            canvas.text(6.34, y + .15, 1.27, .27, count, 14, color, bold=True, align="r")
            canvas.text(3.26, y + .60, 4.35, .31, body, 15, INK)
    with canvas.panel("Shared input", .74, 3.10, 1.78, 2.04):
        canvas.box(.74, 3.10, 1.78, 2.04, FROST, GRID, radius=True)
        canvas.picture(.98, 3.27, 1.30, "Blurred input", crop(2, 0))
        canvas.text(.82, 4.70, 1.62, .30, "Blurred QR", 16, NAVY, bold=True, align="ctr")
    canvas.text(8.29, middle_y - .20, .22, .36, "→", 15, MUTED, align="ctr")
    with canvas.panel("Shared evaluation", 8.50, 3.10, 1.73, 2.04):
        canvas.box(8.50, 3.10, 1.73, 2.04, FROST, GRID, radius=True)
        canvas.text(8.61, 3.58, 1.51, .62, "Decode each\nrestoration", 15, NAVY, bold=True, align="ctr")
        canvas.text(8.61, 4.39, 1.51, .62, "Check exact\npayload", 14, INK, align="ctr")
    canvas.box(.75, 6.49, 9.48, .91, FROST, GRID, radius=True)
    canvas.text(.95, 6.68, 9.08, .64,
                "Direct U-Net and DDPM share a U-Net backbone. They learn different targets and generate images differently.",
                16, NAVY, bold=True)
    canvas.text(.80, 7.64, 9.4, .31, "Methods  ·  Isola et al. (2017)  ·  Ho et al. (2020)  ·  Song et al. (2021)  ·  Saharia et al. (2022)",
                12, MUTED)
    panels.append(("Methods", canvas, (
        "Trace the shared input, the three rows, and the shared decoder. Pix2Pix and the direct model each produce one image in one pass. "
        "Diffusion starts from random noise and uses the blurred input throughout ten DDIM updates. When asked why U-Net, explain that "
        "the encoder sees the larger QR patterns and skip connections help the decoder place small squares and edges. For questions about "
        "training: Pix2Pix combines L1 and a PatchGAN loss, direct U-Net uses binary cross-entropy, and DDPM predicts velocity. The direct "
        "model uses an all-zero second channel and timestep zero so it can use the same backbone as DDPM.")))

    canvas = slide("Validation changed the diffusion recipe",
                   "The pilot compared prediction targets, training budgets, and DDIM step counts before testing.")
    kpi(canvas, .75, 2.17, 4.54, f"{noise_count}/128", "Best noise prediction", MAROON)
    kpi(canvas, 5.56, 2.17, 4.66, f"{velocity_count}/128", "Best velocity prediction", BLUE)
    callout(canvas, .75, 3.92, 9.47, 1.58, "Why 10 DDIM steps?",
            "At the best velocity checkpoint with trailing spacing, 10, 25, and 50 steps each recovered 77/128 validation payloads.",
            color=BLUE, size=17)
    callout(canvas, .75, 5.82, 9.47, 1.82, "Does DDPM use the blurred image?",
            f"On a separate validation subset, the selected DDPM recovered {paired_row['raw_correct']}/256 with matching inputs "
            f"and {shuffled_row['raw_correct']}/256 with shuffled inputs.", color=BLUE, size=17)
    panels.append(("Validation experiments", canvas, (
        "The first quick noise-prediction pilot recovered no exact payloads from raw outputs. In the larger sweep the best "
        "noise prediction configuration recovered 21 of 128. Velocity recovered 77 on that same validation subset. "
        "The tied step counts justified carrying the cheapest option into the benchmark. The shuffled-input check tests whether conditioning matters.")))

    canvas = slide("How we ran the held-out comparison",
                   "Both new models trained on all 8,000 pairs. The 1,000-image test set was scored after checkpoint selection.")
    callout(canvas, .75, 2.16, 4.56, 2.37, "Direct U-Net",
            "6 training epochs.\nSelected epoch 6.\nTraining and validation took 32.5 min.", color=OLIVE)
    callout(canvas, 5.58, 2.16, 4.65, 2.37, "Velocity DDPM",
            "16 training epochs.\nSelected epoch 12.\nTraining and validation took 88.4 min.", color=BLUE)
    callout(canvas, .75, 4.85, 9.48, 1.31, "Checkpoint selection",
            "Lowest loss on 256 validation pairs. Archived Pix2Pix scores matched the exact test inputs.", size=15)
    callout(canvas, .75, 6.44, 9.48, 1.32, "Matched latency",
            "Tesla T4, FP32, batch 1. Mean of 200 synchronized calls after 20 warmups. Timing includes generation.", size=15)
    panels.append(("Benchmark protocol", canvas, (
        "Explain the 8,000 training pairs, 256 checkpoint-selection pairs, and 1,000 disjoint test images. Direct U-Net trained "
        "six epochs, and the velocity DDPM trained sixteen with epoch twelve selected. The two latency measurements are comparable "
        "because device, precision, batch, and timing boundaries match. Use Pix2Pix for quality comparison only. Its archived inputs were fingerprinted.")))

    canvas = slide("The direct U-Net led on held-out images",
                   "Raw exact-payload recovery on the same 1,000 images for all methods.")
    order = (DIRECT, DIFFUSION, PIX2PIX, "blurred_input")
    for i, method in enumerate(order):
        label, color = METHODS[method]
        y = 2.30 + .81 * i
        value = float(summary[method]["DSR"])
        canvas.text(.73, y, 2.45, .42, label, 16, INK, bold=method == DIRECT)
        canvas.box(3.18, y + .03, 5.80, .28, GRID)
        canvas.box(3.18, y + .03, 5.80 * value / 100, .28, color)
        canvas.text(9.08, y - .035, 1.12, .45, percent(method), 19, INK, bold=True, align="r")
    callout(canvas, .73, 5.78, 4.65, 1.82, "Pixel fidelity  ·  PSNR / SSIM",
            "Direct   47.37 dB / 0.9861\nDDPM   32.94 dB / 0.9595\nPix2Pix   39.07 dB / 0.8473", size=15)
    callout(canvas, 5.60, 5.78, 4.62, 1.82, f"{speedup:.1f}× faster than DDPM on T4",
            f"Direct U-Net   {unet_ms:.1f} ms/image\nVelocity DDPM   {ddpm_ms:.1f} ms/image", color=OLIVE, size=16)
    panels.append(("Held-out results", canvas, (
        "Lead with exact payload recovery. The direct model reaches 86.3%, the DDPM reaches 75.6%, Pix2Pix reaches 58.1%, "
        "and blurred input reaches 24.0%. The DDPM decodes more payloads than Pix2Pix even with lower PSNR. "
        "Direct U-Net took about 17 milliseconds per image versus 149 for DDPM on the same T4. That timing measures image generation. "
        "Pixel-wise training is a plausible reason the direct model works well here. The benchmark compares complete setups, so we would "
        "need a controlled experiment to isolate the effect of the loss.")))

    canvas = slide("Motion blur and severe degradation",
                   "The diffusion gain over Pix2Pix was largest on motion blur among the three blur types.")
    origin_x, top, axis_w, axis_h = 1.34, 2.38, 8.46, 2.94
    for tick in (0, 25, 50, 75, 100):
        y = top + axis_h * (1 - tick / 100)
        canvas.line(origin_x, y, origin_x + axis_w, y, GRID, 1)
        canvas.text(.75, y - .12, .42, .28, str(tick), 13, MUTED, align="r")
    for level in range(1, 6):
        x = origin_x + (level - 1) * axis_w / 4
        canvas.text(x - .17, 5.39, .34, .27, str(level), 13, MUTED, align="ctr")
    for method in reversed(order):
        label, color = METHODS[method]
        points = [(origin_x + i * axis_w / 4, top + axis_h * (1 - severity[(method, i + 1)] / 100))
                  for i in range(5)]
        for start, end in zip(points, points[1:]):
            canvas.line(*start, *end, color, 2.1)
        for x, y in points:
            canvas.dot(x - .05, y - .05, .10, color)
    canvas.text(.70, 2.04, 9.3, .30, "Exact payload recovery (%) by severity level", 14, MUTED)
    for i, method in enumerate(order):
        label, color = METHODS[method]
        x = .84 + i * 2.39
        canvas.box(x, 5.86, .13, .13, color)
        canvas.text(x + .22, 5.79, 2.08, .32, label, 13, INK)
    canvas.text(.83, 6.27, 9.31, .32, "Motion-blur subset  ·  314 test images", 16, NAVY, bold=True)
    for i, method in enumerate(order[:3]):
        x = .82 + 3.19 * i
        label, color = METHODS[method]
        canvas.box(x, 6.76, 2.97, .79, color, radius=True)
        canvas.text(x + .10, 6.93, 2.78, .36,
                    f'{label}  {blur[(method, "motion")]:.1f}%', 14, WHITE, bold=True, align="ctr")
    panels.append(("Failure analysis", canvas, (
        "Say: We expected diffusion to help most on motion blur, and that's where it gained the most over Pix2Pix. "
        "For motion blur, the raw input recovered 4.8%, Pix2Pix 25.8%, DDPM 55.4%, and the direct model 78.0%. "
        "Point to severity five and say that even our best model recovered only about 56%. Real camera photos are the next test.")))

    canvas = slide("What we learned",
                   "Direct U-Net recovered the most payloads and generated images faster than DDPM on the same T4.")
    callout(canvas, .74, 2.17, 9.49, 1.66, "Direct U-Net recovered 107 additional payloads",
            f'It kept all DDPM successes. Paired gain +{float(win["difference_pp"]):.1f} percentage points, '
            f'95% bootstrap CI [{float(win["ci95_low_pp"]):.1f}, {float(win["ci95_high_pp"]):.1f}].', color=OLIVE, size=17)
    callout(canvas, .74, 4.05, 9.49, 1.50, "Where to test next",
            f"DDPM improved over Pix2Pix by {diffusion_gain:.1f} points. Next, test real photos of printed QR codes with perspective and lighting changes.",
            color=BLUE, size=16)
    callout(canvas, .74, 5.78, 9.49, 1.94, "Human work and AI assistance",
            "The team chose the task and evaluation and ran Colab experiments. Claude helped with data and evaluation code. "
            "Codex helped with DDPM notebooks, checking results, and this poster. We checked clean decodes and per-image score counts.",
            color=NAVY, size=15)
    panels.append(("Conclusions and disclosure", canvas, (
        "Close in 30 seconds. Direct U-Net retained every DDPM success and recovered 107 more on the shared test set. "
        "A paired bootstrap resamples test IDs, keeping each pair of outcomes together, because the same images are scored by both models. "
        "Limit conclusions to aligned synthetic QR images. If asked about candidate diversity, explain that best-of-N needs a separate "
        "evaluation and that access to the reference payload makes best-of-N an oracle.")))
    return panels


def patch_template(destination):
    panels = make_panels()
    updates = {}
    with ZipFile(TEMPLATE) as template:
        for index in range(1, 4):
            filename = f"ppt/slides/slide{index}.xml"
            page = ET.fromstring(template.read(filename))
            tree = page.find(f"./{tag(P, 'cSld')}/{tag(P, 'spTree')}")
            for shape in list(tree):
                if any(node.text == "DO NOT PUT ANYTHING HERE" for node in shape.iter(tag(A, "t"))):
                    tree.remove(shape)
            updates[filename] = page

        for index, (title, canvas, notes) in enumerate(panels, 4):
            filename = f"ppt/slides/slide{index}.xml"
            page = ET.fromstring(template.read(filename))
            scene = page.find(tag(P, "cSld"))
            scene.set("name", title)
            tree = scene.find(tag(P, "spTree"))
            shapes = ET.fromstring(f'<items xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}">{"".join(canvas.items)}</items>')
            pictures = list(shapes.iter(tag(A, "blip")))
            if pictures:
                relationships_path = f"ppt/slides/_rels/slide{index}.xml.rels"
                relationships = ET.fromstring(template.read(relationships_path))
                assert all(link.get("Id") != ART_RELATIONSHIP for link in relationships)
                ET.SubElement(relationships, tag(PACKAGE_REL, "Relationship"), {
                    "Id": ART_RELATIONSHIP, "Type": f"{R}/image", "Target": "../media/qr-test-examples.png",
                })
                for picture in pictures:
                    picture.set(tag(R, "embed"), ART_RELATIONSHIP)
                updates[relationships_path] = relationships
            tree.extend(shapes)
            updates[filename] = page

            notes_path = f"ppt/notesSlides/notesSlide{index}.xml"
            note_page = ET.fromstring(template.read(notes_path))
            body = next(shape for shape in note_page.iter(tag(P, "sp"))
                        if any(ph.get("type") == "body" for ph in shape.iter(tag(P, "ph"))))
            node = next(body.iter(tag(A, "t")))
            node.text = notes
            updates[notes_path] = note_page

        types_path = "[Content_Types].xml"
        types = ET.fromstring(template.read(types_path))
        ET.SubElement(types, tag(TYPES, "Default"), {"Extension": "png", "ContentType": "image/png"})
        updates[types_path] = types

        temporary = destination.with_suffix(".tmp")
        with ZipFile(temporary, "w", ZIP_DEFLATED) as output:
            for existing in template.infolist():
                root = updates.get(existing.filename)
                if root is None:
                    data = template.read(existing)
                else:
                    namespace = root.tag[1:].partition("}")[0]
                    if namespace in (TYPES, PACKAGE_REL):
                        ET.register_namespace("", namespace)
                    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                output.writestr(existing.filename, data)
            output.write(panels[0][1].image, "ppt/media/qr-test-examples.png")
        temporary.replace(destination)


if __name__ == "__main__":
    patch_template(OUTPUT)
