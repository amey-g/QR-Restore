# QR-Restore proposal review audit

November 20, 2026 · CMU 10-423/623/723, Fall 2026

The strongest case for reconsideration is **Grader 2’s “Minimal” ratings for Methods (2.4) and Expected Outcomes (2.6)**. Pages 3–4 describe two competing generative methods, their training objectives, and two experiments with named metrics and three DDIM sampling budgets. The proposal also has real weaknesses. It understates the experimental controls needed to make the comparison informative, promises a Facades replication statistic without a traceable reference, and misdescribes the closest QR restoration paper. [Proposal, pp. 3–4](proposal.pdf#page=3)

This audit uses the pasted grading record and the six-page proposal PDF in the repository. The grading record gives one substantive prose comment, under 1.5, and an explicit formatting deduction under 2.9. The other ratings offer little item-level explanation, so the gaps below are findings from the proposal itself. The later experiments show how the team addressed some of those gaps.

## Rubric scores

| Rubric item | Grader 1 | Grader 2 | What the record supports |
|---|---:|---:|---|
| Dataset, task, and model (1.2 / 2.2) | 5.95/7 · Good | 5.95/7 · Good | Clear task, split, and exact-payload metric. Difficulty and capture realism were unverified at submission. |
| Related work (1.3 / 2.3) | 5.95/7 · Good | 5.60/7 · Partial | Four relevant papers appear. Synthesis, citation detail, and the description of EHFP-GAN need work. |
| Choice of methods (1.4 / 2.4) | 5.95/7 · Good | **4.90/7 · Minimal** | Both methods are specified. The replication target and comparison controls need clarification. |
| Soundness and originality (1.5 / 2.5) | 5.60/7 · Partial | 5.60/7 · Partial | An applied contribution is identified. The proposal gives limited evidence about what distinguishes it from prior QR work. |
| Expected outcomes (1.6 / 2.6) | 5.95/7 · Good | **4.90/7 · Minimal** | Two experiments and a hypothesis are explicit. The evaluation protocol and fallback for a saturated benchmark are thin. |
| Plan (1.7 / 2.7) | 6.30/7 · Strong | 6.30/7 · Strong | Named owners, deliverables, and two deadlines. Intermediate dates and compute contingencies are sparse. |
| Clarity (1.8 / 2.8) | 5.95/7 · Good | 5.60/7 · Partial | The question and metrics are clear. The layout and a few broad claims weaken the presentation. |
| Other considerations (1.9 / 2.9) | 3/6 | 1/6 | Both awarded one point each for creativity, difficulty, and extension. Only Grader 2 applied the two-point format deduction. |

The displayed item scores reconcile to **44.65 + 39.85 = 84.50/110 (76.82%)**. The two “Minimal” ratings account for 2.10 points of the 4.80-point gap between graders. Another 2.00 comes from formatting, and the remaining 0.70 comes from Related Work and Clarity. The course’s public rubric describes “Good” as the intended average rating. The inactive “TO BE GRADED” option under 2.5 has no effect on the displayed arithmetic. [Fall 2026 public rubric notes](https://www.mlcourse.org/10423/project-rubric)

## Section 1 — Introduction and clarity (1.8 / 2.8)

**What is there.** Page 1 gives the restoration problem, paired synthetic data, a replication stage, two model families, and the three image or decoding metrics. The reader can identify the project’s question from the introduction alone. [Proposal, p. 1](proposal.pdf#page=1)

**What needs work.** The claim that natural image restoration only needs perceptual plausibility is too broad, and exact payload recovery can tolerate some pixel or module errors. The compact research question gets buried in a large title block and a dense opening paragraph. The related-work lead-in also lands at the bottom of page 2, and the plan’s table heading on page 4 is separated from its first row on page 5. Those are concrete clarity issues. [Proposal, pp. 1–5](proposal.pdf#page=1)

## Section 2 — Dataset, task, and model (1.2 / 2.2)

**What is there.** The proposal defines the corruption model and what counts as success. It specifies 10,000 unique alphanumeric payloads rendered at 256×256, an 8,000/1,000/1,000 split, Gaussian blur plus noise, and exact payload recovery with `pyzbar` as the primary metric. PSNR and SSIM supplement that functional metric. The open-source Pix2Pix repository is linked. [Proposal, pp. 1–2](proposal.pdf#page=1)

**What needs work.** Kernel size and “minor” noise alone leave the effective blur and noise ranges underspecified. The proposal gives no raw-input decoding pilot, severity acceptance criterion, or real-photo validation plan. The later pilot confirmed the risk. Using OpenCV’s default sigma to instantiate the proposal’s Gaussian setting, all 600 blurred pilot inputs still decoded. After stronger blur calibration, v1 test DSR was 47.5% on raw input, 96.9% with true-kernel Wiener, and 100% with Pix2Pix. That is direct evidence that benchmark difficulty mattered. It also explains the move to v2. [Calibration log](project_log.md#1-building-dataset-v1-and-calibrating-the-blur-nov-18) · [v1 test results](../results/pix2pix_v1/qr_results_table.md)

## Section 3 — Related work (1.3 / 2.3)

**What is there.** The proposal names the four papers the rubric asks for. Isola et al. supplies the paired GAN, Ho et al. the diffusion foundation, Saharia et al. the image-conditioning approach, and Zheng et al. the QR-specific example. A concern about paper count would be contradicted by page 3. The grading record provides no specific rationale for the “Partial” rating. [Proposal, p. 3](proposal.pdf#page=3) · [Pix2Pix](https://openaccess.thecvf.com/content_cvpr_2017/html/Isola_Image-To-Image_Translation_With_CVPR_2017_paper.html) · [DDPM](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html) · [Palette](https://arxiv.org/abs/2111.05826) · [EHFP-GAN](https://doi.org/10.3390/math11204349)

**What needs work.** The proposal calls EHFP-GAN a “3-stage GAN.” Zheng et al. describe two stages, edge restoration and QR reconstruction, and evaluate damage generated with irregular masks. This matters because the project’s blur-and-noise setting is a different degradation problem. The survey summarizes papers individually, gives limited comparison of their assumptions, and has no full reference list. DDIM is used in Section 4 without citing Song et al. Directly relevant prior work also predates the proposal. Van Gennip et al. use QR finder patterns and ZBar to study blind deblurring and denoising, which would have sharpened the motivation for a QR-aware classical baseline. [Proposal, pp. 3–6](proposal.pdf#page=3) · [EHFP-GAN, abstract and §4.1](https://www.mdpi.com/2227-7390/11/20/4349) · [DDIM](https://arxiv.org/abs/2010.02502) · [QR blind deblurring and denoising](https://doi.org/10.1109/TIP.2015.2432675)

## Section 4 — Approach, methods, and originality (1.4–1.5 / 2.4–2.5)

**Method choice.** The proposal specifies Pix2Pix with a U-Net, a 70×70 PatchGAN, and adversarial plus L1 losses. It specifies a second model whose time-conditioned U-Net takes the blurred image and noisy target together, learns an L2 noise-prediction objective, and samples with DDIM at 10, 25, or 50 steps. These are two distinct, technically plausible approaches to paired restoration. That is the strongest evidence to cite when asking what earned 2.4 a “Minimal.” [Proposal, pp. 3–4](proposal.pdf#page=3)

**Soundness.** The promised Facades “published validation L1 error” comes with no numeric value or source location. The Pix2Pix paper presents Facades examples and uses L1 in the objective, but I found no Facades validation L1 benchmark in its reported results. The proposal also gives 100 Facades test pairs, while the split actually evaluated had 106. The later replication uses the authors’ released labels-to-photo checkpoint as a verifiable reference on those same 106 images, with L1 of 0.1813 for the checkpoint and 0.1805 for the retrain. That is a checkpoint comparison. [Proposal, pp. 2–3](proposal.pdf#page=2) · [Pix2Pix paper, §§3.1 and 4](https://openaccess.thecvf.com/content_cvpr_2017/papers/Isola_Image-To-Image_Translation_With_CVPR_2017_paper.pdf) · [Released checkpoint instructions](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix#apply-a-pre-trained-model-pix2pix) · [Replication results](../results/pix2pix_v1/facades_replication_table.md)

**Originality.** Grader 1’s “Would help to flesh out contribution more” is fair. The proposal explicitly chooses an empirical application of existing models, which the course handout identifies as a legitimate contribution type. Its broad “new task domain” claim needs narrower wording because QR image restoration already appears in the literature. The defensible contribution is a paired, exact-payload comparison of single-pass GAN and iterative diffusion under the same degradations, including how accuracy trades off against latency. The proposal could have made that distinction and its required controls clearer. [Proposal, p. 3](proposal.pdf#page=3) · [Public CMU project handout, §2.2](https://www.cs.cmu.edu/~mgormley/courses/10423/homework/project.pdf#page=6) · [QR blind deblurring prior work](https://doi.org/10.1109/TIP.2015.2432675)

## Section 5 — Expected outcomes (1.6 / 2.6)

**What is there.** Page 4 lists an architecture comparison on the same QR test set using DSR, PSNR, and SSIM, and a latency-versus-DSR experiment in ms/image. The DDIM step counts are already on that page. The hypothesis predicts a slight DSR advantage for diffusion and an approximately tenfold speed advantage for Pix2Pix. A rationale that the proposal lacks competing experiments or a testable hypothesis would conflict with this section. [Proposal, p. 4](proposal.pdf#page=4)

**What needs work.** The experiment list lacks a planned results table or plot, a raw-input or classical reference, a per-severity breakdown, and a timing protocol specifying shared hardware, batch size, warm-up, and measurement boundaries. The tenfold number is a hypothesis without a timing estimate. The submission also lacks a contingency for a DSR ceiling, the risk that v1 later exposed. The public handbook I found specifies skeleton tables or plots for the **midway** report. The proposal rubric itself mentions tables, figures, and demos as examples, so the omission alone does not establish a missed proposal requirement. [Proposal, p. 4](proposal.pdf#page=4) · [Public CMU project handout, §§2.2–2.3](https://www.cs.cmu.edu/~mgormley/courses/10423/homework/project.pdf#page=6)

**Later evidence.** On the v2 test set, 24.0% decoded without restoration, 51.9% with true-kernel Wiener, and 58.1% with Pix2Pix. Motion blur reversed that ranking for the latter two methods, with 38.9% for Wiener and 25.8% for Pix2Pix. The subgroup results show why aggregate DSR alone would miss an important failure mode. The repository records the DDIM comparison as planned. [v2 results table](../results/pix2pix_v2/qr_results_table_v2.md) · [v2 failure analysis](../results/pix2pix_v2/analysis.md) · [Midway draft](../reports/midway/main.tex)

## Section 6 — Plan, human work, and AI use (1.7 / 2.7)

**What is there.** Pages 4–6 list four phases, name owners for the data, Facades replication, training, cluster setup, and evaluation, and give November 20 and December 10 deadlines. The plan also states prior-work status, planned AI assistance, known-input checks for the decoder, and pair review for training code. Both graders marked it “Strong.” [Proposal, pp. 4–6](proposal.pdf#page=4)

**What needs work.** Phases 1 and 3 lack explicit dates, the evaluation harness has no clear primary owner in its milestone row, and there is no GPU contingency or minimum viable diffusion deliverable. Later records clarify assignments and describe the actual AI-assisted work and checks. [Proposal, p. 5](proposal.pdf#page=5) · [AI-use and verification record](ai_use.md)

## Formatting deduction and the “6 of 12 pages” warning (1.9 / 2.9)

- **What the files establish.** The grading record says the submission was on time and shows six pages with 12 expected. The repository PDF also has six pages, with proposal content on all six and no separate bibliography or appendix. Its PDF metadata identifies a Google Docs export. The warning alone establishes a page-count mismatch in the interface. It supplies no assignment rule or evidence of missing proposal content. [Proposal PDF](proposal.pdf)
- **What the course sources establish.** The public Fall 2026 proposal page confirms the November 5 milestone. The public CMU project handout I could verify through the Spring 2026 course site gives a two-to-three-page proposal guideline, excluding references, and strongly encourages the course LaTeX template. I could not independently verify the detailed Fall 2026 instructions that accompanied the submission. If that offering kept the three-page limit, the six-page body supports a length deduction. The template language in the accessible handout does not by itself make LaTeX mandatory. [Fall 2026 proposal page](https://www.mlcourse.org/10423/project-proposal) · [Spring 2026 coursework](https://www.cs.cmu.edu/~mgormley/courses/10423/coursework.html) · [Public handout, §§1.8 and 2.2](https://www.cs.cmu.edu/~mgormley/courses/10423/homework/project.pdf#page=3)
- **What to ask the grader.** Request the Fall 2026 rule or announcement and ask whether 2.9 was based on body length, template use, or both. Since Grader 1 did not apply the same deduction, ask staff to confirm how the rule is applied across the two parts. The interface’s “12 expected” value is insufficient support for a claim that six pages were allowed.

## Questions for a regrade request

1. **2.4, Methods.** “Could you clarify what put the methods comparison at ‘Minimal’? Pages 3–4 specify Pix2Pix and a conditioned diffusion model, their different training objectives, and DDIM sampling at 10, 25, and 50 steps.” [Proposal, pp. 3–4](proposal.pdf#page=3)
2. **2.6, Expected Outcomes.** “Could you reconsider ‘Minimal’ in light of the two experiments on page 4? We proposed a shared-test-set comparison using DSR, PSNR, and SSIM, plus a DSR-versus-ms/image comparison with a directional hypothesis. Which missing control or deliverable drove the rating?” [Proposal, p. 4](proposal.pdf#page=4)
3. **2.9, Formatting.** “Could you point us to the Fall 2026 page limit and template requirement, and clarify which part of the combined two-point deduction applied to our submission?” [Fall 2026 proposal page](https://www.mlcourse.org/10423/project-proposal)
