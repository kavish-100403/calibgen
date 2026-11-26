# CalibGen final report — outline (draft 1, 2026-11-24)

Format: IEEE two-column LaTeX, same style as Milestone 3 (`report/milestone3/milestone3.tex`).
Core message (one sentence): *A transfer-learning baseline (B2) closes ~70% of the calibration gap. A tokenized GPT generator helps a
decoder trained from scratch (+5.0 points on held-out PhysioNet, +2.9 on IV-2a Day 2, matching classical
augmentation and beating the VAE), but adds nothing on top of the pre-trained decoder, even though its
intermediate metrics kept improving.*

Required by the instructions: system design, baseline, evaluation, experiments, failure analysis,
trade-offs, lessons, limitations, future directions.

---

## Abstract (~150 words)
Problem (BCI calibration costs time), approach (pre-train on other subjects, generate personalised synthetic
trials from k real ones), main result (B2 .768 at k=10; best generator .756, p=.65), main lesson
(intermediate metrics did not predict downstream benefit; downstream gate on held-out subjects did).

## I. Introduction and problem
- Motor-imagery BCI needs ~72 trials/class of calibration per user per session; goal: k = 5–10.
- Question: can a generative model turn k real trials into a useful personalised training set?
- Success criterion fixed in advance: significantly beat B2 on IV-2a Day 2 (k=10).
- Contributions: (1) leakage-safe protocol with a frozen test; (2) honest negative result with a
  pre-registered gate; (3) analysis of why generator quality and downstream utility diverge.

## II. Data and protocol
- BCI IV-2a (9 subj, 22 ch): Day 1 for tuning, Day 2 opened once (primary test).
- PhysioNet MMI (109 subj): pre-training; 15 subjects held out (fixed RNG) for generator selection.
- OpenBMI / Lee2019 (54 subj, 21.6k trials): extra generator pre-training data (Exp 7); Cho2017 dropped (why).
- Preprocessing: 22 channels, 4–40 Hz, 0–4 s, 128 Hz; Euclidean alignment fitted on calibration trials only.
- Leakage rules: Day 2 untouched until frozen configs; extra datasets only train the generator.
- Table: datasets (subjects, trials, use).

## III. System design
- Fig.: pipeline diagram (k real trials -> EA -> tokenizer -> GPT conditioned on class + context trial ->
  synthetic trials -> mix with real -> fine-tune pretrained EEGNet -> predict).
- Decoder: EEGNet-8,2 (fixed across all methods).
- G0: class-conditional VAE (personalised fine-tune, posterior sampling).
- G1: VQ tokenizer t7 (8 channel groups x 4-level residual VQ, 512 tokens/trial, R^2 .57 held-out) +
  decoder-only GPT (class label at every position, contrastive guidance w, KV-cached sampling).
- Mixing recipe: real trials up-weighted to equal total weight; 20 epochs, lr 1e-4.

## IV. Baselines
- Table I (from M3): B0 .618, B1 .646, B2z .751, B2 .768, B3 .816 (k=10) + k=5/20, kappa, gap closed.
- Key point: B2 is much stronger than expected -> the real bar for generation.

## V. Evaluation methodology
- Intermediate: tokenizer R^2, GPT held-out loss, likelihood classification, TSTR, within-set shortcut
  check (EEGNet trained to separate classes inside the synthetic set), lateralisation.
- Downstream (instructor feedback): G+B2 vs B2 on 15 held-out PhysioNet subjects, k=5/10, 3 seeds, Wilcoxon.
- Primary: IV-2a Day 2, k=10, 5 seeds, Wilcoxon, run once.

## VI. Experiments and results (chronological, each with what changed and why)
1. G0 VAE: G0+B2 .756 (no gain).
2. Tokenizer iterations t1->t7 (capacity fix).
3. GPT on t7; Exp 4 weak guidance / probe filtering (no set passes TSTR >= .60 & within-set <= .70).
4. Exp 5 label at every position: likelihood acc .578 -> .595 (margin); cleanest samples (TSTR .571).
5. Exp 6 downstream test of all generators: every generator -2 to -3 points vs B2; classical aug neutral.
6. Primary Day-2 test: G1B2 .756 vs B2 .768, 5/4 better/worse, p=.65 -> NOT met (predicted in advance).
7. Exp 7 more data (OpenBMI, 3.6x tokens): held-out loss 6.143 -> 6.045, likelihood acc .578 -> .632,
   but downstream -2.7 points (k=10, p=.023). Margin fine-tune overfits (.632 -> .597).
8. Exp 8 (exploratory): no-margin generator -2.4, B2-confidence filtering -3.7 (worst: keeps only samples B2 already agrees with), synthetic weight x0.25 -2.4 (harm is not just outweighing real data). B2 assigns only 55-56% of samples to their intended class.
9. Exp 9: same-class context. Scratch regime on held-out PhysioNet: G+B0 +5.0 vs B0 (9/5), classical +5.8;
   pre-trained regime still -2.0; B2+ (OpenBMI-pretrained decoder) -2.7 (no gain).
10. Exploratory IV-2a Day 2 (k=10): G1B0 .646 vs B0 .618 (+2.9, 6/3), = B1 .646, > VAE G0 .597 (+4.9, 7/2).
- KEY STORY: generation helps where prior knowledge is missing (scratch), not on top of strong transfer (B2).
- Fig.: "intermediate vs downstream" — x = generator quality metric (likelihood acc / TSTR), y = G+B2 - B2,
  one point per generator version. Expected picture: x improves, y stays below 0. (Main figure.)
- Table: Exp 6/7/8 downstream summary.

## VII. Failure analysis
- Generated trials carry the class only weakly: B2 assigns only ~56% of samples to their intended class
  (Exp 8 pass rate) vs ~77% on real held-out trials -> synthetic labels are noisy -> label noise hurts.
- Shortcut cues: strong guidance makes classes separable inside the synthetic set (within-set .87)
  without real ERD (TSTR ~.54) -> the classifier learns generator artefacts.
- Tokenizer bottleneck: R^2 ~.55 — the fine spectral detail that carries mu/beta ERD may be lost.
- Weak class signal in GPT: class effect on loss ~.001 nats/token; the model mostly predicts the subject.
- Per-subject: losses concentrate on subjects where B2 is already confident (e.g. IV-2a S4, S9; PhysioNet 86, 109).
- Why B2 is hard to beat: 94 subjects of real data already encode the population prior the generator learns.

## VIII. Trade-offs
- Compute: B2 minutes on a laptop; GPT generation ~4 min/1000 guided trials; tokenizer+GPT hours.
- Guidance strength: separability vs. realism (Exp 4 table).
- Generator size vs. data (14.6 tokens/param after OpenBMI vs 4.1 before).
- Rigor vs. speed: pre-registration and single Day-2 look cost iterations but make the result trustworthy.

## IX. Lessons learned
- Validate downstream early (instructor feedback) — intermediate metrics improved for weeks without benefit.
- A strong transfer baseline changes the question.
- Held-out-subject downstream gate predicted the Day-2 outcome (expected ~-2, got -1.2).
- Single-subject smoke tests mislead (B1 +17 pts on S1, +2–3 overall).

## X. Limitations
- n = 9 test subjects -> low power; one dataset for the primary test; one decoder (EEGNet).
- Fixed tokenizer trained on PhysioNet only; medium/large GPT run on CloudBurst (Exp 7): no gain.
- Binary left/right only.

## XI. Future directions
- Generate in a feature space the classifier uses (e.g. covariance/tangent space) instead of raw EEG.
- Use the generator for pre-training augmentation of B2 rather than per-user calibration.
- Classifier-in-the-loop training (reward samples that help the downstream model).
- Better tokenizer (spectral loss), larger multi-dataset GPT on HPC.

## References / Appendix
- Datasets, EEGNet, EA, VQ-VAE/RVQ, GPT, classifier-free guidance, TSTR.
- Appendix: full per-subject tables, pre-registration log excerpts, hyperparameters.

---
## Demo (8–10 min) — draft plan
1. Problem + why calibration matters (1 min)
2. System design diagram (1.5 min)
3. Baselines: B2 surprise (1 min)
4. Live: generate synthetic trials for one held-out subject, show real vs fake ERD maps (2 min)
5. Downstream results + Day-2 primary test (1.5 min)
6. Failure analysis: the intermediate-vs-downstream figure (1.5 min)
7. Lessons, limitations, future (1 min)
