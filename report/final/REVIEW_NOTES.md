# Report changes since Exp 16 (for review, 2026-11-28)

Three exploratory experiments were added after the freeze. Each was pre-registered in
`results/EXPERIMENT_LOG.md` before it ran and is labelled exploratory in the report.

## New results
- **Exp 17 (more training data):** the diffusion model was retrained on 57% more trials (47k vs 30k, three
  further datasets). No change on B2 (+0.00, p=.95) or from scratch.
- **Exp 18 (per-user diffusion):** the diffusion model was fine-tuned on each user's 20 calibration trials.
  No change vs. the unadapted samples (B2 −0.02, p=.83). **Not met.**
- **Exp 19 (very low calibration + calibration trials saved):**
  - At k=2, diffusion samples + B2 vs B2 gave +0.1 (p=.40). **Not met.** The gain stays at +0.1 to
    +0.3 points for every k from 2 to 10.
  - B0 and B2 alone were measured at 2–40 real trials per class:
    - Pre-training is worth about 33 real trials per class (B2 with 2 trials equals B0 with about 35).
    - Each further real trial adds only 0.15 points to B2.
  - Real trials per class saved at k=10:

    | Added to | Diffusion | GPT | Classical augmentation |
    |---|---|---|---|
    | B2 | +1.5 | −2.7 | – |
    | B0 | +1.6 | +3.7 | +4.0 |
- The gain of diffusion samples over B2 has now been found in four separate runs (Exp 15–18).

## What changed in `final_report.tex`
- **Abstract:** says "replicated three times" and adds the trials-saved result.
- **Contributions:** two new items:
  - (4) the diffusion generator;
  - (5) the trials-saved analysis.
- **Experiments:** new paragraphs for Exp 17 and Exp 18.
- **New section VII, "Discussion: What Is a Real Trial Worth?":** contains the new Fig. 5
  (`figures/trials_saved.png`). It argues that the gain on B2 is limited by the decoder, not the
  generator, which explains why every generator-side lever (bigger model, more data, per-user tuning,
  classifier feedback) left it unchanged.
- **Failure analysis:** "Why B2 is hard to beat" now cites the measured 33 trials.
- **Lessons learned:** new item, "Measure what a real trial is worth first".
- **Limitations:**
  - The diffusion gain is worth about 1.5 trials.
  - Diffusion saves fewer trials from scratch (1.6) than the GPT or classical augmentation.
  - The trial-equivalents are interpolated.
- **Future directions:** the first item is now "use generation where real trials are scarce".
## Format change (2026-12-01): NeurIPS, 8 pages maximum
Per the course announcement of Nov 30, the report now uses the NeurIPS 2025 style
(`neurips_2025.sty`, preprint mode, footer replaced with the course name). It is 8 pages including
references; the main text ends on page 7.
To fit, the text was condensed; no result or number was changed:
- Exp 7–9 and 12 are merged into one paragraph, "Levers on the GPT that did not help B2".
- Exp 16–18 are merged into one paragraph on replications.
- Exp 10 moved into the failure analysis.
- Trade-offs and Lessons share a section, as do Limitations and Future directions.
- A short Conclusion was added.
- Table 3 drops three rows (GPT w=0, no margin, B2+, and scratch classifier feedback); they remain in
  the experiment log.
- Table 2 and the accuracy-vs-k figure sit side by side.
The IEEE version is in git history (commit 2dfefa9).

## Please check
- The framing in Section 6, "What Is a Real Trial Worth?": is "the decoder, not the generator, sets the limit" convincing?
- Whether Fig. 5 should replace one of the older figures for the demo.
