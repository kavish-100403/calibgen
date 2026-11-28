# CalibGen experiment log

Evidence trail for Milestone 3 / final report: what was run, what changed, what we learned.
Full tables: `results/summary.md`. Raw rows: `results/tune_*.csv`, `results/test_*.csv`.

## Day 1 (2026-11-14): data + leakage safety
- IV-2a: 2,592 trials (9 subj x 2 days x 144, left/right only), 22 ch x 512 samples (4 s @ 128 Hz), ~7.7 uV.
- PhysioNet MI (imagery runs only): 4,898 trials, 109 subjects (36-57 each), ~24.5 uV.
  -> 4,898 x 64 tokens = **0.31M tokens**, matching the professor's estimate.
- Amplitude differs ~3x between datasets (hardware/reference) -> Euclidean alignment needed.
- ERD sanity check (Day 1 only): left-hand MI lowers mu power at C4 as expected; 9/9 IV-2a and
  86/109 PhysioNet subjects show the expected lateralization sign. S2, S5, S8 weak (|d| < 0.1).
- 8/8 leakage tests pass on real data; split manifest in `results/split_manifest.json`.
- Bug found & fixed: MOABB already returns uV; an extra x1e6 made amplitudes 1e6x too large.
  Added an amplitude plausibility assertion.

## Day 2 (2026-11-14): baselines B0-B3
Protocol: hyperparameters chosen by nested LOSO on Day 1 only (target subject's config chosen
from the other 8 subjects' inner Day-1 scores); Day 2 opened once after configs were frozen.
EEGNet-8,2 is the fixed decoder; EA fitted on training/calibration trials only.

| method | k=5 | k=10 | k=20 |
|---|---|---|---|
| B0 real only | 0.588 | 0.618 | 0.679 |
| B1 classical aug (S&R + shift/scale/noise) | 0.611 | 0.646 | 0.702 |
| B2z PhysioNet-pretrained, no fine-tune | 0.749 | 0.751 | 0.748 |
| B2 pretrained + fine-tuned | 0.744 | 0.768 | 0.772 |
| B3 full calibration (72/class) | 0.816 | | |

Findings:
1. **Transfer learning (B2) is far stronger than expected**: closes 67-72% of the B0->B3 gap at
   every k, so the M2 criterion "close >=50% of the gap" is already met without generation.
   The real bar for the generator is **significantly beating B2**; headroom to B3 is only ~5-7 pts.
2. B2z (no fine-tuning, k trials used only for alignment) ~= B2 at k=5 -> at k=5 the label
   information in the calibration trials adds nothing on top of alignment.
3. **Classical augmentation (B1) gives +2-3 pts over B0 but is not significant** (Holm p > 0.2).
   On the Day-1 inner split it looked better (+2-5 pts); smoke test on S1 even +17 pts -> single-
   subject smoke tests are misleading.
4. B2 beats full calibration for S1, S2, S6 -> cross-subject pre-training is a better prior than
   72 own trials for some users; B3 is not a hard ceiling per subject.
5. Day-1 -> Day-2 drift: inner Day-1 accuracy exceeds Day-2 accuracy by ~4-6 pts
   (e.g. B2 k=5: 0.79 inner vs 0.744 test; B0 k=5: 0.65 vs 0.588).
6. Statistical power: n=9, Holm over several comparisons -> smallest adjusted p ~0.035 only if
   all 9 subjects improve. A generator gain must be consistent across subjects to be significant.
7. Low performers: S2 and S5 stay near 50-67% for every method (matches weak ERD in Day 1).

Pre-training (B2): EEGNet on 94 PhysioNet subjects, early stopping on 15 held-out subjects:
held-out-subject accuracy 0.770-0.795 across 5 seeds (best epoch 25-46).
Compute: B0 tune 21 min, B1 tune 47 min (3 jobs sharing a GTX 1650), B2 tune 8 min.

## Day 3 (2026-11-15): G0 class-conditional VAE
Model: conv VAE, 1.21M params, latent 64, class one-hot on encoder input and decoder latent.
Pre-trained on PhysioNet (EA per subject, 94 train / 15 val subjects, 100 epochs).

Iteration 1 -> 2 (hypothesis: time-domain MSE blurs oscillations away):
| PhysioNet held-out-subject fidelity | v1 MSE | v2 MSE + log-STFT L1 | ideal |
|---|---|---|---|
| spectral distance (log-PSD, 4-40 Hz) | 3.68 | 1.61 | 0 |
| mu/beta power syn/real | 0.08 | 0.21 | 1.0 |
| lateralization d (real 0.80) | 0.01 | -0.08 | ~0.80 |
| real-vs-syn detector acc | 1.00 | 1.00 | 0.5 |
| train-on-syn / test-on-real | 0.505 | 0.513 | >> 0.5 |
- v1 held-out reconstruction is best at epoch ~20 (0.96) then rises above 1.0 (worse than
  predicting zero) while train keeps falling -> **1.2M-param generator overfits 94 subjects /
  4.2k trials**: direct evidence for the professor's data-size concern.
- Spectral loss helped the spectrum (distance 3.68 -> 1.61, power 8% -> 21%) but not class content.
- v2 chosen on PhysioNet validation only (IV-2a not used for the choice).

Iteration 3 (hypothesis: prior samples lose class/subject structure -> sample around the
calibration trials' posteriors). IV-2a fidelity, k=10, reference = held-out Day-1 trials:
| generator | spec dist | power ratio | lat d (real 0.96) | detect | TSTR | nn_ratio |
|---|---|---|---|---|---|---|
| B1 classical aug | 0.17 | 0.87 | 1.58 | 0.96 | **0.664** | 1.00 |
| VAE prior, no personalization | 1.57 | 0.17 | 0.02 | 1.00 | 0.500 | 1.01 |
| VAE prior, personalized (100 ep) | 1.64 | 0.16 | 0.03 | 1.00 | 0.508 | 1.00 |
| VAE posterior, no personalization | 1.47 | 0.16 | -0.25 | 1.00 | 0.509 | 0.97 |
| VAE posterior, personalized | 1.41 | 0.18 | -0.33 | 1.00 | 0.497 | 0.94 |
- **All VAE variants fail**: no class information (TSTR at chance), trivially detectable,
  personalization makes no difference. Posterior sampling slightly improves spectrum but
  lateralization goes the wrong way.
- Likely causes: (a) class effect is small relative to trial-to-trial variance, so the decoder
  can ignore the label at little reconstruction cost; (b) EEG phase is unpredictable, so any
  pixel-wise loss pushes towards a low-amplitude average; (c) generator overfits the small
  pre-training set (see v1 curve).
- **Metric lesson**: whole-trial nearest-neighbour ratio = 1.00 for classical augmentation even
  though it literally copies calibration segments -> whole-trial distance cannot detect
  segment-level copying. The transformer needs the copied-token-span metric from M2.

Day-2 test (configs chosen by nested LOSO on Day 1; G0 picked prior sampling for every target):
| method | k=5 | k=10 | k=20 |
|---|---|---|---|
| B0 real only | 0.588 | 0.618 | 0.679 |
| B1 classical aug | 0.611 | 0.646 | 0.702 |
| **G0** VAE samples + EEGNet from scratch | **0.537** | 0.597 | 0.685 |
| B2 pretrained + fine-tuned | 0.744 | 0.768 | 0.772 |
| **G0+B2** VAE samples + pretrained EEGNet | 0.744 | 0.756 | 0.762 |
- **G0 hurts at low k** (k=5: 53.7% vs B0 58.8%, near chance; s.d. only 0.04 -> nearly every
  subject collapses). With few real trials, class-less synthetic data dominates training
  (= label noise). At k=20 the real trials carry enough signal and G0 ~= B0.
- **G0+B2 ~= B2** (0.0 / -1.2 / -1.0 pts, all n.s.): the pretrained decoder is robust to the
  bad samples but gains nothing.
- Consistent with fidelity: TSTR at chance predicts zero or negative augmentation value.
  Fidelity metrics computed on Day 1 correctly predicted the Day-2 outcome -> use them as a
  cheap gate before spending Day-2-style evaluation on future generators.
- **Statistics lesson**: adding G0/G0B2 to the Holm family pushed even B2 vs B0 (better for all
  9 subjects, raw p=0.004) to adjusted p=0.059. With n=9 the family of confirmatory tests must
  be small -> pre-register ONE primary comparison (generator+B2 vs B2 at k=10), treat the rest
  as exploratory. This also follows the professor's prioritization feedback.

## Day 4 (2026-11-15): VQ tokenizer + transformer pre-training (answers M2 feedback Q1)
Tokenizer (M2 design): 0.25-s patches x 4 channel groups (left motor / right motor / midline /
parietal) -> 64 tokens/trial, K=512, EMA codebook + dead-code restarts, 1.02M params.
Trained on PhysioNet (94 subj), checked on the 15 held-out subjects. Class-info probe =
PhysioNet-pretrained EEGNet accuracy on reconstructed vs original trials.
| held-out subjects | t1 MSE + spectral loss | t2 MSE only | original |
|---|---|---|---|
| reconstruction R^2 | -0.13 | **+0.16** | 1 |
| codes used / perplexity | 500 / 162 | 512 / 477 | - |
| lateralization d | 0.14 | **0.51** | 0.80 |
| probe accuracy | 0.493 (chance) | **0.594** | 0.788 |
| mu/beta power kept | 14% | 12% | 100% |
- t1 destroys class information; t2 keeps ~1/3 of the decodable information (59 vs 79%).
- **Lesson flips vs Day 3**: spectral loss helped the *generator* (VAE), but for the *tokenizer*
  (which sees the real signal) plain MSE preserves phase-locked class information better.
- **The tokenizer is the main bottleneck**: one 9-bit code per 7ch x 32-sample patch is too
  lossy for EEG. Any generator built on these tokens is capped at ~59% "decodability".

Transformer (decoder-only GPT; sequence = 8 same-subject trials x [class token + 64 codes] =
520 tokens; loss on code tokens only; AdamW, one-cycle LR, 40 epochs, dropout 0.1).
Diagnostics on held-out subjects: class_effect = loss(flipped class tokens) - loss;
subject_context_effect = loss on trial 8 with 8 different subjects - same subject.

Scaling grid on t2 tokens (best held-out loss, nats/token; unigram "no learning" = 6.18):
| model | 25% subj (0.07M tok) | 50% (0.14M) | 100% (0.27M) | 100% + executed (0.54M) |
|---|---|---|---|---|
| tiny 0.13M | 6.181 | 6.160 | 6.138 | - |
| small 0.86M | 6.185 | 6.166 | 6.139 | **6.116** |
| medium 2.77M | 6.187 | 6.159 | 6.127 | **6.111** |
Figure: results/figures/gpt_pretraining_t2.png
**Answer to "is ~0.3M tokens enough?" -> No; pre-training is data-limited:**
1. Every size overfits after ~7-12 epochs: train loss keeps falling, held-out loss rises and
   the small/medium models finish WORSE than the unigram baseline.
2. Held-out loss is still falling steeply with data (no plateau); at 25% data the 0.86M and
   2.77M models do not beat unigram at all; the largest model only pays off at full data.
3. Doubling data with PhysioNet executed-movement runs (verified trial-by-trial) helps every
   way: best loss 6.139 -> 6.116 (small), overfitting starts later (ep 7 -> 10), final-loss
   damage shrinks (6.221 -> 6.159). Small model on 2x data beats medium model on 1x data.
4. Absolute gain over unigram is tiny (~0.07 nats, ~1%): t2 tokens are near-uniform (perplexity
   477), i.e. mostly unpredictable noise.
5. **Class token is ignored** (class_effect ~ 0.0002 nats in all runs) -> the transformer cannot
   yet generate class-specific trials (same failure mode as the VAE, now traced to tokens that
   carry little class information plus too little data).
6. **Same-subject context helps, weakly but consistently** (+0.013 to +0.025 nats in all 11
   runs) -> the precondition for in-context personalization exists.
7. **Tokenizer trade-off**: on t1 tokens the GPT learns a lot (5.11 -> 3.51 nats) because t1
   tokens are predictable, but they carry no class information; t2 tokens carry class info but
   are nearly unpredictable. Predictable tokens are the uninformative ones.
Bugs caught: (a) PhysioNet run->kind mapping guessed wrong (imagined are runs 0-2, not
even runs); caught by a trial-by-trial check before use. (b) output-name collision would have
overwritten the grid results; fixed before any loss.
Compute: tokenizer ~10 min; each GPT run 2-5 min on the GTX 1650.

## M3 iteration (2026-11-18): tokenizer capacity fix (P0 from the plan)
Hypothesis (Day 4): one 9-bit code per 7ch x 32-sample patch is too lossy. Two knobs, same
training as t2 (MSE only, 60 epochs, K=512, PhysioNet 94 subj; checks on 15 held-out subj):
- residual VQ depth n_q (each extra codebook codes what the previous ones missed)
- channel groups: g4 (M2) or g8 (each hemisphere's motor strip split into front/central/post rows)
| tag | groups | n_q | tok/trial | R^2 | mu/beta power | lat d (orig 0.80) | probe (orig 0.788) |
|---|---|---|---|---|---|---|---|
| t2 | g4 | 1 | 64 | 0.160 | 12% | 0.51 | 0.594 |
| t6 | g4 | 2 | 128 | 0.250 | 19% | 0.52 | 0.611 |
| t4 | g8 | 1 | 128 | 0.259 | 21% | 0.59 | 0.634 |
| t3 | g4 | 4 | 256 | 0.380 | 31% | 0.64 | 0.664 |
| t5 | g8 | 2 | 256 | 0.395 | 35% | 0.71 | 0.660 |
| t8 | g4 | 8 | 512 | 0.538 | 50% | 0.71 | 0.701 |
| **t7** | **g8** | **4** | **512** | **0.568** | **56%** | **0.70** | **0.715** |
Figure: results/figures/tokenizer_capacity.png
- **Gate (probe >= 70%) passed by t7 and t8.** Class information kept rises steadily with tokens
  per trial; at equal budget g8 >= g4 (finer spatial groups help a bit). All codes used (perplexity ~470-490).
- Gap to originals: 71.5 vs 78.8% (t2 left 19.4 points, t7 leaves 7.3).
- Cost: 512 tokens/trial = 8x longer sequences. GPT context must shrink (e.g. 2-4 trials/seq) or
  use a hierarchical/level-wise model; tokens per trial now exceed 0.31M-token data even more
  heavily -> raises the data need (P0b: more datasets).
- Caveat: probe on 15 held-out subjects (~650 trials, s.e. ~1.8 points); one seed per config.
- Backward compatible: default VQTokenizer() reproduces t2 tokens exactly (checked).
Compute: each variant 2-5 min on the GTX 1650.

## M3 iteration (2026-11-18, evening): GPT on t7 tokens
Changes: residual levels get separate id ranges (vocab 4x512 + 2 class tokens); 512 tok/trial
-> 2 same-subject trials per sequence (1026 positions); per-level unigram baseline.
New diagnostics (held-out PhysioNet subjects):
- likelihood classification: is a real trial more likely under its true class token than the
  flipped one? (generative classifier; chance 0.5)
- generation: context = 1 real trial of the subject, sample a trial for LEFT/RIGHT, decode with
  the tokenizer, score with the PhysioNet-pretrained EEGNet probe (chance 0.5; real 0.788).
| GPT small, imagery+executed | t2 (64 tok/trial, 8 trials/seq) | t7 (512 tok/trial, 2 trials/seq) |
|---|---|---|
| train tokens | 0.54M | 4.33M |
| best epoch (of 30-40) | ~10 (then overfits) | 25 (no overfitting) |
| held-out loss vs unigram (nats/token) | 6.116 vs 6.18 | 6.145 vs 6.194 |
| structure learned per trial (gain x tok/trial) | ~4 nats | ~25 nats |
| class effect / likelihood classification | ~0 / 0.482 | 0.0001 / 0.505 |
| subject-context effect | +0.013 | +0.011 |
| generated: probe accuracy | 0.557 | 0.507 |
| generated: mu/beta power kept | 12% | 60% |
| generated: spectral distance | 4.07 | 1.63 |
| generated: lateralization d (real 0.80) | 0.12 | -0.05 |
- Positive: no overfitting with 8x more tokens; generated trials far more realistic spectrally.
- Still failing: the class token is ignored (likelihood classifier at chance) -> generated
  trials carry no class information. One class token barely changes the likelihood of 512
  codes, so maximum likelihood gives no incentive to use it.

### Class-margin fine-tuning (hybrid generative/discriminative)
loss = token NLL + 0.05 * softplus(-LLR), LLR = NLL(last trial | flipped class) - NLL(| true class).
Fixed a priori: lam 0.05, 6 epochs, lr 3e-4; held-out subjects only reported (no selection).
Held-out likelihood classification per epoch: .505 .522 .557 .526 .520 .521 .542 (train subj .528 -> .700);
held-out token loss 6.145 -> 6.151 (generative quality kept).
Re-scored with 1000 generated trials (seed 1) because 300 gave +-3 points noise (t2 had read 55.7% at n=300):
| held-out PhysioNet subjects | t2 GPT | t7 GPT | t7 GPT + margin |
|---|---|---|---|
| likelihood classification (chance .5) | .482 | .505 | **.542** |
| probe on generated trials (chance .5) | .495 | .516 | **.530** (binomial p=0.06) |
| lateralization d of generated (real .80) | -0.07 | 0.11 | **0.39** |
| mu/beta power kept | 12% | 59% | 59% |
| spectral distance | 4.07 | 1.65 | 1.66 |
- First generator in the project with correct-sign lateralization of clear size (VAE v3: -0.33).
- Class signal is real but weak and generalizes poorly across subjects (train .70 vs held-out .54)
  -> more subjects (OpenBMI/Cho2017) are the direct remedy; lam/epochs not tuned yet.

### Contrastive class guidance at sampling (2026-11-18, late)
Sampling change only (no retraining): logits = l_c + w (l_c - l_flipped), l_flipped = prediction
for the same tokens under the opposite class token (classifier-free-guidance style).
Pre-specified: margin-tuned t7 GPT, w in {1,2,3}, 1000 generated trials each, seed 1; all reported.
Engineering: added a KV cache (verified: identical samples to the uncached sampler, logits diff ~1e-6);
~4 min per 1000 guided trials. (First attempt without cache was too slow; a stale loop from it
OOM-crashed once and was stopped; all numbers below are from clean reruns.)
| w | probe on generated (real .788) | lateralization d (real .80) | mu/beta power | spectral dist |
|---|---|---|---|---|
| 0 | .530 | 0.39 | 59% | 1.66 |
| 1 | .629 | 1.08 | 59% | 1.66 |
| 2 | .743 | 2.29 | 61% | 1.63 |
| 3 | .794 | 3.15 | 65% | 1.61 |
- Guidance strongly amplifies class structure; at w>=2 lateralization is 3-4x the real value
  (caricatures, the known CFG trade-off). w=1 is closest to real (1.08 vs 0.80).
- The probe can exceed real accuracy because exaggerated trials are easier -> probe accuracy is
  NOT evidence of usefulness; TSTR (below) is the deciding metric.

### TSTR gate for GPT samples (2026-11-19 00:00-06:40; laptop slept during the last control, results intact)
Train fresh EEGNet only on 1000 trials, test on real trials of the 15 held-out PhysioNet subjects (3 seeds).
| training data | TSTR | lat d | detector |
|---|---|---|---|
| real trials of training subjects (reference) | **.703** | 0.63 | .78 (subject shift) |
| t7 reconstructions of the same real trials (control) | **.655** | 0.60 | 1.00 |
| t2 GPT samples | .494 | -0.07 | 1.00 |
| t7 GPT samples | .509 | 0.11 | 1.00 |
| t7 + margin, w=0 | .519 | 0.39 | 1.00 |
| t7 + margin, w=1 | .507 | 1.08 | 1.00 |
| t7 + margin, w=2 | .506 | 2.29 | 1.00 |
| t7 + margin, w=3 | .508 | 3.39 | 1.00 |
- **No GPT sample set passes the TSTR gate.** Guidance raises frozen-probe accuracy to .79 but TSTR stays at chance.
- Control: tokenizer reconstructions train a usable decoder (.655, 93% of real) -> the tokenizer output
  domain is NOT the barrier; the GPT samples are. Their class structure is readable by a decoder trained
  on real data but a decoder trained on them learns cues that do not transfer to real EEG
  (likely sample-specific shortcuts; detector 100%).
- Memorization ratio 1.00 and diversity 1.00 for all sets: no evidence of copying (whole-trial metric).
- Next: diagnose what separates GPT samples from reconstructions (per-level token statistics,
  temporal structure), larger/longer-trained GPT on more subjects, mix real + synthetic (TSTR is
  stricter than the actual use case G+B2).

## 2026-11-19: why do GPT samples fail TSTR? (pre-specified diagnostics, held-out PhysioNet subjects)
| training set (1000 trials) | LDA all bands -> real | LDA C3/C4 mu+beta -> real | EEGNet within-set (80/20) |
|---|---|---|---|
| real training-subject trials | .655 | .657 | .630 |
| t7 reconstructions | .493 | .588 | .595 |
| t7 GPT | .508 | .605 | .500 |
| margin w=0 | .507 | .563 | .495 |
| margin w=1 | .547 | .554 | **.835** |
| margin w=3 | .569 | .577 | **.990** |
- **Shortcut finding (Exp 2):** guided samples are far MORE separable within themselves (83-99%) than
  real trials (63%) -> guidance writes an easy, exaggerated class cue that a decoder learns instead
  of the real (subtle) signal -> explains TSTR at chance.
- Exp 1: band-power class difference of guided samples transfers only weakly (.55-.57 vs real .655).
  C3/C4 4-feature LDA is unreliable when training data carry ~no signal (random direction can land
  .40-.60 on real; e.g. unguided t7 GPT .605 despite likelihood classification .505) -> not used for claims.
- Reconstructions: band-power LDA fails (.493) though EEGNet TSTR works (.655) -> the t7 tokenizer
  keeps class info in waveform/temporal structure more than in band power (power kept 56%).

### Exp 3: real + synthetic on held-out PhysioNet subjects (the actual use case; IV-2a Day 2 untouched)
15 held-out subjects, k=5/class (first trials), rest = test, EA on calibration only, 3 seeds, all
settings fixed in advance (B2 50 ep lr 1e-4; G+B2 = G0B2 recipe: 10 real + 200 samples, real
up-weighted, 20 ep, lr 1e-4; samples from margin GPT with one calibration trial as context).
| method | acc | vs B2 |
|---|---|---|
| B0 | .528 | -.240 (0/15 better) |
| B2 | **.768** | - |
| G+B2 w=0 | .750 | -.018 (4 better / 11 worse, Wilcoxon p=.046) |
| G+B2 w=1 | .743 | -.024 (2 better / 12 worse, p=.006) |
- GPT samples slightly HURT a pre-trained decoder; guided samples hurt more (shortcut cues).
- Consistent with the TSTR gate -> the gate predicts augmentation value without touching Day 2.
- Exploratory (not the pre-registered IV-2a test); p-values uncorrected.

## 2026-11-19 evening: Exp 4 - weak guidance + probe filtering (PRE-REGISTERED before running)
Goal: remove the shortcut cues found in Exp 2. Margin-tuned t7 GPT, T=1.0, held-out PhysioNet
subjects as context (same as before), IV-2a untouched. All sets 1000 trials (500/class), all reported.
- Weak guidance: w in {0.25, 0.5, 0.75}, seed 1 (same as the w=1..3 runs).
- Probe filter: pool of 2000 at w=0 and at w=0.5 (seed 2); keep the 500/class with the highest
  probability of the intended class under the PhysioNet-pretrained EEGNet (trained on training
  subjects only; the same probe as before).
Metrics per set: probe acc, lateralization d (real .80), TSTR (3 seeds), within-set EEGNet (80/20), detector.
Gates (fixed now): within-set <= .70 AND TSTR >= .60. Only sets passing both go on to the Exp 3
G+B2 test on held-out PhysioNet subjects. Expectation stated in advance: weak guidance alone is
unlikely to reach TSTR .60 (w=0 gave .519, w=1 .507); the filter is the more likely candidate.

## 2026-11-19 evening: Exp 5 - class label at every position (PRE-REGISTERED before running)
Change: GPT gets a learned class embedding added at every position of each trial (cond="every"),
in addition to the class token, so the label cannot fade over 512 codes. Verified: cached sampling
matches the full forward pass (max diff 9e-8). Everything else identical to the t7 GPT run:
small, physionet_all t7 tokens, 2 trials/seq, 30 epochs, lr 1e-3, batch 16, seed 0; then the same
margin fine-tune (lam .05, 6 ep, lr 3e-4). Metrics: held-out likelihood classification (token-only:
.505 plain / .542 margin), then generated sets at w=0 and w=0.5 scored with the Exp 4 metrics and gates
(within-set <= .70 AND TSTR >= .60). All values reported.

### Exp 4 results (all sets reported; gates: within-set <= .70 AND TSTR >= .60)
| set (1000 trials) | probe | lat d (real .80) | TSTR (3 seeds) | within-set EEGNet | pass |
|---|---|---|---|---|---|
| w=0.25 | .559 | 0.56 | .520 (.542 .510 .508) | .585 | no |
| w=0.5 | .582 | 0.71 | .508 (.513 .505 .507) | .660 | no |
| w=0.75 | .608 | 0.86 | .506 (.507 .505 .507) | .775 | no |
| filter w=0 (top 500/class of 2000) | .983 | 0.63 | **.551** (.538 .522 .593) | .765 | no |
| filter w=0.5 (top 500/class of 2000) | 1.000 | 1.00 | .544 (.559 .562 .511) | .870 | no |
- Weak guidance removes the shortcut (within-set .59-.66, near real .63) and matches real
  lateralization size (w=0.5: .71 vs .80), but TSTR stays at chance -> the class difference the
  GPT writes has the right SIZE but not the real spatial/temporal FORM. Guidance cannot fix that.
- Probe filtering gives the best TSTR of any GPT set so far (.551/.544, ~+4 points over chance) but
  re-introduces easy cues (within .77-.87): selecting by one decoder favours samples easy for decoders.
- No set passes -> nothing goes to the G+B2 test. As predicted in advance for weak guidance.

### Exp 5 results (label at every position)
| model | held-out likelihood classification |
|---|---|
| t7 GPT, class token only | .505 |
| t7 GPT, token only + margin | .542 |
| **t7 GPT, cond=every** (no margin) | **.578** |
| **t7 GPT, cond=every + margin** (6 ep) | **.595** (train subj .864) |
| set (1000 trials, every+margin GPT) | probe | lat d (real .80) | TSTR (3 seeds) | within-set | pass |
|---|---|---|---|---|---|
| w=0 | .540 | 0.34 | .511 (.507 .504 .522) | .525 | no |
| **w=0.5** | .581 | 0.66 | **.571** (.597 .541 .575) | **.585** | no (TSTR < .60) |
- First GPT sample set with a clear TSTR gain (+7 points over chance) AND no shortcut
  (within-set .585, below real .63). Closest to the gate so far (.571 vs .60); still fails -> not run in G+B2.
- Same token-only GPT at w=0.5 gave TSTR .508 -> the gain comes from conditioning at every position.
- Next: more data (OpenBMI/Cho2017) + larger GPT on HPC with cond=every; w fixed at 0.5.

## 2026-11-24: Exp 6 - DOWNSTREAM test of every generator version (PRE-REGISTERED before running)
Prompted by M3 feedback: judge generators by downstream accuracy, not intermediate metrics.
New primary gate for all generator work: G+B2 vs B2 accuracy on held-out subjects.
Setup = Exp 3 recipe: 15 held-out PhysioNet subjects (never seen by tokenizer/GPT/pretrained
EEGNet), calibration = first k trials/class (chronological), test = rest, EA on calibration only,
k in {5, 10}, seeds 0-2, IV-2a untouched. B2 = pretrained EEGNet, 50 ep, lr 1e-4.
Augmented methods = same pretrained EEGNet fine-tuned on real + synthetic (real up-weighted to equal
total weight, 20 ep, lr 1e-4, batch 64). Synthetic sources (all reported):
  classical aug + B2 (control, 100/class), VAE G0+B2 (frozen Day-2 config: posterior, ft 100, M 200),
  t7 GPT w=0, t7+margin w=0, t7+margin w=1, every+margin w=0, every+margin w=0.5 (GPT: 100/class,
  context = one random calibration trial of the subject).
Stats: per-subject mean over seeds, Wilcoxon vs B2 per k, better/worse counts; uncorrected (exploratory).
The best GPT version by mean G+B2 - B2 at k=10 goes to the single IV-2a Day-2 test.

### Exp 6 results (downstream; 15 held-out PhysioNet subjects, 3 seeds; Wilcoxon vs B2, uncorrected)
| method | k=5 acc | vs B2 (better/worse) | k=10 acc | vs B2 (better/worse) |
|---|---|---|---|---|
| B2 | .768 | - | .772 | - |
| classical aug + B2 (control) | .767 | -.001 (5/6, p=.69) | .772 | -.001 (5/6, p=.96) |
| VAE G0 + B2 | .738 | -.031 (4/11, p=.020) | .748 | -.025 (6/8, p=.20) |
| t7 GPT w=0 + B2 | .747 | -.021 (4/11, p=.017) | .750 | -.022 (4/8, p=.050) |
| margin w=0 + B2 | .747 | -.021 (4/11, p=.018) | .748 | -.024 (4/10, p=.035) |
| margin w=1 + B2 | .741 | -.027 (1/11, p=.003) | .745 | -.027 (3/11, p=.014) |
| every w=0 + B2 | .749 | -.019 (3/10, p=.039) | .749 | -.023 (3/10, p=.039) |
| every w=0.5 + B2 | .748 | -.020 (3/11, p=.028) | .750 | -.022 (4/10, p=.038) |
- **Every generator lowers downstream accuracy by 2-3 points**; classical augmentation (same recipe) is
  neutral, so the loss comes from the synthetic trials, not the mixing recipe.
- The intermediate-metric gains (TSTR .51 -> .571, shortcut removed, likelihood class. .505 -> .595)
  did NOT translate into downstream gains: all GPT versions are within 0.6 points of each other.
  This directly answers the M3 feedback.
- Selection for the Day-2 test (rule above): t7 GPT w=0 and every w=0.5 tie exactly at k=10
  (-.02214); tie broken (decided now, before Day 2) by k=5 -> every w=0.5 (-.0204 vs -.0211).

## 2026-11-24: PRIMARY TEST on IV-2a Day 2 (PRE-REGISTERED before opening Day 2)
Method G1B2 = PhysioNet-pretrained EEGNet fine-tuned on k real + 200 GPT samples (100/class; GPT = t7,
label at every position + margin, guidance w=0.5; context = one random aligned calibration trial;
real up-weighted to equal total weight; 20 ep, lr 1e-4, batch 64). Single frozen config chosen on
held-out PhysioNet subjects only (Exp 6); no IV-2a tuning. EA fitted on calibration trials only.
k = 10 only, seeds 0-4 (same as all baselines), 9 subjects, run once.
Primary test: per-subject mean accuracy, G1B2 vs B2 (existing frozen test_B2.csv, k=10), two-sided
Wilcoxon signed-rank, alpha .05. Success criterion: G1B2 significantly better than B2.
Expectation stated in advance (from Exp 6): G1B2 ~2 points BELOW B2.

### PRIMARY TEST RESULT (IV-2a Day 2, k=10, 9 subjects x 5 seeds; run once)
| subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| B2 | .921 | .651 | .962 | .665 | .586 | .679 | .726 | .947 | .771 | **.768** |
| G1B2 (GPT + B2) | .932 | .658 | .976 | .612 | .574 | .686 | .747 | .932 | .686 | **.756** |
- G1B2 - B2 = -1.2 points; 5 subjects better, 4 worse; Wilcoxon p = .65 -> **primary criterion NOT met**.
- kappa .51 vs .54; share of B0->B3 gap closed (median) 63% vs 72%. Same level as VAE G0+B2 (.756).
- Consistent with the pre-stated expectation and with Exp 6 (held-out PhysioNet: -2.2 points):
  the downstream gate on held-out subjects predicted the Day-2 outcome.
- Small gains on 5 subjects (+0.7 to +2.1) are outweighed by large losses on subjects 4 and 9 (-5.3, -8.5).

## 2026-11-24 evening: more pre-training subjects (post-primary; all later Day-2 looks are EXPLORATORY)
- 1-subject checks before the full download:
  - Lee2019_MI (OpenBMI): 62 ch @1000 Hz, 4-s imagery, std 9.8 uV (PhysioNet 24.5), FCz missing ->
    spherical-spline interpolation (corr with FC1 .97). Using offline + online imagery runs
    (4 x 100 trials/subject, 54 subjects, ~21.6k trials, ~2x PhysioNet imagery+executed).
  - Cho2017: DROPPED. std 136-190 uV even after average reference, and power in the first/last 0.5 s
    is 1.5-2.5x the middle (edge artefacts from MOABB's zero-buffer trial stacking); imagery is only 3 s.
- New data are used ONLY to pre-train the generator (tokenizer/GPT). Evaluation stays on the same
  15 held-out PhysioNet subjects (Exp 6 downstream test).
- OpenBMI result: 54/54 subjects, 21,600 trials (200 L / 200 R each), per-subject std 3.8-12.4 uV;
  ERD sanity: 48/54 subjects with expected lateralization, median d = +0.49. The fixed t7 tokenizer
  (PhysioNet-trained) reconstructs OpenBMI with R^2 .523 (held-out PhysioNet .568) -> reused as is.
- Combined token set physionet_all+lee2019: 148 training subjects, 30,050 trials, 15.4M tokens (3.6x).
  Held-out set unchanged (same 15 PhysioNet subjects; extra-dataset subjects always train).

## Exp 7 (PRE-REGISTERED): more subjects x larger GPT, judged downstream (runs on NYU CloudBurst A100)
GPT (label at every position) pre-trained on physionet_all+lee2019 t7 tokens, sizes small/medium/large
(0.9M / 2.9M / 6.8M), 30 epochs, lr 1e-3, batch 32, seed 0; same margin fine-tune (lam .05, 6 ep).
Primary metric: Exp 6 downstream test (G+B2 vs B2, 15 held-out PhysioNet subjects, k=5 and 10, seeds 0-2),
w in {0, 0.5}; all sizes reported. Comparison point: PhysioNet-only small every-GPT (k=10 -.022 vs B2).
A version goes to an EXPLORATORY IV-2a Day-2 run only if its k=10 mean G+B2 - B2 > 0 here.

### Exp 7 result: small (run on the laptop GTX 1650; CloudBurst had no free A100s on 2026-11-24)
- Deviation: batch 16 (laptop default, same as the PhysioNet-only every-GPT it is compared to), not 32.
- Pre-training (148 subj, 15.4M tokens): held-out val 6.045 nats/token (PhysioNet-only 6.143);
  likelihood classification of held-out trials .632 (PhysioNet-only .578). Better generator model.
- Margin fine-tune: held-out likelihood acc .632 -> .597 (train .87) -> overfits the training subjects.
- Downstream (pre-registered primary metric, margin checkpoint):
  | k | B2 | w=0 | w=0.5 |
  | 5 | .768 | .747 (-.022, 2/11 better/worse, p=.025) | .745 (-.024, 2/11, p=.023) |
  | 10 | .772 | .746 (-.027, 3/10, p=.023) | .743 (-.029, 2/11, p=.008) |
- Gate (k=10 diff > 0) NOT met -> no Day-2 run. Slightly worse than the PhysioNet-only every-GPT (-.022/-.023).
- Reading: generator-side metrics improved clearly, downstream did not -> intermediate metrics do not
  predict downstream benefit here (the decoupling the instructor warned about).

### Exp 7 result: medium (CloudBurst A100, job 43205, 2026-11-25, batch 32 as pre-registered)
- Downstream (pre-registered primary metric, margin checkpoint):
  | k | B2 | w=0 | w=0.5 |
  | 5 | .768 | .745 (-.023, 3/11 better/worse, p=.018) | .745 (-.024, 3/10, p=.017) |
  | 10 | .772 | .743 (-.029, 3/11, p=.016) | .742 (-.030, 3/12, p=.020) |
- Gate (k=10 diff > 0) NOT met -> no Day-2 run. Same as small (-.027): a 3x larger GPT does not change
  the downstream result.
- Generator side, all three sizes (best held-out val nats/token; held-out likelihood classification
  before -> after margin fine-tune): small 6.045, .632 -> .597; medium 6.079, .620 -> .578;
  large 6.104, .550 -> .584. Larger GPTs are WORSE on held-out subjects even with 15.4M tokens ->
  still data-limited; scaling the model is not the lever.

### Exp 7 result: large (CloudBurst A100, jobs 43205 + 43414, 2026-11-25)
- Job 43205 was cancelled (SIGTERM after 1h02m) with only k=5, 8/15 subjects done; checkpoints were
  complete, so only the downstream test was resubmitted (job 43414; the script resumes per subject).
  | k | B2 | w=0 | w=0.5 |
  | 5 | .768 | .745 (-.023, 2/10 better/worse, p=.019) | .748 (-.020, 3/12, p=.033) |
  | 10 | .772 | .746 (-.027, 2/12, p=.018) | .746 (-.027, 3/11, p=.014) |
- Gate NOT met -> no Day-2 run. Exp 7 complete: small/medium/large all -2.7 to -3.0 at k=10.
  Model size (0.9M -> 6.8M) improves neither held-out generator quality (it gets worse) nor downstream.

## Exp 8 (EXPLORATORY, pre-registered 2026-11-24 before running): can the extra-data GPT's samples help?
Same downstream test as Exp 6/7 (held-out PhysioNet, k=5/10, seeds 0-2). Generator: physionet_all+lee2019
small every-GPT WITHOUT margin fine-tune (held-out likelihood acc .632 vs .597 with margin), w=0, 100/class.
- A plain: mixed as Exp 6 (real and synthetic carry equal total weight).
- B filtered: per seed, keep samples the calibrated B2 assigns to the intended class (p>.5), per class at most
  the 50 most confident, at least the 5 most confident.
- C low weight: all samples, synthetic total weight = 0.25 x real total weight.
- Note: Exp 6's mixing already balances real vs synthetic weight, so "fewer samples" would change diversity
  only; C (lower synthetic weight) is the meaningful version of "do not drown the real trials".
Rule: a variant gets ONE exploratory IV-2a Day-2 run only if k=10 mean diff vs B2 > 0 AND better on >= 8/15
subjects. Experiments freeze after Exp 8 (and CloudBurst medium/large if it becomes available by Nov 26).

### Exp 8 result (laptop, 2026-11-24, 61 min)
| k | B2 | A plain (no margin) | B filtered | C low weight |
| 5 | .768 | .747 (-.022, 4/11 better/worse, p=.023) | .742 (-.026, 1/11, p=.017) | .748 (-.020, 4/9, p=.033) |
| 10 | .772 | .748 (-.024, 2/10, p=.021) | .735 (-.037, 1/12, p=.005) | .748 (-.024, 3/10, p=.009) |
- B2 assigns only .55-.56 of the samples to their intended class (chance .50) -> samples carry little class info.
- Gate NOT met for any variant -> no Day-2 run. Experiments FROZEN (CloudBurst medium/large only if available by Nov 26).
- Readings: (1) dropping the margin fine-tune does not help downstream despite better likelihood acc;
  (2) confidence filtering HURTS more: kept samples are those B2 already agrees with, so they add no new
  information and reinforce B2's own errors; (3) cutting synthetic weight 4x gives the same loss, so the
  harm is not simply real data being outweighed; classical augmentation under the identical recipe was
  neutral (Exp 6), so the recipe itself is not the cause.

## Exp 9 (pre-registered 2026-11-25 before running; post-primary, so any Day-2 look is EXPLORATORY)
Diagnosis from Exp 8: B2 assigns only 55% of samples to their intended class. In Exp 6-8 each sample
continued a RANDOM calibration trial (either class) -> the subject-level signal the GPT copies best
(subject context effect .025 nats/token vs class effect .001) came from the wrong class half the time.
Held-out PhysioNet (15 subj), k=5/10, seeds 0-2 (scripts/exp9_downstream.py):
- (a) same-class context: each sample continues a real calibration trial of its own class.
- Pre-trained regime: B2, G(same)+B2, B2+ (EEGNet pre-trained on PhysioNet + OpenBMI, same recipe,
  scripts/pretrain_eegnet_plus.py, seeds 0-4), G(same)+B2+.
- Scratch regime: B0 (300 ep), Classical+B0 and G(same)+B0 (100/class, 150 ep, equal-weight mix).
Rules (fixed now):
- Generator claim: G(same)+X beats its reference X at k=10 with mean diff > 0 and >= 8/15 better.
- B2+ claim: B2+ > B2 at k=10, mean diff > 0, >= 8/15 better.
- Any passing method gets ONE exploratory IV-2a Day-2 run (k=10, seeds 0-4), reported as exploratory.
- Known caveat: B2 and B2+ both early-stop on the same 15 held-out PhysioNet subjects used here
  (as in Exp 6); the IV-2a run has no such overlap.

### Exp 9 result (held-out PhysioNet, 15 subj x 3 seeds)
| method | k=5 | k=10 | k=10 vs ref (better/worse, p) |
| B2 | .768 | .772 | |
| G(same)+B2 | .747 | .752 | -.020 vs B2 (5/8, p=.054) |
| B2+ (PhysioNet+OpenBMI) | .746 | .745 | -.027 vs B2 (7/7, p=.18) -> FAILS |
| G(same)+B2+ | .725 | .732 | -.013 vs B2+ (4/9) |
| B0 scratch | .515 | .540 | |
| Classical+B0 | .558 | .598 | +.058 vs B0 (10/5, p=.14) |
| G(same)+B0 | .544 | .590 | **+.050 vs B0 (9/5, p=.069)** -> PASSES the pre-registered rule |
- B2+ pre-training: held-out val acc .765-.771 (B2 .770-.795): OpenBMI does not help on PhysioNet people.
- Same-class context removes most of the harm only partially in the pre-trained regime (-2.0 vs -2.4).
- Scratch regime: GPT samples help (+5.0 points), on par with classical augmentation (+5.8).
- Per rule: ONE exploratory IV-2a Day-2 run of G(same)+B0 (method G1B0 in calibgen/methods.py:
  single fixed config, no IV-2a tuning), k=10, seeds 0-4, compared with frozen B0 (.618) and B1 (.646).

### EXPLORATORY IV-2a Day-2 result: G1B0 (GPT samples, scratch EEGNet), k=10, 9 subj x 5 seeds (run once)
| subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | mean | kappa |
| B0 | .646 | .521 | .681 | .561 | .519 | .522 | .557 | .872 | .682 | .618 | .24 |
| B1 classical | .660 | .500 | .835 | .574 | .564 | .533 | .593 | .917 | .635 | .646 | .29 |
| G1B0 (GPT) | .707 | .478 | .836 | .481 | .493 | .551 | .586 | .885 | .801 | **.646** | .29 |
- vs B0 +2.9 points (6/3 better/worse, p=.36); vs B1 +0.1 (4/5, p=.73); vs VAE G0 +4.9 (7/2, p=.13);
  vs B2 -12.1. Direction matches held-out PhysioNet (+5.0 vs B0, on par with classical).
- B1's config was tuned on IV-2a Day 1; G1B0 used a single config fixed on PhysioNet (no IV-2a tuning).
- Conclusion: in the scratch regime the GPT generator gives a classical-augmentation-sized gain and
  clearly beats the VAE generator; it does not add on top of a pre-trained decoder. Not significant (n=9).

## Exp 10 (pre-registered 2026-11-25 before running): fix A - tokenizer that keeps mu/beta power
Evidence: t7 keeps only 56% of mu/beta power and its reconstructions train worse than real trials
(TSTR .655 vs .703) -> ceiling for any GPT on t7 tokens. t7 was trained with MSE only (spec weight 0).
- t9 / t10 = t7 config (g8, n_q 4, 512 tok/trial, 60 ep) + per-channel mu (8-13) and beta (13-30 Hz)
  log-power MSE, weight 0.1 / 0.3. Choose by held-out probe on reconstructions; GATE: probe >= .725
  (t7 .715) else stop (documented as "tokenizer is not the bottleneck").
- Winner: re-tokenize PhysioNet(all)+OpenBMI, GPT small cond=every, 30 ep, no margin (as Exp 9 generator).
- Downstream: identical to Exp 9 (scripts/exp9_downstream.py, same-class context, w=0), held-out PhysioNet.
- Success: G(same)+B0 gain vs B0 at k=10 larger than Exp 9's +5.0, or G(same)+B2 diff vs B2 >= 0
  with >= 8/15 better. Either -> ONE exploratory IV-2a Day-2 run of that regime (k=10, seeds 0-4).

### Exp 10 result: tokenizer gate FAILED -> stopped before GPT (as pre-registered)
| tag | band weight | R^2 | mu/beta power kept | lat d (orig .80) | probe on recon (orig .788) |
| t7 | 0 | .568 | 56% | .70 | .715 |
| t9 | 0.1 | .543 | 71% | .70 | .704 |
| t10 | 0.3 | .450 | 77% | .62 | .678 |
- The band loss restores mu/beta POWER (56% -> 77%) but class information goes DOWN (probe .715 -> .678,
  lateralization .70 -> .62): the tokenizer adds generic rhythm power, not the left/right asymmetry.
- Conclusion: total band power is not the bottleneck; the class-relevant part is the small hemispheric
  difference, which a generic reconstruction loss does not target. Tokenizer t7 stays.

## Exp 11 = option D (pre-registered 2026-11-25 before any Dreyer2023 data was downloaded or looked at)
Goal: confirm (or refute) the scratch-regime finding of Exp 9 (+5.0 vs B0 on 15 held-out PhysioNet subjects,
p=.069; IV-2a exploratory +2.9, p=.36) on a NEW, larger population never seen by any model.
- Data: MOABB Dreyer2023 (87 subjects, left/right hand imagery). Same preprocessing as all datasets (22 IV-2a
  channels, missing ones spherical-spline interpolated as for OpenBMI; 4-40 Hz, 0-4 s, 128 Hz, uV).
  Used ONLY for evaluation; no model is trained or tuned on it. Subjects that fail loading are reported.
- Protocol identical to Exp 9 scratch regime (scripts/exp9_downstream.py code path, unchanged configs):
  calibration = first k trials/class in chronological order, test = all remaining trials; EA on calibration only;
  k=10 (primary) and k=5; seeds 0-2; generator = physionet_all+lee2019 small every-GPT, w=0, same-class context,
  100/class. Methods: B0, Classical+B0, G(same)+B0 (and B2, G(same)+B2 for completeness).
- PRIMARY TEST (one test, fixed now): G(same)+B0 vs B0 at k=10, per-subject mean over seeds, two-sided Wilcoxon,
  alpha .05. Secondary (reported, not claimed): G(same)+B0 vs Classical+B0; k=5; the B2 regime.

## Exp 12 = option C (pre-registered 2026-11-25 before running): classifier-feedback fine-tuning of the GPT
Diagnosis: B2 reads the intended class in only 55-56% of samples; likelihood training models the subject
(context effect .025 nats/token) far more than the class (.001). C rewards class content directly.
- Start: physionet_all+lee2019 small every-GPT (no margin). Rounds r=1..3: generate N=4,000 samples/round
  (w=0, same-class context drawn from TRAINING subjects only; 15 held-out PhysioNet subjects never used);
  score each with a FILTER classifier of a different family than the test decoder: pooled CSP(6)+LDA (pyriemann/mne CSP)
  trained on real aligned training-subject trials; keep the samples whose filter probability for the
  intended class is in the top 30%; fine-tune the GPT on kept samples (as single-trial sequences with their
  class) mixed 1:1 with real training sequences (to stay realistic), 1 epoch, lr 1e-4.
- Stop early if a round raises the within-set EEGNet accuracy (shortcut check, 1,000 samples) above .80.
- Evaluation: the Exp 9 downstream test (15 held-out PhysioNet subjects, k=5/10, seeds 0-2) with the final
  round's checkpoint, same-class context, w=0, both regimes.
- Success: G(same)+B2 - B2 at k=10 > 0 with >= 8/15 subjects better -> ONE exploratory IV-2a Day-2 run of
  G1B2 with this generator (k=10, seeds 0-4), reported as exploratory (the primary test is used up).
  Also reported: scratch regime vs Exp 9 (+5.0).

### Exp 12 (option C) result (CloudBurst A100, job 43434, 17 min)
Generator side (4,000 samples/round scored by the CSP+LDA filter; filter reads held-out real trials at .685):
| round | p(intended) | filter correct | within-set EEGNet | held-out likelihood acc |
| 0 (start) | .553 | .642 | .565 | .632 |
| 1 | .566 | .672 | .650 | .622 |
| 2 | .574 | .698 | .655 | .610 |
| 3 (final) | .579 | .692 | .590 | .608 |
- Feedback raised class content as judged by the filter (.642 -> .692) without shortcut cues (within-set
  <= .655, stop rule .80 never triggered); held-out likelihood classification fell slightly (.632 -> .608).
Downstream (15 held-out PhysioNet subjects, final checkpoint fb3, same-class context, w=0):
| k | B2 | G(same)+B2 | B0 | Classical+B0 | G(same)+B0 |
| 5 | .768 | .740 (-.029, 4/11, p=.013) | .516 | .548 (+.032, 9/4, p=.16) | .568 (+.052, 10/5, p=.047) |
| 10 | .772 | .745 (-.027, 3/12, p=.026) | .540 | .622 (+.082, 10/4, p=.024) | .584 (+.044, 10/5, p=.13) |
- Success rule (G+B2 - B2 > 0 at k=10, >= 8/15 better) NOT met -> no Day-2 run.
- Scratch regime unchanged within noise (+4.4 at k=10 vs +5.0 in Exp 9; +5.2 at k=5, p=.047).
- Note: Classical+B0 (no generator involved) gives .622 here vs .598 on the laptop in Exp 9 with the same
  seeds -> GPU/hardware nondeterminism of ~2 points per method on this test; differences of that size
  between runs on different machines are not interpretable.
- Conclusion: even with the class signal rewarded directly, the samples do not help the pre-trained decoder.

### Exp 11 (option D) result: Dreyer2023, k=10 (laptop GTX 1650; HPC job 43446 was cancelled by the system)
- Data: 86/87 subjects (subject 41 excluded by the standard amplitude check, 249 uV), 20,552 trials;
  P1, P2, POz interpolated. No model was trained or tuned on these data.
| method | acc (k=10) | vs reference | better/worse | Wilcoxon p |
| B0 | .580 | | | |
| Classical+B0 | .608 | +2.8 vs B0 | 56/30 | .0005 |
| **G(same)+B0** | **.608** | **+2.8 vs B0** | **58/28** | **.0004** |
| G(same)+B0 vs Classical+B0 | | +0.0 | 44/40 | .59 |
| B2 | .727 | | | |
| G(same)+B2 | .723 | -0.3 vs B2 | 34/50 | .034 |
- PRIMARY TEST (pre-registered): G(same)+B0 vs B0 at k=10: +2.8 points, 58/28 subjects better, p=.0004 -> MET.
  The scratch-regime benefit of the GPT generator is confirmed on 86 new people from an unseen dataset;
  it equals classical augmentation (no difference, p=.59).
- Pre-trained regime: the generator still does not help B2 (-0.3, 34/50, p=.034), consistent with Exp 6-12.
- k=5 (secondary, exploratory - not pre-registered as a decision):
| method | acc (k=5) | vs reference | better/worse | Wilcoxon p |
| B0 | .552 | | | |
| Classical+B0 | .561 | +0.9 vs B0 | 40/46 | .215 |
| G(same)+B0 | .570 | +1.8 vs B0 | 53/32 | .005 |
| G(same)+B0 vs Classical+B0 | | +0.9 | 55/31 | .022 |
| B2 | .718 | | | |
| G(same)+B2 | .718 | -0.0 vs B2 | 37/48 | .744 |
  With only 5 trials/class the generator still helps the scratch decoder, while classical augmentation
  no longer does; G+B0 beats Classical+B0 here (p=.022, secondary, uncorrected). B2 is unaffected.

## Exp 13 = very low calibration (pre-registered 2026-11-25, before running any k<5 condition)
Motivation: on Dreyer2023 the generator's advantage over classical augmentation grew as k fell (k=10: tie;
k=5: +0.9, p=.022, secondary). B2 has never been helped (k=5/10). Question: does generation help the
pre-trained decoder when real calibration data are extremely scarce?
- Data/protocol: identical to Exp 11 (Dreyer2023, 86 subjects, scripts/exp9_downstream.py --eval dreyer2023
  --no-plus, unchanged configs, same generator, w=0, same-class context, 100/class, seeds 0-2), with
  k=2 (primary) and k=3 trials per class (first k in chronological order; test = all remaining trials).
- PRIMARY TEST (one test, fixed now): G(same)+B2 vs B2 at k=2, per-subject mean over seeds, two-sided
  Wilcoxon, alpha .05; success = positive mean difference AND p<.05.
  Secondary (reported, not claimed): k=3; G(same)+B0 vs B0; G(same)+B0 vs Classical+B0.
- Where: CloudBurst A100 (job hpc/exp13_job.sbatch) is the primary run. A laptop run with the same
  command is started in parallel as a backup; it is used for the decision ONLY if the HPC job does not
  complete. Both are reported if both finish (hardware nondeterminism ~2 points, see Exp 12).
- No IV-2a data are used.

### Exp 13 BACKUP run (laptop GTX 1650) - finished first; decision waits for HPC job 43618 per pre-registration
| k | B2 | G(same)+B2 vs B2 | B0 | Classical+B0 vs B0 | G(same)+B0 vs B0 |
| 2 | .706 | .710, +0.4, 51/34, p=.150 | .522 | .521, -0.1, 36/47, p=.124 | .536, +1.4, 48/36, p=.106 |
| 3 | .709 | .714, +0.5, 46/33, p=.089 | .531 | .536, +0.5, 46/40, p=.863 | .546, +1.5, 48/36, p=.106 |
- First condition where G+B2 is above B2 on average (more subjects better than worse), but not significant.

### Exp 13 PRIMARY run (CloudBurst A100, job 43618, 66 min; 86/87 subjects, subject 41 excluded as before)
| k | B2 | G(same)+B2 vs B2 | B0 | Classical+B0 vs B0 | G(same)+B0 vs B0 |
| 2 | .706 | .710, +0.4, 47/38, p=.208 | .522 | .518, -0.4, 34/51, p=.027 | .532, +1.1, 46/39, p=.328 |
| 3 | .709 | .714, +0.5, 48/35, p=.062 | .531 | .538, +0.7, 43/43, p=.843 | .545, +1.5, 42/44, p=.481 |
- PRIMARY TEST (G(same)+B2 vs B2 at k=2): +0.4 points, 47/38, p=.208 -> NOT MET.
- Agrees with the laptop backup (+0.4, p=.15) to within hardware noise.
- Secondary: at very low k the sign on B2 turns positive for the first time (k=2/3, both machines), but
  the effect is < 1 point and not significant. Classical augmentation no longer helps (k=2: -0.4, p=.027
  worse). The scratch-regime gain shrinks at k<5 (+1.1 to +1.5, n.s.): with 2-3 real trials, B0 is near chance.
- Conclusion: generation does not measurably help the pre-trained decoder even with 2 trials/class.
  Experiments frozen 2026-11-26.

## Exp 14 = subject-adapted generator (pre-registered 2026-11-26, before any adapted run beyond a 1-subject smoke test)
Diagnosis (Exp 6-13): B2 already holds the population-level knowledge; the GPT samples are mostly generic,
so they add little. Exp 14 gives the generator the target person's own detail.
- Method: per test subject, a fresh copy of the base GPT (physionet_all+lee2019 small every, w=0) is
  fine-tuned on that subject's k calibration trials ONLY (same-class pairs [c, A, c, B], A != B; AdamW
  lr 1e-4, batch 8, wd .1, grad clip 1), then generates 100/class with same-class context as in Exp 9.
  New methods G(adapt)+B2 and G(adapt)+B0 use the unchanged G(same) recipes. Code: scripts/exp9_downstream.py
  --adapt-steps; job hpc/exp14_job.sbatch (CloudBurst). No test trials are used for adaptation.
- DEV (15 held-out PhysioNet subjects, k=10, seeds 0-2): adapt-steps in {50, 200}. Rule fixed now: choose
  the value with the larger mean G(adapt)+B2 - B2. The Dreyer confirmation runs whatever the dev result.
- PRIMARY TEST (one test): Dreyer2023, 86 subjects, k=10, G(adapt)+B2 vs B2, per-subject mean over seeds,
  two-sided Wilcoxon; success = positive mean difference AND p<.05.
  Secondary (reported, not claimed): G(adapt)+B2 vs G(same)+B2; G(adapt)+B0 vs B0 and vs G(same)+B0.
- If CloudBurst cancels the job, the same commands are re-run (on HPC or the laptop); no other changes.
- No IV-2a data are used.

### Exp 14 result (CloudBurst A100, job 43922, ~4.5 h)
DEV (15 held-out PhysioNet, k=10): G(adapt)+B2 - B2 = -2.2 (50 steps) vs -2.3 (200 steps) -> rule chose 50.
CONFIRM (Dreyer2023, 86 subjects, k=10, 50 steps):
| method | acc | vs reference | better/worse | Wilcoxon p |
| B2 | .727 | | | |
| G(same)+B2 | .723 | -0.4 vs B2 | 28/54 | .006 |
| G(adapt)+B2 | .720 | -0.6 vs B2 | 25/61 | .0003 |
| B0 | .580 | | | |
| Classical+B0 | .610 | +3.0 vs B0 | 56/29 | .0004 |
| G(same)+B0 | .608 | +2.9 vs B0 | 57/28 | .001 |
| G(adapt)+B0 | .621 | +4.1 vs B0 | 55/30 | .0002 |
| G(adapt)+B2 vs G(same)+B2 | | -0.2 | 32/51 | .033 |
| G(adapt)+B0 vs G(same)+B0 | | +1.2 | 47/37 | .147 |
| G(adapt)+B0 vs Classical+B0 | | +1.1 | 50/34 | .022 |
- PRIMARY TEST (G(adapt)+B2 vs B2): -0.6, 25/61 -> NOT MET (slightly but consistently harmful).
- Exp 11 numbers re-ran within ~0.2 points on the A100 (G(same)+B0 +2.9 vs +2.8; B2 identical .727).
- Secondary: adaptation gives the best scratch-regime result so far (+4.1) and edges classical
  augmentation (+1.1, p=.022, uncorrected), but does not help the pre-trained decoder.

## Exp 15 = diffusion generator (pre-registered 2026-11-26, before training; only a 200-step smoke run so far)
Rationale: the token route is capped by the tokenizer (TSTR on t7 reconstructions .655 vs real .703).
A continuous generator avoids that cap and completes the generator comparison (VAE G0, GPT, diffusion).
- Model: calibgen/diffusion.py, class-conditional 1-D U-Net on Euclidean-aligned raw trials (22 x 512),
  cosine schedule, v-prediction, classifier-free guidance (10% class dropout), EMA .999, DDIM 50 steps.
  Trained 60k steps, batch 128, lr 2e-4 on the GPT's training population (PhysioNet training subjects,
  all runs, + OpenBMI; data/processed/diff_train.npz). Held-out PhysioNet subjects: validation loss only.
- Generation per test subject: SDEdit from a same-class calibration trial (analogue of the GPT's same-class
  context), 100/class. Methods G(diff)+B2 / G(diff)+B0 use the unchanged G(same) recipes.
- DEV (15 held-out PhysioNet, k=10, seeds 0-2): strength {0.5, 0.8} x guidance {1, 2}; rule fixed now:
  choose the config with the largest mean G(diff)+B2 - B2. The Dreyer confirmation runs whatever the dev result.
- PRIMARY TEST (one test): Dreyer2023, 86 subjects, k=10, G(diff)+B2 vs B2, two-sided Wilcoxon on per-subject
  means; success = positive mean difference AND p<.05. Secondary: G(diff)+B0 vs B0, vs Classical+B0, vs G(same).
- Job hpc/exp15_job.sbatch (CloudBurst). If cancelled, it is resubmitted unchanged (finished steps are skipped).
- No IV-2a data are used. After Exp 15, experiments are frozen regardless of the result.

### Exp 15 result (CloudBurst A100, job 44114; values transcribed from burst_44114.out)
Training: 60k steps in 41 min; EMA val loss on held-out PhysioNet subjects 0.7049 (train 0.7032): no overfitting.
DEV (15 held-out PhysioNet, k=10), G(diff)+B2 - B2 / G(diff)+B0 - B0:
| strength | guidance | vs B2 | vs B0 |
| 0.5 | 1 | +0.5 (6/4, p=.108) | +4.5 (11/4, p=.033) |
| 0.5 | 2 | +0.5 (6/4, p=.235) | +5.6 (12/3, p=.010) |
| 0.8 | 1 | -0.3 (5/7, p=.580) | +6.2 (10/5, p=.061) |
| 0.8 | 2 | -0.3 (6/6, p=.692) | +6.8 (9/5, p=.048) |
Rule -> strength 0.5, guidance 1 (exact dev values: +0.54 vs +0.45 for guidance 2; not a tie).
CONFIRM (Dreyer2023, 86 subjects, k=10):
| method | acc | vs reference | better/worse | Wilcoxon p |
| B2 | .727 | | | |
| G(same)+B2 | .723 | -0.4 vs B2 | 28/54 | .005 |
| **G(diff)+B2** | **.729** | **+0.2 vs B2** | **50/34** | **.022** |
| B0 | .580 | | | |
| Classical+B0 | .609 | +3.0 vs B0 | 57/29 | <.001 |
| G(same)+B0 | .608 | +2.8 vs B0 | 57/28 | .001 |
| G(diff)+B0 | .607 | +2.7 vs B0 | 62/23 | <.001 |
- PRIMARY TEST (G(diff)+B2 vs B2): +0.2 points, 50/34, p=.022 -> MET (positive mean and p<.05).
- First generator in the project that does not hurt the pre-trained decoder; the effect is small (+0.2 points)
  but consistent across subjects. Continuous generation (no tokenizer) turns the GPT's -0.4 into +0.2,
  consistent with the tokenizer-ceiling explanation.
- Scratch regime: equal to the GPT and classical augmentation (+2.7), most consistent (62/23).
- Secondary (from exp15_dreyer.json, per-subject means, Wilcoxon, uncorrected):
  G(diff)+B2 vs G(same)+B2: +0.65, 62/23, p=.0001 (diffusion clearly better than the GPT on top of B2)
  G(diff)+B0 vs G(same)+B0: -0.16, 49/37, p=.67 (no difference from scratch)
  G(diff)+B0 vs Classical+B0: -0.26, 44/40, p=.92 (no difference from scratch)
  Primary re-computed from the JSON: +0.25, 50/34, p=.0216 (matches burst_44114.out).
- Experiments are now frozen (as pre-registered).

## Exp 16 = diffusion follow-up (pre-registered 2026-11-26, AFTER seeing Exp 15; added after the planned freeze)
Disclosure: Exp 15 was pre-registered as the last experiment. Exp 16 was added after its result, at the
team's request, because the dev data pointed to a direction never tested. Exp 15 stays the primary
pre-registered diffusion result; Exp 16 is reported as a follow-up, whatever its outcome.
Motivation: on dev, lower SDEdit noise helped B2 (strength .5: +0.5; .8: -0.3), and values < .5 were never
tried; the v1 model's validation loss was still falling slightly at 60k steps.
- Models: diffusion_v1 (Exp 15, 7.3M params, unchanged) and diffusion_v2 (same code, base width 128,
  26.5M params, 80k steps, batch 128, lr 2e-4, same training data).
- DEV (15 held-out PhysioNet, k=10, seeds 0-2, guidance 1): {v1, v2} x strength {0.2, 0.35}; rule fixed
  now: choose the setting with the largest mean G(diff)+B2 - B2. Dreyer runs whatever the dev result.
- PRIMARY TEST (one test): Dreyer2023, 86 subjects, k=10, G(diff)+B2 vs B2, two-sided Wilcoxon on
  per-subject means; success = positive mean difference AND p<.05. Also reported (secondary): vs the
  Exp 15 setting (v1, strength .5) via G(diff)+B2 - B2 in each run, and the scratch regime.
- Job hpc/exp16_job.sbatch (CloudBurst). No IV-2a data. After Exp 16, experiments are frozen.
- Decision rule for what follows Exp 16 (fixed 2026-11-26, before its result): if G(diff)+B2 - B2 on Dreyer
  is > +1.0 point with p<.05 -> one final pre-registered experiment (per-user adaptation of the diffusion
  model) by Sunday 2026-11-29; otherwise freeze. Hard stop for experiments: Sunday night either way.

### Exp 16 result (CloudBurst A100, job 44346; numbers verified against exp16_*.json)
Training diffusion_v2 (26.5M params, 80k steps, 83 min): EMA val loss .6906 (train .6859) vs v1 .7049.
DEV (15 held-out PhysioNet, k=10, guidance 1), G(diff)+B2 - B2 / G(diff)+B0 - B0:
| model | strength | vs B2 | vs B0 |
| v1 | 0.2 | +0.9 (8/3, p=.044) | +4.8 (9/4, p=.023) |
| v1 | 0.35 | +0.9 (7/2, p=.020) | +6.0 (13/1, p=.002) |
| v2 | 0.2 | +0.7 (8/3, p=.081) | +4.1 (9/5, p=.041) |
| v2 | 0.35 | +0.7 (7/3, p=.058) | +4.8 (10/4, p=.014) |
Rule -> v1, strength 0.35. Note: the two v1 settings are an exact tie (0.008966183574879223 vs ...232,
a floating-point difference); max() picked 0.35 by rounding noise, i.e. effectively at random between
two equal settings. The larger model had lower loss but was not better downstream.
CONFIRM (Dreyer2023, 86 subjects, k=10, v1, strength 0.35):
| method | acc | vs reference | better/worse | Wilcoxon p |
| B2 | .727 | | | |
| G(same)+B2 | .723 | -0.4 vs B2 | 28/54 | .006 |
| **G(diff)+B2** | **.729** | **+0.3 vs B2** | **52/30** | **.003** |
| B0 | .580 | | | |
| Classical+B0 | .609 | +2.9 vs B0 | 55/30 | <.001 |
| G(same)+B0 | .608 | +2.8 vs B0 | 56/29 | .001 |
| G(diff)+B0 | .593 | +1.3 vs B0 | 55/31 | .009 |
- Secondary (from the JSON): G(diff)+B2 vs G(same)+B2 +0.67, 61/24, p=.0001; G(diff)+B0 vs Classical+B0
  -1.6, 32/53, p=.008 (at this low noise, diffusion is worse than classical augmentation from scratch).
- PRIMARY TEST (G(diff)+B2 vs B2): +0.27 points, 52/30, p=.0032 -> MET. Replicates Exp 15 (+0.25, 50/34,
  p=.022) with lower noise: same size, slightly more consistent.
- Lower noise keeps samples close to the user's real trial: marginally better for B2, clearly worse for
  the scratch decoder (+1.3 vs +2.7 at strength .5), which needs more varied samples.
- Pre-committed follow-up rule (> +1.0 point on B2 -> one more experiment): NOT reached (+0.3) -> freeze.
- Exp 17 data download (job 44357): cancelled by the system (SIGTERM) 22 min into the first dataset
  (Yang2025); not resubmitted because the follow-up rule was not reached.
EXPERIMENTS FROZEN 2026-11-27.

### Exp 17 data quality rule (fixed 2026-11-27, before any new dataset was inspected beyond the download log)
Observation in the Wang2026 download log: per-subject std 100-190 uV after 4-40 Hz filtering (other datasets
10-25 uV; Cho2017 was dropped for 136-190 uV); two subjects rejected (732, 1,060 uV).
Rule for every new dataset (Wang2026, GuttmannFlury2025, Chang2025, Forenzo2023, Yang2025): within-subject
CSP(6)+LDA, 5-fold CV on each subject's own aligned 8-30 Hz trials; a dataset is used for training only if
its median within-subject accuracy is >= .60. Datasets that fail are dropped and reported.
- Added before any quality check (2026-11-27): datasets passing the rule contribute at most 400 trials per
  subject (random, class-balanced), the OpenBMI maximum, so no single dataset dominates the training set
  (Wang2026 has 770-1,700 trials per subject).

### Exp 17 data download: outcome (2026-11-28)
- Wang2026: 30/39 subjects, 33,418 trials (6 rejected for amplitude: 202-1,520 uV or nan; 3 truncated files).
- GuttmannFlury2025, Chang2025, Forenzo2023: processed.
- Yang2025 DROPPED: MOABB 1.7.2 fetches it per subject from NEMAR (about 4 GB per subject, 51 subjects), and
  the loader's nanovolt-to-volt conversion leaves those files 1,000x too small (subject 15: 0.0044 uV), so
  every subject fails the amplitude check. Fixing the units and downloading ~200 GB did not fit the time left.
  The separately downloaded 65.6 GB figshare file was never used by MOABB.

## Exp 17 = more training data for diffusion (pre-registered 2026-11-28; EXPLORATORY, after the freeze)
Disclosure: added after the freeze, at the team's request, while the extra data were already downloading.
Reported as exploratory whatever the outcome; Exp 15/16 stay the pre-registered diffusion results.
Question: does training the same diffusion model on more people help the pre-trained decoder?
- Data: the quality rule above on Wang2026, GuttmannFlury2025, Chang2025, Forenzo2023; passing datasets are
  added to diff_train.npz with the 400-trials-per-subject cap. If none passes: no retraining, reported.
- Model: diffusion_v3 = v1 recipe unchanged (base 64, 7.3M params, 60k steps, batch 128, lr 2e-4), only the
  training data differ.
- Test settings fixed now (Exp 16 choice, no new selection): k=10, strength 0.35, guidance 1, seeds 0-2.
  v1 and v3 run in the SAME job with the same starting trials and seeds (G(diff) = v1, G(diff2) = v3).
- DEV (15 held-out PhysioNet): reported only, no decision taken from it.
- PRIMARY TEST (one test): Dreyer2023, 86 subjects, G(diff2)+B2 vs G(diff)+B2 (v3 vs v1), two-sided Wilcoxon
  on per-subject means; "more data helps" = positive mean difference AND p<.05.
  Secondary: v3 vs B2, v1 vs B2, and the scratch regime (v3 vs v1 with B0).
- Job hpc/exp17_job.sbatch (CloudBurst, resumable). No IV-2a data. Hard stop: Sunday 2026-11-29 night.

### Exp 17 result (CloudBurst A100, job 45088, one round, 03:35-05:42 UTC 2026-11-28; from burst_45088.out)
Quality rule (median within-subject CSP+LDA): Wang2026 .630 PASS (30 subj), Chang2025 .625 PASS (22),
Forenzo2023 .649 PASS (24), GuttmannFlury2025 .558 FAIL (31) -> dropped.
Training data: 47,266 trials (was 30,050): Wang 33,418 -> 11,921 after the 400/subject cap, Chang 1,780,
Forenzo 3,515; classes 23,643/23,623. diffusion_v3: 60k steps, 42 min, EMA val loss .7051 (v1 .7049).
DEV (15 held-out PhysioNet, k=10, strength .35; reported only): G(diff)+B2 (v1) +0.9 vs B2 (7/2),
G(diff2)+B2 (v3) +0.9 (8/2); v3 vs v1: B2 -0.00 (1/1, p=.65), B0 -1.42 (1/10, p=.008).
CONFIRM (Dreyer2023, 86 subjects, k=10):
| method | acc | vs reference | better/worse | Wilcoxon p |
| G(diff)+B2 (v1) | .729 | +0.3 vs B2 | 51/29 | .004 |
| G(diff2)+B2 (v3) | .729 | +0.3 vs B2 | 51/30 | .002 |
| B0 | .580 | | | |
| Classical+B0 | .610 | +3.0 vs B0 | 56/30 | <.001 |
| G(same)+B0 | .608 | +2.8 vs B0 | 56/29 | .001 |
| G(diff)+B0 (v1) | .593 | +1.3 vs B0 | 56/30 | .008 |
| G(diff2)+B0 (v3) | .594 | +1.4 vs B0 | 51/34 | .005 |
- PRIMARY TEST (v3 vs v1 on top of B2): +0.00 points, 32/35, p=.95 -> NOT MET. More training data from
  other recording setups did not change the generator (held-out loss also unchanged).
- Secondary: v3 vs v1 from scratch +0.05, 37/37, p=.68. v1 vs B2 replicated a third time (+0.3, p=.004).
EXPERIMENTS FINISHED 2026-11-28.

## Exp 18 = per-user adaptation of the diffusion model (pre-registered 2026-11-28; EXPLORATORY, after the freeze)
Disclosure: added at the team's request after Exp 17, as the last lever named in the report's future
directions (a larger model, Exp 16, and more training data, Exp 17, did not help). Reported as exploratory
whatever the outcome. Hard stop for experiments: Sunday 2026-11-29 night.
Question: does fine-tuning the diffusion model on the user's own calibration trials make its samples more
useful to the pre-trained decoder?
- Method G(dadapt): for each subject, diffusion_v1 is fine-tuned for N steps on that subject's 2k aligned
  calibration trials (all of them in every step; same v-prediction loss with 10% class dropout; AdamW lr 1e-4,
  no weight decay, grad clip 1, seed = subject id), then samples are drawn exactly as for G(diff) (strength
  0.35, guidance 1, same starting trials and seeds), then the original weights are restored. Only the
  subject's calibration trials are used; nothing from the test trials.
- DEV (15 held-out PhysioNet, k=10, seeds 0-2): N in {50, 200}. Rule fixed now: choose the N with the
  larger mean G(dadapt)+B2 - G(diff)+B2 (tie -> 50). Dreyer runs whatever the dev result.
- PRIMARY TEST (one test): Dreyer2023, 86 subjects, k=10, G(dadapt)+B2 vs G(diff)+B2 within the same run,
  two-sided Wilcoxon on per-subject means; success = positive mean difference AND p<.05.
  Secondary: G(dadapt)+B2 vs B2, and the scratch regime (G(dadapt)+B0 vs G(diff)+B0 and vs B0).
- Diagnostic: adaptation loss at the start and end of fine-tuning (logged per subject); a large drop with no
  downstream gain would point to memorizing the 20 trials.
- Job hpc/exp18_job.sbatch (CloudBurst, resumable). No IV-2a data.

### Exp 18 dev result (job 45462, 2026-11-28)
15 held-out PhysioNet subjects, k=10, seeds 0-2. Adaptation was slightly worse than no adaptation at both
step counts; no difference is significant.

| adapt steps | G(diff)+B2 vs B2 | G(dadapt)+B2 vs B2 | adapted - unadapted, B2 | adapted - unadapted, B0 |
|---|---|---|---|---|
| 50  | +0.9 (7/2, p=.020) | +0.6 (6/4, p=.072) | -0.27, 1/3, p=.20 | -1.16, 4/9, p=.28 |
| 200 | +1.0 (8/2, p=.016) | +0.8 (8/3, p=.135) | -0.18, 2/5, p=.31 | -0.63, 5/8, p=.55 |

Rule: larger mean G(dadapt)+B2 - G(diff)+B2 -> 200 steps (-0.18 vs -0.27). Dreyer runs with 200 steps.
Loss diagnostic: at 50 steps the loss barely moves (e.g. .686 -> .694, .694 -> .682); at 200 steps it
falls a little (.683 -> .647, .695 -> .668). No sign of memorizing the 20 trials, and also little sign
that the model learns much about the user in this many steps.

## Exp 19 = diffusion at very low calibration + calibration trials saved (pre-registered 2026-11-28; EXPLORATORY, after the freeze)
Disclosure: added at the team's request while Exp 18 runs on Dreyer. Written before any diffusion run at
k<10 and before any B0/B2 run at k>10. Reported as exploratory whatever the outcome. Hard stop: Sunday
2026-11-29 night. No training; diffusion_v1 is used unchanged.
Question (a): does the diffusion generator help the pre-trained decoder more when calibration is shortest?
Motivation: every diffusion test so far was at k=10, where B2 is already strong; the GPT generator at k=2/3
(Exp 13) was +0.4/+0.5 (n.s.).
- Protocol: identical to Exp 16/17 (Dreyer2023, 86 subjects, scripts/exp9_downstream.py --eval dreyer2023
  --no-plus, diffusion_v1, strength 0.35, guidance 1, same-class starting trials, 100/class, seeds 0-2),
  with k = 2 (primary), 3 and 5 trials per class (first k in chronological order; test = all the rest).
- PRIMARY TEST (one test, fixed now): G(diff)+B2 vs B2 at k=2, per-subject mean over seeds, two-sided
  Wilcoxon, alpha .05; success = positive mean difference AND p<.05.
  Secondary (reported, not claimed): k=3 and k=5; G(diff)+B0 vs B0; G(diff)+B0 vs Classical+B0.
Question (b), descriptive (no hypothesis test): how many real calibration trials is generation worth?
- Reference curves: B0 and B2 at k = 2, 3, 5 (run (a)) and k = 10, 15, 20, 30, 40 (new run, B0/B2 only,
  --baselines-only; same subjects, seeds and protocol; test = all trials after the first k, so the test set
  shrinks as k grows; smallest subject has 80 trials/class).
- For each method at its k (k = 2, 3, 5 from run (a); k = 10 from exp17_dreyer.json, the same diffusion_v1
  settings): k* = where the reference curve (mean over subjects, made monotone, linear in log k) reaches the
  method's mean accuracy; trials saved = k* - k per class; 95% CI by bootstrap over subjects (2000, seed 0).
  Methods: Classical+B0, G(same)+B0, G(diff)+B0 (reference B0); G(same)+B2, G(diff)+B2 (reference B2).
  Headline quantity, fixed now: G(diff)+B0 at k=10. Outside the measured range is reported as such (> 30 or < 0).
- Check: B2/B0 at k=10 from the new run should reproduce Exp 15-17 (.727/.580) to within hardware noise.
- Job hpc/exp19_job.sbatch (CloudBurst, resumable); analysis scripts/exp19_trials_saved.py. No IV-2a data.

### Exp 18 CONFIRM result (Dreyer2023, 86 subjects, k=10, adapt steps=200; job 45462, 99 min in total)
| method | acc | vs reference |
|---|---|---|
| B2 | .727 | |
| G(diff)+B2 | .729 | +0.3, 51/29, p=.003 (vs B2) |
| G(dadapt)+B2 | .729 | +0.3, 47/33, p=.014 (vs B2) |
| B0 | .580 | |
| Classical+B0 | .609 | +3.0, 56/29, p<.001 |
| G(same)+B0 | .608 | +2.8, 55/29, p=.001 |
| G(diff)+B0 | .593 | +1.4, 56/30, p=.007 |
| G(dadapt)+B0 | .594 | +1.4, 55/31, p=.004 |
- PRIMARY TEST (G(dadapt)+B2 vs G(diff)+B2): -0.02 points, 34/39 better/worse, p=.83 -> NOT MET.
- Secondary: scratch regime adapted vs unadapted +0.08, 47/35, p=.60 (no difference). Unadapted G(diff)+B2
  vs B2 replicated a fourth time (+0.3, p=.003).
- Conclusion: fine-tuning the diffusion model on the user's 20 calibration trials does not change its
  samples' value. With Exp 16 (larger model) and Exp 17 (more data), every generator-side lever leaves the
  B2 gain at +0.3 points.

### Exp 19 result (CloudBurst job 45568, 3 h 22 min)
(a) Diffusion at very low calibration, Dreyer2023, 86 subjects (same run; vs B2 / vs B0):
| k | B2 | G(diff)+B2 | G(same)+B2 | B0 | Classical+B0 | G(same)+B0 | G(diff)+B0 |
|---|---|---|---|---|---|---|---|
| 2 | .706 | +0.1, 47/37, p=.40 | +0.4, 47/38, p=.22 | .522 | -0.4, p=.026 | +1.1, p=.32 | -0.1, p=.32 |
| 3 | .709 | +0.2, 46/34, p=.030 | +0.5, p=.063 | .531 | +0.7, p=.89 | +1.5, p=.47 | +0.4, p=.69 |
| 5 | .718 | +0.2, 53/29, p=.018 | -0.0, p=.54 | .552 | +1.0, p=.061 | +1.7, p=.023 | +0.2, p=.64 |
- PRIMARY TEST (G(diff)+B2 vs B2 at k=2): +0.1 points, 47/37, p=.40 -> NOT MET.
- Secondary (uncorrected): k=3 and k=5 positive and p<.05 (+0.2 each). The diffusion gain on B2 does not
  grow as k falls; it stays at +0.1..+0.3 points for k = 2..10. From scratch, diffusion helps only at k=10.
  G(same) rows reproduce Exp 13 (k=2/3) and Exp 11 (k=5) to within 0.3 points.
(b) Reference curves (B2 / B0 at k = 2, 3, 5 from (a); 10..40 from --baselines-only):
| k | 2 | 3 | 5 | 10 | 15 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|---|
| B2 | .706 | .709 | .718 | .727 | .734 | .743 | .760 | .772 |
| B0 | .522 | .531 | .552 | .580 | .616 | .650 | .684 | .725 |
- Check passed: k=10 reproduces Exp 15-17 (.727 / .580).
- B2 gains ~0.15 points per real trial over k = 10..40; B0 gains ~0.7 per trial over 10..20 (B0's curve
  does not flatten by k=40). B2 with 2 trials/class (.706) equals B0 with ~35 (interpolated): pre-training
  is worth ~33 real trials per class.
Calibration trials saved (k* - k per class, 95% bootstrap CI over subjects):
| method | k=2 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| Classical+B0 | <0 | +0.6 [-0.2, 1.3] | +1.4 [0.2, 3.3] | +4.0 [2.2, 5.7] |
| G(same)+B0 (GPT) | +1.1 [<0, 2.0] | +1.3 [0.3, 2.5] | +2.6 [0.7, 5.3] | +3.7 [2.0, 5.8] |
| G(diff)+B0 | <0 | +0.3 [-0.2, 0.9] | +0.2 [-0.5, 1.1] | **+1.6 [0.3, 2.7]** (headline) |
| G(same)+B2 (GPT) | +1.2 [<0, 2.4] | +1.0 [0.3, 2.4] | -0.1 [-1.1, 1.5] | -2.7 [-5.3, -0.6] |
| G(diff)+B2 | +0.5 [<0, 1.5] | +0.4 [0.0, 0.9] | +1.0 [0.2, 2.8] | +1.5 [0.4, 3.4] |
(k=10 rows for G(diff) from exp17_dreyer.json, the other k=10 rows from the same file; descriptive only.)
- Headline (fixed in advance): diffusion samples save 1.6 real trials/class for the scratch decoder at
  k=10; the GPT samples and classical augmentation save ~4. On top of B2, diffusion saves 1.5 trials/class.
- Correction to the report draft: B0's per-trial value does NOT fall with k (it rises from ~0.6 to ~0.7
  points/trial), so the "at least 5 trials" statement was wrong; the measured value is 3.7 (GPT).
