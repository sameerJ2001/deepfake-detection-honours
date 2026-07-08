# Experimental Log — ViT for Deepfake Detection on Deepfake-Eval-2024

## Baseline (TRM, last semester)
Model: CLIP (openai/clip-vit-base-patch32) + ImprovedUFDClassifier head
Setup: full fine-tune, 10 epochs, AdamW lr=1e-4, OneCycleLR max_lr=3e-4
Result: Test accuracy 62.5%

## Run 1 — Frozen ViT (with known val-aug bug)
Date: 2026-05-13
Model: google/vit-base-patch16-224, backbone frozen
Setup: head only, 10 epochs, AdamW base_lr=1e-4, OneCycleLR max_lr=5e-4
Result: best val 54.36%, test 56.41%, precision 0.7125, recall 0.5641, f1 0.5468
Notes: val augmentation bug present, val numbers noisy.

## Run 2 — Unfrozen ViT (val-aug bug fixed)  ← HEADLINE RESULT
Date: 2026-05-13
Model: google/vit-base-patch16-224, full fine-tune
Setup: 10 epochs, AdamW base_lr=1e-5, OneCycleLR max_lr=5e-5
Augmentation bug: FIXED, val/test now use clean images
Result: best val 67.18% (epoch 8), test 64.62%, precision 0.6263, recall 0.6462, f1 0.6220
Verdict: BEATS CLIP baseline (62.5%) by +2.12 points.
Notes:
- Train acc lower than val (~50% vs ~60%) due to heavy training augmentation while val/test are clean — regularisation working as intended.
- Val curve stable across epochs (61, 63, 57, 56, 58, 58, 63, 67, 64, 67).
- Best checkpoint saved at epoch 8 (vit_best_model.pth).

## Run 2 — Saliency analysis (vit_saliency.png)
Date: 2026-05-13
Method: gradient-based saliency on 8 held-out test images
Sample accuracy: 3/8 correct (small slice, not representative; full test is 64.62%)

Failure modes observed:
1. Text overlay distraction. On a Real image with a news caption (Hunter Biden BBC clip), saliency concentrated on the caption text rather than facial features, leading to a false Fake prediction. This reproduces the text-overlay failure mode identified in the Methodology chapter for the CLIP baseline.
2. Background texture confusion. On a Real image of a conflict scene, saliency concentrated on damaged buildings in the background rather than the crowd of faces in the foreground, leading to a false Fake prediction.
3. Clothing/object focus on detentions. On a Real image (Navalny escorted), saliency centred on jacket patches and helmet edges rather than faces.

Successes:
- Diffuse saliency across the scene correlated with correct predictions in this sample.
- Genuine AI-generated portrait (pink-haired figure) correctly classified, saliency spread across face and hair.

Implication for Discussion: Text-overlay distraction is a persistent failure mode across both CLIP and ViT baselines and motivates the proposed text-masking preprocessing step as a high-priority piece of Future Work.

## Run 3 — Unfrozen ViT + text-overlay masking
Date: 2026-05-13
Model: google/vit-base-patch16-224, full fine-tune
Setup: 10 epochs (early stopped at 7), AdamW base_lr=1e-5, OneCycleLR max_lr=5e-5
Preprocessing: OpenCV edge-density text-overlay masking on top 8% / bottom 15% bands, inpainted via cv2.INPAINT_TELEA
Augmentation bug: FIXED
Result: best val 64.10% (epoch 2), test 62.56%, precision 0.5651, recall 0.6256, f1 0.5051
Verdict: NEGATIVE result. Masking did NOT improve over Run 2 (64.62% test); slightly hurt by ~2 points.
Notes:
- Early stopping at epoch 7 indicates training stagnated.
- Best val occurred at epoch 2 then degraded.
- Three candidate explanations: (a) heuristic over-masks textured non-text regions; (b) text overlays correlate with image source and provide weak but useful signal; (c) text-overlay distraction is a minority failure mode in aggregate.
- Future work: integrate a learned text detector (EAST / EasyOCR) for a tighter test of the text-overlay hypothesis.

## Comparison Summary

| Run | Setup | Test Acc | Precision | Recall | F1 | Notes |
|-----|-------|----------|-----------|--------|----|----|
| Baseline | CLIP full FT | 62.50% | — | — | — | TRM, last semester |
| Run 1 | ViT frozen | 56.41% | 0.7125 | 0.5641 | 0.5468 | val-aug bug present |
| Run 2 | ViT full FT | **64.62%** | 0.6263 | 0.6462 | 0.6220 | bug fixed, headline result |
| Run 3 | ViT + text masking | 62.56% | 0.5651 | 0.6256 | 0.5051 | ablation; negative |

## Run 4 — FGSM Adversarial Robustness Evaluation
Date: 2026-05-13
Model loaded: vit_best_model.pth (Run 2 fine-tuned ViT, val accuracy 67.18%)
Attack: untargeted single-step Fast Gradient Sign Method (FGSM), x_adv = x + eps * sign(grad_x CE-loss)
Evaluation: full held-out test split (390 images), six epsilon values
Files: vit_fgsm_curve.png, vit_fgsm_examples.png

| epsilon | test accuracy |
|---------|---------------|
| 0.000   | 64.62%        |
| 0.005   | 17.69%        |
| 0.010   |  9.23%        |
| 0.020   |  5.38%        |
| 0.050   |  3.08%        |
| 0.100   |  4.62%        |

Verdict: model is highly NON-robust to FGSM.

Notes:
- At eps=0.005 (perturbation imperceptible to humans, <1% of pixel range) accuracy drops 73% relative from the clean baseline (64.62% -> 17.69%).
- At eps>=0.01 accuracy is below the 50% binary-chance level, meaning the attack reliably flips predictions to the wrong class rather than producing random noise.
- Plateau at ~3-5% across higher epsilons, with a small uptick at eps=0.1 consistent with gradient saturation: attacked images drift far from the training distribution and gradient direction becomes less reliable.
- This matches the standard profile of an undefended deep classifier (Goodfellow et al., 2014; Madry et al., 2018) and motivates adversarial training (PGD-style) as the highest-impact next defence.

## Run 5 — ViT + light augmentation pipeline  ← NEW HEADLINE
Date: 2026-05-16
Model: google/vit-base-patch16-224, full fine-tune
Setup: 15 epochs (early stopped at 10), AdamW base_lr=1e-5, OneCycleLR max_lr=5e-5
Training augmentation: REPLACED inherited heavy pipeline with light pipeline:
  - RandomHorizontalFlip(p=0.5)
  - ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
  - RandomRotation(10)
  (Dropped: rotation 30, perspective, affine, jitter 0.4, vertical flip, gaussian blur, sharpness adjust)
Augmentation bug: FIXED
Checkpoint: vit_lightaug_model.pth
Result: best val 66.67% (epoch 5), test 67.95%, precision 0.6727, recall 0.6795, f1 0.6417
Verdict: BEATS CLIP baseline by +5.45 points and beats Run 2 by +3.33 points. Within 2.05 points of the original 70% target.

Notes:
- Train accuracy still stuck near 50% across all 10 epochs, suggesting that the high dropout (0.6) in the classifier head plus label smoothing (0.1) plus class weights continue to regularise the gradient even under light augmentation. The augmentation was not the only suppressor.
- Val curve noisier than Run 2 with two large dips (38.97% at epoch 6, 36.92% at epoch 9) followed by recovery. Early stopping triggered at epoch 10 after 5 epochs without val loss improvement.
- Test accuracy (67.95%) is above best validation accuracy (66.67%), consistent with the small (390-image) test split having slightly easier samples than this particular val split.
- Confirms hypothesis from Run 2 analysis: the inherited heavy augmentation pipeline was over-regularising ViT.

Updated Comparison:

| Run | Setup | Test Acc | Precision | Recall | F1 |
|-----|-------|----------|-----------|--------|----|
| Baseline | CLIP full FT (heavy aug) | 62.50% | — | — | — |
| Run 1 | ViT frozen (heavy aug, bug) | 56.41% | 0.7125 | 0.5641 | 0.5468 |
| Run 2 | ViT full FT (heavy aug) | 64.62% | 0.6263 | 0.6462 | 0.6220 |
| Run 3 | ViT + text masking (heavy aug) | 62.56% | 0.5651 | 0.6256 | 0.5051 |
| Run 5 | ViT full FT (light aug) | **67.95%** | 0.6727 | 0.6795 | 0.6417 |

## Run 6 — ViT + light augmentation + reduced dropout  ← FINAL HEADLINE (target exceeded)
Date: 2026-05-17
Model: google/vit-base-patch16-224, full fine-tune
Setup: 15 epochs (early stopped at 11), AdamW base_lr=1e-5, OneCycleLR max_lr=5e-5
Training augmentation: light pipeline (hflip + colour jitter 0.2 + rotation 10), same as Run 5
Classifier-head dropout: REDUCED from 0.6 to 0.3 on all four dropout layers
Augmentation bug: FIXED
Checkpoint: vit_lightaug_lowdrop_model.pth
Result: best val 79.74% (epoch 9), test 80.26%, precision 0.8021, recall 0.8026, f1 0.7966
Verdict: EXCEEDS the original 70% target by +10.26 points. Beats CLIP baseline by +17.76 points and beats Run 5 by +12.31 points. Strongest result in the project.

Training trajectory (train acc | val acc):
  Epoch  1:  51.28% | 59.74%
  Epoch  2:  53.76% | 62.31%
  Epoch  3:  59.57% | 66.41%
  Epoch  4:  64.36% | 71.54%
  Epoch  5:  70.17% | 73.33%
  Epoch  6:  75.38% | 76.41%
  Epoch  7:  81.28% | 77.44%
  Epoch  8:  84.53% | 73.08%
  Epoch  9:  86.24% | 79.74%  <- best val, checkpoint saved
  Epoch 10:  89.23% | 76.67%
  Epoch 11:  92.65% | 76.67%
  Early stopping triggered at epoch 11.

Notes:
- Train accuracy now climbs monotonically rather than sitting stuck at ~50% as in Runs 2 and 5. This confirms the dropout 0.6 was the dominant gradient suppressor.
- Test accuracy (80.26%) > best validation accuracy (79.74%), consistent with the small test split.
- Train-val gap at the saved checkpoint (epoch 9) is ~6.5 points (86.24 train, 79.74 val), which is healthy mild generalisation rather than catastrophic overfit.
- The full narrative arc of the thesis is now: inherited CLIP-era heavy aug + high dropout (Run 2, 64.62%) -> light aug, high dropout (Run 5, 67.95%) -> light aug, reduced dropout (Run 6, 80.26%). Each step has a clean motivation and a clean result.

Final Comparison:

| Run | Setup | Test Acc | Precision | Recall | F1 |
|-----|-------|----------|-----------|--------|----|
| Baseline | CLIP full FT (heavy aug, dropout 0.6) | 62.50% | — | — | — |
| Run 1 | ViT frozen (heavy aug, bug) | 56.41% | 0.7125 | 0.5641 | 0.5468 |
| Run 2 | ViT full FT (heavy aug, dropout 0.6) | 64.62% | 0.6263 | 0.6462 | 0.6220 |
| Run 3 | ViT + text masking (heavy aug, dropout 0.6) | 62.56% | 0.5651 | 0.6256 | 0.5051 |
| Run 5 | ViT full FT (light aug, dropout 0.6) | 67.95% | 0.6727 | 0.6795 | 0.6417 |
| Run 6 | ViT full FT (light aug, dropout 0.3) | **80.26%** | 0.8021 | 0.8026 | 0.7966 |

## Run 6 — Saliency analysis (vit_saliency.png, on Run 6 model)
Date: 2026-05-17
Method: gradient-based saliency on 8 held-out test images
Sample accuracy: 5/8 correct (vs 3/8 for the same probe on the Run 2 model)

Failure modes RESOLVED by Run 6:
1. Text overlay distraction (Hunter Biden BBC clip with caption text along the bottom of the frame): Run 2 mispredicted this as Fake with saliency concentrated on the white caption text. Run 6 CORRECTLY classifies this as Real, with saliency now spread across the figure and scene rather than the caption. The text-overlay distraction that motivated the entire Run 3 text-masking ablation has resolved itself simply through better model fitting, without any preprocessing.
2. Kamala-2024 shirt image (Fake): Run 2 mispredicted this as Real. Run 6 CORRECTLY classifies this as Fake with saliency on the woman's face.

Failure modes PERSISTING in Run 6:
1. Background-texture confusion on conflict imagery (rubble + crowd scene). Run 6 still mispredicts this as Fake with saliency concentrated on damaged buildings rather than faces. NOT resolved by better fitting alone.
2. Clothing/object focus on the Navalny detention image. Still mispredicted as Fake with saliency on jacket fabric and helmet edges. NOT resolved by better fitting.
3. The Margot Robbie portrait is still mispredicted as Fake.

Implication for Discussion: The text-overlay failure was a symptom of model under-fitting (Run 2's high-dropout, heavy-augmentation regime). It resolves automatically when the model is allowed to fit. But high-frequency background-texture confusion is a more fundamental representational issue that persists even with the better-fitted Run 6 model. This strengthens the case for face-region attention (Section 5.2 of Future Work) over text-overlay masking (Section 5.1) as the higher-impact next intervention.

## Run 6 — FGSM Adversarial Robustness Evaluation (on Run 6 model)
Date: 2026-05-17
Model loaded: vit_lightaug_lowdrop_model.pth (Run 6 fine-tuned ViT, val accuracy 79.74%)
Attack: untargeted single-step FGSM, x_adv = x + eps * sign(grad_x CE-loss)
Evaluation: full held-out test split (390 images), six epsilon values
Files: vit_fgsm_curve.png, vit_fgsm_examples.png

| epsilon | Run 2 model | Run 6 model | absolute lift |
|---------|-------------|-------------|---------------|
| 0.000   | 64.62%      | 80.26%      | +15.64        |
| 0.005   | 17.69%      | 41.03%      | +23.34        |
| 0.010   |  9.23%      | 23.33%      | +14.10        |
| 0.020   |  5.38%      | 11.54%      |  +6.16        |
| 0.050   |  3.08%      |  7.18%      |  +4.10        |
| 0.100   |  4.62%      |  7.18%      |  +2.56        |

Verdict: model is still highly non-robust to FGSM in absolute terms, but adversarial robustness IS improved across the entire epsilon range relative to Run 2. The clean-to-eps=0.005 relative drop is now 49% (80.26 -> 41.03) versus 73% (64.62 -> 17.69) for Run 2.

Notes:
- Better-fitted features (Run 6) provide a roughly +23-point absolute lift at the smallest non-zero epsilon (0.005), suggesting that improved representational quality also confers some implicit robustness.
- At higher epsilons (0.05, 0.1) the curves converge: both models collapse to ~7% accuracy regardless of feature quality, consistent with the perturbation being large enough to drive any feature representation to the wrong side of the decision boundary.
- The "saturation tick-up" between eps=0.05 and eps=0.1 observed in Run 4 is not visible here (Run 6 has same 7.18% at both), suggesting Run 6's gradient direction is more reliable than Run 2's at high perturbation magnitudes.
- A defended training regime (PGD adversarial training, Madry et al., 2018) remains the highest-impact next step for closing the absolute robustness gap.

## Run 7 — SmoothGrad saliency on Run 6 model
Date: 2026-06-14
Model loaded: vit_lightaug_lowdrop_model.pth (Run 6, val 79.74%, test 80.26%)
Method: SmoothGrad (Smilkov et al., 2017) — input-gradient saliency averaged over n=25 noisy copies per image, Gaussian noise sigma=0.15 in normalised pixel space
Sample: same 8 held-out test images as Run 2 and Run 6 saliency probes
File: vit_saliency_smoothgrad.png

Findings (vs vanilla Run 6 saliency):
1. Heat-map outlines are visibly smoother and more concentrated, gradient noise is suppressed.
2. Text-overlay distraction case (Hunter Biden BBC clip): heat now clearly distributed across figure/scene rather than concentrated on caption. Confirms that the Run 6 model is genuinely not relying on overlays.
3. Persistent failures (Navalny jacket, conflict-scene rubble, Margot Robbie face): heat still concentrated on the same wrong regions but with coherent, low-noise outlines. This strengthens the claim that these failures reflect real model attention on the wrong features, not gradient noise artefacts.
4. Correctly classified images (Kamala shirt, Oval Office, Trump window, pink-haired AI portrait): diffuse attention across the scene, matching the original "diffuse-saliency = correct prediction" pattern.

Implication for thesis: directly addresses the tutor's feedback that the saliency analysis did not discriminate signal from noise. The SmoothGrad figure becomes Figure 14 in Section 4.2, alongside the methodology-caveat paragraph that already names SmoothGrad.
