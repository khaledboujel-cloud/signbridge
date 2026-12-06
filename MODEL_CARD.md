---
license: cc-by-nc-sa-4.0
language:
- lsfb
tags:
- sign-language
- lsfb
- mediapipe
- keypoints
- isolated-sign-recognition
---

# SignBridge model card

## Models in this repository

| Mode | Weights | Language | Training | Licence |
| --- | --- | --- | --- | --- |
| Alphabet | `assets/alphabet/letters.json` (129 KB) | LSF (France) | external CodeEliott model | Apache 2.0 |
| 30 isolated signs | `models/signs_lsfb.pt` (small) | LSFB (Belgium) | SignBridge, LSFB-ISOL | CC BY-NC-SA 4.0 |

The two modes are not one model and not one language. The alphabet is not
LSFB; the 30-sign classifier is not a translator.

## Intended use

- Demonstrate a webcam -> MediaPipe Holistic -> normalized keypoints ->
  classifier pipeline.
- Study signer-independent isolated-sign recognition and its failure modes.
- Provide a reproducible baseline for augmentation and architecture ablations.
- Educational exploration with Deaf-led review before any real use.

## Out-of-scope use

- Interpreting, subtitling, grading, certification or emergency communication.
- Continuous signing, sentence translation, grammar, non-manual markers.
- Commercial use of the LSFB-derived checkpoint (CC BY-NC-SA 4.0).
- Identity, emotion, surveillance or deepfake applications.

## Sign model

- Input: 32 frames, 173 features per frame. Features are MediaPipe Holistic
  upper-body pose, both hands, and explicit hand-presence masks, translated to
  the mid-shoulder and scaled by shoulder width.
- Architecture: 2-layer Transformer encoder, d_model 96, 4 heads, mean pool.
- Training data: 30 LSFB-ISOL glosses, official folds 3+4; validation fold 2;
  test folds 0+1. The folds are signer-disjoint.
- No raw LSFB data or videos are distributed. See [docs/data.md](docs/data.md).
- Held-out test (official folds 0+1, 14,476 clips, 40 unseen signers):
  **73.3% top-1, 92.9% top-5, 0.699 macro F1**. Validation-selected epoch: 18
  (72.6% top-1 on fold 2). Per-signer top-1 ranges from 29.9% to 85.8%, so the
  aggregate is not a signer-level guarantee.
- A flattened MLP ablation on the same data and folds reaches 69.1% top-1,
  92.1% top-5 and 0.649 macro F1. The temporal model adds 4.2 top-1 points
  and 5.0 macro-F1 points, at the cost of a 686 KB checkpoint.
- The report includes per-class results, top confusion pairs, per-signer spread
  and synthetic robustness probes: [reports/eval_signs.md](reports/eval_signs.md).

## Alphabet model

External Apache-2.0 model from CodeEliott. It recognises 26 LSF (France)
letters from MediaPipe hand landmarks. Its authors report 93% on five held-out
YouTube signers and 87% on a Deaf signer. SignBridge did not train or
re-evaluate it. See [assets/alphabet/ATTRIBUTION.md](assets/alphabet/ATTRIBUTION.md).

## Limitations

- Only 30 glosses; not representative of LSFB vocabulary or grammar.
- Studio recordings; webcam domain shift is not measured.
- Official folds are signer-disjoint but uneven (40 train, 19 validation and
  40 test signers after label selection). Aggregate scores can hide signer-level
  failures; per-signer results are reported.
- No demographic or skin-tone fairness measurement was possible with the
  released metadata.
- No Deaf community validation was performed for v0.1.
- Alphabet and signs are different languages; do not compose them into a
  translation claim.
- Synthetic perturbation results are not a substitute for a field study.
- The model can be confidently wrong; the UI must show uncertainty and never
  auto-send text.

## Citation and licences

- LSFB Corpus: Meurant (2015), University of Namur; LSFB-ISOL CC BY-NC-SA 4.0.
- CodeEliott/lsf-alphabet: Montagnon & Leonardo (2026), Apache 2.0.
- MediaPipe Holistic: Google, Apache 2.0; task model downloaded separately.

This checkpoint is a research artefact, not a product. Do not present it as a
replacement for a human interpreter.
