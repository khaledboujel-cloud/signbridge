# Changelog

## 0.1.0 — 2026-12-06

### Added

- LSFB-ISOL downloader for a versioned 30-class subset, with explicit licence
  acknowledgement and resumable atomic downloads. No dataset files are tracked.
- Official signer-disjoint split handling: train folds 3+4, validation fold 2,
  test folds 0+1, with a leakage assertion.
- Keypoint normalization to the mid-shoulder/shoulder-width frame, explicit
  left/right hand presence masks, resampling and label-preserving augmentation.
- Small temporal Transformer and flattened MLP ablation for isolated signs.
- Held-out evaluation with top-1/top-5, macro F1, per-class metrics, per-signer
  spread, confusion matrix and synthetic robustness probes.
- OpenCV + MediaPipe Holistic webcam demo with alphabet and sign modes,
  sliding-window smoothing, top-3 display and optional local TTS.
- Python port of the Apache-2.0 CodeEliott LSF alphabet baseline, with the
  original attribution and external evaluation numbers.
- Synthetic test suite for keypoints, cache/folds, models, metrics, config and
  smoothing. No webcam or dataset is required for tests.
- Data, ethics and model-card documentation; generated demo GIF from one
  anonymized held-out LSFB keypoint clip.
- Actual held-out LSFB-ISOL test: 14,476 clips, 40 unseen signers, 73.3% top-1,
  92.9% top-5, 0.699 macro F1, with per-signer and robustness breakdowns.
- Flattened-MLP ablation on the same protocol: 69.1% top-1, 92.1% top-5 and
  0.649 macro F1, documenting the value of the temporal encoder.
- Local component latency: 1.1 ms for `SignSession` normalize + forward and
  10.6 ms for a blank MediaPipe frame; camera-to-screen latency remains
  unmeasured.

### Explicitly not claimed

- Continuous sign recognition, sentence translation, voice output quality or
  a Deaf-community-validated product.
- Alphabet accuracy measured by SignBridge. The local port uses the external
  model unchanged; the published numbers are the authors' held-out results.
- Fairness across skin tone, age, gender, morphology, lighting or camera angle.
- LSF France or a unified LSF/LSFB translator. The sign model is LSFB; the
  alphabet mode is LSF France.

### Known limitations

- 30 glosses, studio data, and signer-disjoint but uneven official splits
  (40 train, 19 validation and 40 test signers after label selection).
- No real webcam field study or demographic breakdown.
- Alphabet model is frame-based and cannot represent the moving letters J/Z.
- CPU-only training is intentional; no paid service is required.
