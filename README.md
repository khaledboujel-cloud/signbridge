# SignBridge

Real-time **LSFB isolated-sign recognition** from webcam keypoints, plus a
separate **LSF alphabet** demo. Built around one rule: a result is only claimed
when it is measured on signers the model never saw.

![SignBridge skeleton demo](assets/demo.gif)

> **Two languages, not one translator.** The 30 signs are **LSFB** (Langue des
> Signes de Belgique francophone), not LSF of France. The alphabet is an
> external **LSF (France)** baseline. Do not compose them into a translation
> claim. SignBridge is a research/learning prototype, **not an interpreter**
> and not for medical, legal or emergency use.

## What is implemented

- Signer-disjoint LSFB-ISOL pipeline: official folds, body-scale normalization,
  left/right hand presence masks, augmentations and a versioned class list.
- 30-class isolated-sign Transformer and a flattened MLP ablation.
- Held-out evaluation: top-1/top-5, macro F1, per-class results, per-signer
  spread and synthetic robustness probes.
- OpenCV webcam demo using MediaPipe Holistic; alphabet mode, sign mode,
  sliding window, top-3 confidence and optional local TTS.
- Python port of the Apache-2.0 open LSF alphabet model, with its limitations
  and external evaluation clearly labelled.
- No dataset, video, face image or large task model is committed.

## Palier status

| Palier | Status in v0.1 | Evidence |
| --- | --- | --- |
| 1. Alphabet | External LSF (France) baseline wired into the demo; **not retrained by SignBridge** | [alphabet attribution](assets/alphabet/ATTRIBUTION.md) |
| 2. Isolated signs | 30 LSFB signs, signer-disjoint test evaluation | [held-out report](reports/eval_signs.md) |
| 3. Continuous signing (CSLR) | **Not implemented** | Roadmap only |
| 4. Video-to-text translation | **Not implemented** | Roadmap only |
| 5. Real-time + TTS | Local OpenCV demo and optional TTS implemented; no camera field study | [demo section](#3-webcam-demo) |
| Reverse (text -> signs) | **Not implemented** | Out of scope for v0.1 |

This table is intentionally blunt: the repository does not claim a complete
sign-language translator. The measured milestone is palier 2, plus a separate
external alphabet baseline.

## Results

<!-- RESULTS_START -->
### 30 LSFB isolated signs, official held-out test folds 0+1

| Model | Top-1 | Top-5 | Macro F1 |
| --- | ---: | ---: | ---: |
| Temporal Transformer (2 layers, 96-d, 32 frames) | **73.3%** | **92.9%** | **0.699** |
| Flattened MLP ablation (same data and folds) | 69.1% | 92.1% | 0.649 |

The test split has **14,476 clips from 40 signers**, none of them seen in
training or validation. Each checkpoint was selected on validation fold 2
(Transformer: epoch 18, 72.6% top-1; MLP: epoch 24, 68.4%); the test split was
not used for model selection and is reported once per checkpoint. The test
scores are close to validation (73.3% vs 72.6% for the Transformer), which is
the useful part of the check: there is no hidden test-set tuning to report. The temporal model is **4.2 points** better
in top-1 and 5.0 points better in macro F1 than the flattened ablation.

**The aggregate hides a lot.** Per-signer top-1 ranges from **29.9% (S094) to
85.8% (S068)**. The weakest classes are `TOUJOURS` (F1 0.47), `MAIS` (0.49),
`NON` (0.50) and `COMMENT` (0.51); the strongest is `AUSSI` (0.90). Read the
full [held-out report](reports/eval_signs.md) and the [confusion counts](reports/eval_signs.json)
before quoting the headline number.

| Synthetic probe | Top-1 |
| --- | ---: |
| clean | 73.3% |
| rotation ±10° | 72.7% |
| scale ±10% | 73.2% |
| Gaussian noise σ=0.02 | 73.0% |
| speed 0.85x | 73.3% |

These probes are label-preserving perturbations of held-out pose clips. They
are **not** a webcam, lighting, skin-tone or clothing study.

### Local component latency

Measured on local Windows CPU with 4 PyTorch threads (details in
[reports/latency.json](reports/latency.json)):

| Stage | Mean |
| --- | ---: |
| MediaPipe Holistic, blank 640x480 frame | 10.6 ms |
| `SignSession` normalize + model forward | 1.1 ms |

This is a component benchmark, not a camera-to-screen latency measurement.
The detector timing used a frame with no hand, and capture/drawing/display are
not included. The <500 ms target is therefore **not claimed** as measured.
<!-- RESULTS_END -->

The alphabet numbers below are **the external authors' numbers**, not a
SignBridge evaluation:

| Alphabet baseline | Published held-out result |
| --- | --- |
| CodeEliott LSF alphabet model, 5 YouTube signers held out | **93%** (118/127 letters) |
| Same model, one Deaf signer on webcam | **87%** (45/52 tries) |

The sign results are for **30 LSFB glosses**, official signer-disjoint folds
0+1. They do not measure continuous signing, LSFB grammar or translation.

## Quick start

Python **3.12** is recommended because MediaPipe and PyTorch wheels are
available for it. On Windows:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

Or with pip inside the activated environment:

```bash
pip install -e ".[dev]"
```

### 1. Download and prepare the poses

Read [docs/data.md](docs/data.md) first. LSFB-ISOL is **CC BY-NC-SA 4.0**:
attribution, non-commercial use and share-alike. The downloader refuses to run
without an explicit acknowledgement and only retrieves 30 classes.

```bash
signbridge download --accept-license
signbridge prepare -c configs/signs_lsfb.yaml
```

Expected size is about 220 MB of `.npy` files and less than 1 GB of feature
cache; nothing under `data/` is tracked by Git.

### 2. Train and evaluate

```bash
signbridge train -c configs/signs_lsfb.yaml
signbridge evaluate -c configs/signs_lsfb.yaml
```

The second command writes `reports/eval_signs.json` and
`reports/eval_signs.md`. A run log is written to `reports/train_log.json`.
Training is deterministic for a fixed seed but CPU-only by default.

For the ablation:

```bash
signbridge train --baseline --output models/signs_lsfb_baseline.pt \
  --summary reports/train_baseline.json
signbridge evaluate --checkpoint models/signs_lsfb_baseline.pt \
  --out reports/eval_baseline.json --markdown reports/eval_baseline.md
```

### 3. Webcam demo

```bash
# alphabet mode (external LSF France model)
signbridge demo --mode alphabet

# 30 LSFB signs, after training
signbridge demo --mode signs --checkpoint models/signs_lsfb.pt
```

The MediaPipe Holistic task model is downloaded on first use into
`models/holistic_landmarker.task` (ignored by Git). Controls: `a` alphabet,
`s` signs, `r` reset, `t` toggle local TTS, `q` quit. `--tts` requires the
optional `pyttsx3` extra; no paid service is used. For a recorded video without
a GUI:

```bash
signbridge demo --mode signs --video path/to/video.mp4 --no-window \
  --save reports/demo.mp4
```

The sign window is 32 frames; a recorded clip shorter than that will not emit
a prediction. This is a property of the sliding-window demo, not a trained
classifier output.

## How it works

```
webcam frame
  -> MediaPipe Holistic: 33 pose + 2 x 21 hand landmarks
  -> mid-shoulder translation, shoulder-width scale, hand presence masks
  -> 32-frame sliding window
  -> Transformer encoder (or alphabet MLP)
  -> stabilized top-3 text
```

### Keypoint features

- Pose upper-body indices, both hands and two presence bits: **173 values per
  frame** with z; **116** without z.
- Translation and scale are removed using the shoulder frame; the hand-shape /
  body-location relationship is retained.
- Missing/undetected hands are zero-filled and explicitly masked. They are
  never silently converted into a hand at the body centre.
- Rotations (up to 10°), scale, Gaussian noise and speed changes are used for
  training. **Mirroring is disabled by default** because handedness and
  movement direction can be lexical in sign languages.

### Evaluation protocol

- Train: official folds 3+4; validation: fold 2; test: folds 0+1.
- The folds are signer-disjoint. `assert_signer_disjoint` runs during cache
  preparation and fails on leakage.
- The test set is not used for model selection; validation selects the best
  epoch and the held-out split is the final report.
- Macro F1 and per-signer scores are reported because aggregate accuracy can
  hide a signer or a class that fails.
- Robustness probes are synthetic and label-preserving: rotation, scale,
  Gaussian noise and speed. They are **not** a substitute for a camera study
  across skin tones, lighting, clothing, angles or regional variants.

## Data and licences

- **LSFB-ISOL**: [official corpus](https://lsfb.info.unamur.be/), CC BY-NC-SA
  4.0. Not redistributed. Citation: Meurant (2015), LSFB Corpus, University of
  Namur; see the official site for the exact citation.
- **LSF alphabet model**: [CodeEliott/lsf-alphabet](https://github.com/CodeEliott/lsf-alphabet),
  Apache 2.0, by Eliott Montagnon and Leonardo. The weights are unchanged; the
  Python feature and MLP port is in `signbridge.alphabet`.
- **MediaPipe Holistic**: Google, Apache 2.0; the task bundle is downloaded,
  not committed.
- **Code**: MIT, see [LICENSE](LICENSE).

The LSFB-trained checkpoint is a data-derived artefact and is distributed
under **CC BY-NC-SA 4.0**, not MIT. See [MODEL_CARD.md](MODEL_CARD.md) and
[assets/ATTRIBUTION.md](assets/ATTRIBUTION.md).

## Ethics

No Deaf LSFB signer, teacher or interpreter was involved in v0.1. That is a
material gap. Before any user-facing use, the labels, errors and usefulness
must be reviewed with the community. The system must never be presented as a
replacement for a human interpreter, especially in medical, legal or critical
contexts. See [docs/ethics.md](docs/ethics.md).

LSF and LSFB are complete languages with their own grammar, not gesture-by-word
versions of French. A 30-class classifier is not a translator.

## Limitations and next steps

- **30 isolated signs only**, studio recordings; the held-out test has 40
  signers and the validation fold has 19, with fewer than 30 clips for some
  class/signer combinations.
- **No continuous recognition (CSLR)** and **no sentence translation**; CTC and
  a video-to-text stage are roadmap items, not claimed features.
- **No real webcam field study**: domain shift from studio to webcam, lighting,
  clothing, skin tone, morphology and camera angle is unmeasured.
- **Alphabet and signs are different languages**; the UI exposes them as
  separate modes.
- **External alphabet model**: we did not train or re-evaluate it, and its
  training hand points are not public.
- **No hosted service or dashboard**; the demo runs locally and the generated
  reports are the only monitoring surface for this milestone.

The honest next milestone is a Deaf-led data and error review, then a
continuous-signing corpus (LSFB-CONT) and a two-stage gloss-to-French model
with WER/BLEU/ROUGE — only if the isolated and webcam steps survive that
review.

## Repository layout

```
src/signbridge/
  keypoints.py       normalization, masks, augmentations
  data/lsfb.py       official folds, metadata, feature cache
  models/            Transformer and MLP baseline
  alphabet/model.py Python port of the external LSF alphabet baseline
  demo/              smoothing, sessions, OpenCV webcam loop, TTS
  evaluation.py      held-out and robustness reports
scripts/             download, prepare/train/evaluate wrappers, demo GIF
configs/             versioned configs and 30 labels
docs/                data, ethics
reports/             generated train/eval artifacts
assets/              alphabet weights, attribution, demo GIF
```

## Tests

```bash
pytest -q
ruff check src tests scripts
ruff format --check src tests scripts
```

Tests use synthetic keypoints only; CI does not download LSFB and does not
need a webcam. The data download and training commands are documented above.

## Reproducibility

- Seeds are fixed in `configs/signs_lsfb.yaml`.
- The 30 labels are versioned; official fold names are encoded in code.
- The cache manifest records sequence length, feature flags and split counts;
  [reports/data_manifest.json](reports/data_manifest.json) records the exact
  subset, label hash and signer counts used for the reported numbers.
- The checkpoint stores the full config, labels, dataset name and input
  dimensions; evaluation refuses a checkpoint with the wrong format.
- Checkpoint hashes are in `models/CHECKPOINTS.sha256` (run
  `cd models && sha256sum -c CHECKPOINTS.sha256`).
- Data itself is referenced by URL and the committed data manifest; raw files
  are never committed.
