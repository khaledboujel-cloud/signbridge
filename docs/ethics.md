# Ethics, scope and community validation

## What this project is not

SignBridge is a **research and learning prototype**. It is not an interpreter,
not a translator for a full sign language, and not suitable for medical, legal,
emergency, employment or other critical communication. A 30-class isolated
sign classifier cannot represent LSFB grammar, classifiers, spatial reference,
facial grammar, mouthing, or discourse.

The alphabet mode is a **different language** from the LSFB signs: it is an
external LSF (France) alphabet model. Mixing the two modes in a UI must not be
read as a bilingual translator.

## Intended use

- Learning the LSF alphabet handshapes (with a caveat that the baseline is
  external and has not been validated by Deaf LSF teachers here).
- Research on signer-independent isolated-sign recognition with keypoints.
- A reproducible baseline for testing normalization, augmentations and
  signer-held-out evaluation.
- Accessibility experiments that have a Deaf-led review process.

## Out of scope

- Replacing or grading interpreters, Deaf signers or learners.
- Continuous signing, sentence translation, subtitles for live events.
- Identity recognition, emotion recognition, surveillance or deepfakes.
- Any claim that a high isolated-sign accuracy implies language understanding.
- Commercial use of LSFB-derived data or checkpoint. LSFB-ISOL is
  CC BY-NC-SA 4.0.

## Community involvement (honest status)

No Deaf LSFB signer, LSFB teacher or interpreter was involved in this v0.1.
That is a material limitation, not a footnote: the label set, the demo and the
error analysis need community review before any user-facing deployment. The
next milestones should include:

1. a Deaf-led review of the 30 gloss labels and their regional variants;
2. recording consenting signers in varied lighting, clothing and camera angles;
3. reviewing false positives and false negatives with LSFB users;
4. deciding whether a demo is useful at all before adding TTS or avatars.

## Dataset consent and licences

- LSFB-ISOL is CC BY-NC-SA 4.0; see [data.md](data.md). No raw corpus files are
  committed.
- The alphabet model is Apache 2.0; its training videos are not redistributed
  and remain subject to their own terms.
- The MediaPipe Holistic model is downloaded separately and is not committed.
- The demo GIF is generated from anonymized keypoints, not from video frames.

## Bias and robustness

The LSFB studio corpus is not a random sample of deaf signers. It has a
limited number of signers (99 in the metadata; 40 in the training split, 19 in
validation and 40 in test after the 30-class selection), a studio setting and a
Belgian French-speaking context. We report signer-level spread and
synthetic perturbations, but we have **not** measured performance by skin tone,
gender, age, morphology, regional accent, lighting, clothing or camera angle.
Do not infer fairness from the aggregate top-1 score.

## Failure modes to watch

- A confident wrong sign is worse than "I don't know". The demo shows top-3
  probabilities and a confidence value; it should not auto-send text to a third
  party.
- Missing hands are common in webcam streams. The model receives explicit
  presence masks rather than invented coordinates, but this does not guarantee
  robustness.
- The alphabet model is frame-based; moving letters (J, Z in LSF) are a known
  weakness in its model card.
- LSFB and LSF France are not interchangeable. Regional variation is real.

## Reporting a problem

Open an issue with the exact command, checkpoint hash, camera/setting and a
minimal reproduction. Do not attach participant videos or personal data.
