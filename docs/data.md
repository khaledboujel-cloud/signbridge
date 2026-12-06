# Data: LSFB-ISOL and the alphabet baseline

## Two different languages, deliberately separate

- **LSFB** means *Langue des Signes de Belgique francophone* (French Belgian
  Sign Language), not LSF of France. LSFB-ISOL is used for the 30 isolated
  signs.
- The alphabet model is an external **LSF (France)** handshape model. It is a
  separate mode. Do not interpret an LSFB sign with the alphabet network or
  present the two modes as one language model.

No data in this repository is redistributed. A trained checkpoint derived from
LSFB is distributed under the dataset's non-commercial share-alike terms.

## LSFB-ISOL

Source: <https://lsfb.info.unamur.be/> (LSFB Corpus, University of Namur).
Download documentation: <https://lsfb-team.github.io/lsfb-dataset/>.

The corpus is distributed under **CC BY-NC-SA 4.0**:

- attribution to the LSFB corpus and Meurant (2015);
- **no commercial use**;
- share-alike for adaptations;
- no redistribution outside the licence terms.

The download is public HTTP, but this repository does not assume that
"technically downloadable" means "no obligations". `scripts/download_lsfb.py`
requires an explicit `--accept-license` flag and downloads only the three
landmark sets used here: `pose` (33 points), `left_hand` and `right_hand`
(21 points each).

### Why only these 30 signs?

The official corpus has thousands of glosses and 120,739 isolated clips. A
30-class subset keeps the first milestone reproducible on a laptop. The labels
are the 30 most frequent signs that meet minimum coverage in train, validation
and test. They are ordinary LSFB vocabulary (for example `AUSSI`, `OUI`,
`SOURD`, `QUOI`, `DONNER`), not a claim to cover LSFB.

The class list is versioned in [configs/labels_lsfb30.json](../configs/labels_lsfb30.json).
[reports/data_manifest.json](../reports/data_manifest.json) records the exact
30-label subset, its SHA-256, official folds and per-split signer counts. The
generated download manifest with source URLs is ignored by Git.

### Official signer-disjoint folds

| Split | Folds | Used for |
| --- | --- | --- |
| train | 3, 4 | fitting |
| validation | 2 | early stopping only |
| test | 0, 1 | final held-out evaluation |

The folds are signer-disjoint. `signbridge.data.lsfb.assert_signer_disjoint`
fails loudly if that changes. A random clip split would leak signer identity
and inflate results; it is not used.

## Alphabet

`assets/alphabet/letters.json` is the Apache-2.0 model from
[CodeEliott/lsf-alphabet](https://github.com/CodeEliott/lsf-alphabet)
(Montagnon & Leonardo, 2026). It recognises 26 **LSF (France)** letters from
MediaPipe hand landmarks.

- The authors' held-out test used five unseen YouTube signers: **93%**
  (118/127 letters), and a Deaf signer recorded on their webcam: **87%**
  (45/52).
- Those numbers are external evidence from the model card, not a SignBridge
  evaluation. SignBridge never had access to the training hand points.
- The authors' training videos are not redistributed. See
  `assets/alphabet/ATTRIBUTION.md`.

## Privacy and repository hygiene

- No videos, no face images, no raw hand points from participants are committed.
- `data/`, `*.npy`, videos and the 14 MB MediaPipe task model are ignored.
- The committed demo GIF is rendered from anonymized keypoints of one held-out
  LSFB clip; it contains no RGB video or face image.
- The sign checkpoint is small and its data-derived licence is documented
  separately; it is not a substitute for the dataset.

## Citation

If you use this repository, cite the LSFB corpus and the original alphabet
model. The exact references are in [docs/ethics.md](ethics.md) and
[MODEL_CARD.md](../MODEL_CARD.md).
