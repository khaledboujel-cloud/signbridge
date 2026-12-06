# Held-out evaluation

- Dataset: **LSFB-ISOL** (LSFB (Belgian French Sign Language), not LSF France)
- Split: `test` (official signer-disjoint folds)
- Checkpoint: `models\signs_lsfb_baseline.pt`
- Clips: `14476` across `40` signers

| Metric | Value |
| --- | --- |
| Top-1 | 69.1% |
| Top-5 | 92.1% |
| Macro F1 | 0.649 |

## Per-class results

| Label | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| AUSSI | 1532 | 0.80 | 0.92 | 0.86 |
| LS | 1299 | 0.78 | 0.88 | 0.83 |
| OUI | 1013 | 0.66 | 0.83 | 0.73 |
| AVOIR | 704 | 0.81 | 0.78 | 0.80 |
| SOURD | 577 | 0.55 | 0.80 | 0.65 |
| QUOI | 567 | 0.75 | 0.83 | 0.79 |
| MAIS | 678 | 0.58 | 0.37 | 0.45 |
| NON | 583 | 0.48 | 0.50 | 0.49 |
| PLUS.P | 473 | 0.47 | 0.81 | 0.59 |
| REGARDER | 483 | 0.79 | 0.66 | 0.72 |
| FALLOIR | 520 | 0.67 | 0.28 | 0.40 |
| DIRE | 512 | 0.76 | 0.48 | 0.59 |
| C-EST | 398 | 0.85 | 0.83 | 0.84 |
| RIEN | 419 | 0.68 | 0.80 | 0.74 |
| AVANT | 386 | 0.79 | 0.83 | 0.81 |
| ENTENDANT | 369 | 0.69 | 0.64 | 0.66 |
| 1 | 390 | 0.40 | 0.68 | 0.51 |
| DIFFERENT | 322 | 0.92 | 0.78 | 0.84 |
| BIEN | 327 | 0.61 | 0.72 | 0.66 |
| FINIR | 283 | 0.62 | 0.47 | 0.54 |
| VOIR | 326 | 0.76 | 0.46 | 0.58 |
| AUJOURD-HUI | 309 | 0.79 | 0.79 | 0.79 |
| DANS | 231 | 0.89 | 0.64 | 0.74 |
| COMPRENDRE | 260 | 0.78 | 0.58 | 0.67 |
| APRES | 277 | 0.82 | 0.20 | 0.32 |
| COMMENT | 265 | 0.52 | 0.46 | 0.49 |
| TOUJOURS | 218 | 0.50 | 0.31 | 0.38 |
| VRAI | 231 | 0.86 | 0.70 | 0.77 |
| SI | 231 | 0.87 | 0.48 | 0.62 |
| DONNER | 293 | 0.68 | 0.59 | 0.63 |

## Top confusions

| Target | Predicted as | Count |
| --- | --- | ---: |
| MAIS | NON | 116 |
| FALLOIR | NON | 94 |
| TOUJOURS | 1 | 93 |
| DIRE | 1 | 90 |
| FALLOIR | SOURD | 76 |
| ENTENDANT | 1 | 70 |
| MAIS | SOURD | 69 |
| APRES | OUI | 65 |

## Signer spread

Worst held-out signers: `S094` 29.9%, `S093` 42.7%, `S007` 49.3%, `S096` 49.6%, `S011` 53.1%, `S049` 55.4%, `S002` 59.6%, `S072` 61.9%, `S065` 62.6%, `S102` 63.0%

## Synthetic robustness probes

| Probe | Top-1 |
| --- | ---: |
| clean | 69.1% |
| rotation_10deg | 68.7% |
| scale_10pct | 69.1% |
| noise_0.02 | 69.2% |
| speed_0.85x | 69.2% |

Synthetic, label-preserving perturbations of held-out signer clips; not a substitute for a new camera/signers/lighting study.

> This is a 30-class LSFB isolated-sign benchmark, not a general LSF
> translator. It is not evidence of sentence translation, continuous
> signing, or suitability for medical, legal or critical use.
