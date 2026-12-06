# Held-out evaluation

- Dataset: **LSFB-ISOL** (LSFB (Belgian French Sign Language), not LSF France)
- Split: `test` (official signer-disjoint folds)
- Checkpoint: `models\signs_lsfb.pt`
- Clips: `14476` across `40` signers

| Metric | Value |
| --- | --- |
| Top-1 | 73.3% |
| Top-5 | 92.9% |
| Macro F1 | 0.699 |

## Per-class results

| Label | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| AUSSI | 1532 | 0.88 | 0.91 | 0.90 |
| LS | 1299 | 0.89 | 0.87 | 0.88 |
| OUI | 1013 | 0.80 | 0.84 | 0.82 |
| AVOIR | 704 | 0.83 | 0.80 | 0.81 |
| SOURD | 577 | 0.73 | 0.77 | 0.75 |
| QUOI | 567 | 0.77 | 0.84 | 0.80 |
| MAIS | 678 | 0.45 | 0.53 | 0.49 |
| NON | 583 | 0.56 | 0.45 | 0.50 |
| PLUS.P | 473 | 0.73 | 0.62 | 0.67 |
| REGARDER | 483 | 0.72 | 0.79 | 0.76 |
| FALLOIR | 520 | 0.58 | 0.59 | 0.59 |
| DIRE | 512 | 0.75 | 0.63 | 0.69 |
| C-EST | 398 | 0.77 | 0.90 | 0.83 |
| RIEN | 419 | 0.73 | 0.78 | 0.75 |
| AVANT | 386 | 0.79 | 0.84 | 0.81 |
| ENTENDANT | 369 | 0.60 | 0.73 | 0.66 |
| 1 | 390 | 0.50 | 0.54 | 0.52 |
| DIFFERENT | 322 | 0.89 | 0.86 | 0.88 |
| BIEN | 327 | 0.74 | 0.68 | 0.71 |
| FINIR | 283 | 0.58 | 0.72 | 0.64 |
| VOIR | 326 | 0.80 | 0.48 | 0.60 |
| AUJOURD-HUI | 309 | 0.81 | 0.68 | 0.74 |
| DANS | 231 | 0.70 | 0.80 | 0.75 |
| COMPRENDRE | 260 | 0.86 | 0.65 | 0.74 |
| APRES | 277 | 0.62 | 0.56 | 0.59 |
| COMMENT | 265 | 0.54 | 0.48 | 0.51 |
| TOUJOURS | 218 | 0.50 | 0.45 | 0.47 |
| VRAI | 231 | 0.78 | 0.83 | 0.80 |
| SI | 231 | 0.61 | 0.73 | 0.66 |
| DONNER | 293 | 0.73 | 0.59 | 0.65 |

## Top confusions

| Target | Predicted as | Count |
| --- | --- | ---: |
| NON | MAIS | 100 |
| MAIS | NON | 81 |
| FALLOIR | MAIS | 67 |
| NON | FALLOIR | 62 |
| PLUS.P | MAIS | 59 |
| VOIR | ENTENDANT | 58 |
| TOUJOURS | 1 | 54 |
| SOURD | MAIS | 54 |

## Signer spread

Worst held-out signers: `S094` 29.9%, `S093` 43.6%, `S096` 53.0%, `S007` 54.3%, `S049` 60.4%, `S072` 61.9%, `S001` 63.1%, `S011` 65.2%, `S002` 65.8%, `S082` 66.0%

## Synthetic robustness probes

| Probe | Top-1 |
| --- | ---: |
| clean | 73.3% |
| rotation_10deg | 72.7% |
| scale_10pct | 73.2% |
| noise_0.02 | 73.0% |
| speed_0.85x | 73.3% |

Synthetic, label-preserving perturbations of held-out signer clips; not a substitute for a new camera/signers/lighting study.

> This is a 30-class LSFB isolated-sign benchmark, not a general LSF
> translator. It is not evidence of sentence translation, continuous
> signing, or suitability for medical, legal or critical use.
