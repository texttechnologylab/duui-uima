# Text Easability components: EN vs. DE

Created 2026-12-03T13:07:53+00:00 by `easability/compare_models.py` from `easability/results/clear_en_pca` (EN) and `easability/results/clear_de_kolibri-1-q4km_pca` (DE).

## How to read

- **Congruence** (Tucker's phi): similarity of the loadings of the component in EN and DE over 49 shared input measures; >= 0.95 equal, 0.85-0.94 fairly similar, below 0.85 different (Lorenzo-Seva & ten Berge 2006). If another DE component has a higher congruence, the components are swapped or mixed.
- **r texts**: correlation of the component scores of the same 4669 texts in EN and DE. High means the component ranks the texts the same way in both languages.

## Components

| Component | Name | Congruence | Rating | Best match in DE | r texts (Pearson) | Spearman |
|---|---|---|---|---|---|---|
| PCNARz | Narrativity | 0.90 | fairly similar |  | 0.89 | 0.90 |
| PCSYNz | Syntactic simplicity | 0.88 | fairly similar |  | 0.64 | 0.61 |
| PCCNCz | Word concreteness | 0.93 | fairly similar |  | 0.83 | 0.83 |
| PCREFz | Referential cohesion | 0.97 | equal |  | 0.77 | 0.76 |
| PCDCz | Deep cohesion | 0.98 | equal |  | 0.51 | 0.52 |
| PCVERBz | Verb cohesion | 0.44 | different | PCSYNz (0.47) | 0.06 | 0.04 |
| PCCONNz | Connectivity | 0.96 | equal |  | 0.81 | 0.79 |
| PCTEMPz | Temporality | -0.02 | different | PCVERBz (0.94) | -0.09 | -0.04 |

## Congruence matrix (rows EN, columns DE)

|  | PCNARz | PCSYNz | PCCNCz | PCREFz | PCDCz | PCVERBz | PCCONNz | PCTEMPz |
|---|---|---|---|---|---|---|---|---|
| PCNARz | 0.90 | 0.23 | 0.28 | 0.05 | 0.12 | 0.12 | 0.42 | -0.33 |
| PCSYNz | 0.24 | 0.88 | 0.23 | -0.26 | -0.18 | 0.28 | -0.05 | 0.24 |
| PCCNCz | 0.18 | 0.31 | 0.93 | -0.06 | -0.08 | 0.11 | 0.16 | 0.02 |
| PCREFz | -0.01 | -0.32 | -0.07 | 0.97 | 0.11 | 0.19 | 0.10 | 0.08 |
| PCDCz | 0.12 | -0.06 | -0.10 | 0.14 | 0.98 | -0.00 | 0.14 | -0.01 |
| PCVERBz | 0.31 | 0.47 | 0.22 | 0.22 | -0.05 | 0.44 | 0.23 | -0.13 |
| PCCONNz | 0.58 | -0.10 | 0.25 | 0.13 | 0.15 | -0.05 | 0.96 | 0.03 |
| PCTEMPz | 0.02 | 0.44 | 0.20 | 0.30 | -0.08 | 0.94 | -0.06 | -0.02 |
