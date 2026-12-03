# Text Easability PCA: CLEAR corpus (Crossley et al. 2022), CLEAR_corpus_final.csv, 4724 excerpts; duui-coh-metrix 0.8.2, default pipeline (preprocessing of the 0.6.0 run: wtpsplit 1.1.0, SoMaJo 1.0.0, Stanza 1.0.0, spaCy 0.9.0)

Created 2026-12-03T13:07:51+00:00 by `easability/pca.py` from `/storage/projects/CORE/projects2/coh_metrix/clear_corpus/indices_en_0.8.2.csv`; model `/home/staff_homes/dbaumart/dev/git/ttlab-coh-metrix/src/ttlab_coh_metrix/resources/easability/text_easability_en_clear.json`. Method: Graesser, McNamara & Kulikowich (2011), see the docstring of `pca.py`.

## How to read this report

- **Loading**: correlation of an input measure with a component (−1 to +1), oriented so that a higher component score means easier text. Loadings with |l| ≥ .40 are usually read as relevant.
- **Explained variance**: share of the variance of all input measures that a component accounts for; compare with the published share (Graesser et al. 2011, TASA).
- **Marker score**: mean loading of a name's marker measures (`components.csv`, sign-adjusted so that positive = easier). About 1 = the markers load strongly on this component, about 0 = not at all. Every name is assigned to exactly one component (maximal sum of |marker score|), so a name is assigned even if no component fits it; a low marker score or a higher score on another component means the name does not fit.
- **r Lexile**: Spearman correlation of the component score with the Lexile band (higher = harder), comparable with the published correlation with DRP grade level (higher = harder). A negative value means the component is higher (easier) for easier texts. **r BT** (teacher-rated easiness, higher = easier) is expected with the opposite sign.
- **Literary / informational**: mean z score per CLEAR genre (the reference corpus has mean 0, SD 1).

## Data

- Documents: 4724, of which 23 with at least one missing input value (replaced by the corpus mean).
- Input measures: 49 of the 53 published measures.
- Not available in Coh-Metrix 3.0: 9 Ratio of function words to content words, 41 Lexical diversity—verbs, 52 Verb tense repetition, 53 Verb aspect repetition.
- Excluded: .

| Measure | Missing documents | Share |
|---|---|---|
| 44 LSA overlap—all sentences | 23 | 0.5% |

## Components compared with the original

Total explained variance of the 8 components: 63.4% (published: 67.3%).

| Component | Varimax component | Marker score | Higher marker score elsewhere | Variance | Published variance | r Lexile | Published r DRP | r BT | Literary | Informational |
|---|---|---|---|---|---|---|---|---|---|---|
| PCNARz Narrativity | 1 | 0.67 | – | 15.8% | 18.5% | -0.52 | -0.69 | +0.42 | +0.51 | -0.54 |
| PCSYNz Syntactic simplicity | 7 | 0.37 | varimax 3: 0.39 | 6.4% | 9.5% | -0.44 | -0.47 | +0.18 | +0.05 | -0.05 |
| PCCNCz Word concreteness | 4 | 0.80 | – | 6.2% | 6.3% | -0.18 | -0.23 | +0.26 | +0.32 | -0.34 |
| PCREFz Referential cohesion | 2 | 0.82 | – | 10.3% | 14.1% | +0.23 | +0.03 | +0.03 | -0.15 | +0.15 |
| PCDCz Deep cohesion | 6 | 0.90 | – | 3.9% | 5.5% | -0.04 | +0.11 | +0.03 | -0.01 | +0.01 |
| PCVERBz Verb cohesion | 8 | 0.52 | – | 5.5% | 5.4% | -0.23 | – | +0.33 | -0.06 | +0.06 |
| PCCONNz Connectivity | 5 | 0.68 | – | 8.5% | 4.1% | -0.08 | – | +0.12 | +0.36 | -0.38 |
| PCTEMPz Temporality | 3 | 0.08 | varimax 5: 0.26 | 6.8% | 4.0% | -0.29 | – | +0.18 | -0.08 | +0.08 |

## Strongest loadings per component

**PCNARz Narrativity** (Varimax component 1; markers: 6:+;8:+;16:+;3:+;2:-;1:-;19:-)

| Measure | Loading |
|---|---|
| 16 Word frequency (logarithm) | +0.85 |
| 6 Pronouns | +0.84 |
| 17 Content word frequency (logarithm) | +0.84 |
| 2 Nouns | -0.70 |
| 19 Age of acquisition | -0.70 |
| 18 Minimum word frequency per sentence | +0.68 |
| 1 Syllables per word | -0.67 |
| 23 Familiarity | +0.65 |
| 29 Modifiers per noun phrase | -0.57 |
| 8 Third-person pronouns | +0.57 |
| 50 LSA verb overlap—adjacent sentences | +0.54 |
| 24 Negations | +0.51 |
| 7 First-person pronouns | +0.49 |
| 31 Passive constructions | -0.48 |
| 27 Polysemy—multiple senses of word | +0.44 |
| 42 LSA-givenness versus newness | +0.42 |
| 5 Adverbs | +0.39 |
| 37 Noun overlap—adjacent sentences | -0.38 |
| 3 Verbs | +0.34 |
| 26 Intentional actions, events, and particles | +0.31 |
| 15 Adversative connectives | +0.31 |
| 4 Adjectives | -0.30 |

**PCSYNz Syntactic simplicity** (Varimax component 7; markers: 28:-;29:-;30:-;45:-;32:+)

| Measure | Loading |
|---|---|
| 43 LSA overlap—adjacent sentences | -0.79 |
| 44 LSA overlap—all sentences | -0.79 |
| 28 Words per sentence | -0.61 |
| 30 Words before main verb of main clause | -0.47 |
| 32 Syntactic similarity—sentences in paragraph | +0.44 |
| 29 Modifiers per noun phrase | -0.42 |
| 3 Verbs | +0.42 |
| 39 Type-token ratio | -0.32 |

**PCCNCz Word concreteness** (Varimax component 4; markers: 21:+;22:+;20:+)

| Measure | Loading |
|---|---|
| 22 Imagery | +0.91 |
| 21 Concreteness | +0.83 |
| 20 Meaningfulness | +0.67 |
| 19 Age of acquisition | -0.47 |
| 1 Syllables per word | -0.44 |
| 27 Polysemy—multiple senses of word | +0.31 |

**PCREFz Referential cohesion** (Varimax component 2; markers: 33:+;34:+;35:+;36:+;37:+;38:+)

| Measure | Loading |
|---|---|
| 38 Stem overlap—all sentences | +0.90 |
| 36 Argument overlap—all sentences | +0.90 |
| 35 Argument overlap—adjacent sentences | +0.86 |
| 34 Content word overlap—all sentences | +0.82 |
| 33 Content word overlap—adjacent sentences | +0.75 |
| 37 Noun overlap—adjacent sentences | +0.69 |
| 40 Lexical diversity—all words | -0.39 |
| 28 Words per sentence | +0.37 |
| 43 LSA overlap—adjacent sentences | +0.37 |
| 39 Type-token ratio | -0.36 |
| 44 LSA overlap—all sentences | +0.32 |

**PCDCz Deep cohesion** (Varimax component 6; markers: 11:+;47:+)

| Measure | Loading |
|---|---|
| 47 Causal cohesion | +0.93 |
| 11 Causal connectives | +0.86 |

**PCVERBz Verb cohesion** (Varimax component 8; markers: 49:+;50:+)

| Measure | Loading |
|---|---|
| 25 Causal verbs | +0.58 |
| 49 Verb overlap—adjacent | +0.55 |
| 50 LSA verb overlap—adjacent sentences | +0.50 |
| 27 Polysemy—multiple senses of word | +0.49 |
| 39 Type-token ratio | -0.48 |
| 17 Content word frequency (logarithm) | +0.37 |
| 48 Intentional cohesion | +0.35 |
| 23 Familiarity | +0.35 |
| 18 Minimum word frequency per sentence | +0.34 |
| 3 Verbs | +0.32 |
| 19 Age of acquisition | -0.32 |

**PCCONNz Connectivity** (Varimax component 5; markers: 13:+;14:+;15:+;10:+)

| Measure | Loading |
|---|---|
| 13 Logical connectives | +0.87 |
| 14 Additive connectives | +0.86 |
| 10 Connectives | +0.83 |
| 3 Verbs | +0.46 |
| 2 Nouns | -0.44 |
| 5 Adverbs | +0.41 |
| 12 Temporal connectives | +0.40 |
| 8 Third-person pronouns | +0.40 |
| 27 Polysemy—multiple senses of word | +0.36 |
| 1 Syllables per word | -0.36 |
| 4 Adjectives | -0.34 |

**PCTEMPz Temporality** (Varimax component 3; markers: 51:+;12:+)

| Measure | Loading |
|---|---|
| 46 Dissimilarity of words between sentences | -0.82 |
| 45 Dissimilarity of parts of speech between sentences | -0.73 |
| 32 Syntactic similarity—sentences in paragraph | +0.65 |
| 42 LSA-givenness versus newness | +0.55 |
| 39 Type-token ratio | -0.52 |
| 40 Lexical diversity—all words | -0.51 |
| 28 Words per sentence | -0.42 |
| 33 Content word overlap—adjacent sentences | +0.40 |
| 49 Verb overlap—adjacent | +0.31 |

## Marker scores: every name on every Varimax component

Sign-adjusted mean marker loading before orienting the components; the assignment uses the absolute values. Bold: assigned component.

| Name | Varimax 1 | Varimax 2 | Varimax 3 | Varimax 4 | Varimax 5 | Varimax 6 | Varimax 7 | Varimax 8 |
|---|---|---|---|---|---|---|---|---|
| Narrativity | **+0.67** | -0.04 | -0.00 | +0.15 | -0.35 | +0.02 | -0.05 | +0.11 |
| Syntactic simplicity | +0.17 | -0.07 | -0.39 | +0.02 | -0.03 | -0.03 | **-0.37** | +0.06 |
| Word concreteness | +0.01 | -0.05 | -0.09 | **+0.80** | -0.01 | -0.05 | -0.11 | -0.01 |
| Referential cohesion | -0.03 | **+0.82** | -0.11 | -0.04 | -0.03 | +0.03 | +0.12 | +0.05 |
| Deep cohesion | +0.09 | +0.07 | +0.01 | -0.07 | -0.07 | **+0.90** | +0.04 | -0.03 |
| Verb cohesion | +0.36 | +0.12 | -0.28 | -0.06 | +0.08 | -0.00 | -0.03 | **+0.52** |
| Connectivity | +0.22 | +0.04 | +0.02 | -0.00 | **-0.68** | +0.08 | +0.04 | -0.04 |
| Temporality | -0.05 | +0.07 | **-0.08** | +0.06 | -0.26 | +0.04 | +0.01 | +0.11 |

## Eigenvalues (unrotated PCA)

Components with eigenvalue > 1 (Kaiser criterion): 12; 8 are kept as in the original.

| Component | Eigenvalue | Explained variance | Cumulative |
|---|---|---|---|
| 1 | 10.28 | 21.0% | 21.0% |
| 2 | 5.98 | 12.2% | 33.2% |
| 3 | 5.12 | 10.4% | 43.6% |
| 4 | 2.96 | 6.0% | 49.6% |
| 5 | 1.94 | 4.0% | 53.6% |
| 6 | 1.77 | 3.6% | 57.2% |
| 7 | 1.56 | 3.2% | 60.4% |
| 8 | 1.44 | 2.9% | 63.3% |
| 9 | 1.37 | 2.8% | 66.1% |
| 10 | 1.16 | 2.4% | 68.5% |
| 11 | 1.09 | 2.2% | 70.7% |
| 12 | 1.01 | 2.1% | 72.8% |
| 13 | 1.00 | 2.0% | 74.8% |
| 14 | 0.96 | 2.0% | 76.8% |
| 15 | 0.89 | 1.8% | 78.6% |

## Input measure pairs with |r| > 0.9

Removed by Graesser et al. (2011) before their PCA; kept here, the published measures are used unchanged.

| Measure | Measure | r |
|---|---|---|
| 13 Logical connectives | 14 Additive connectives | +0.97 |
| 36 Argument overlap—all sentences | 38 Stem overlap—all sentences | +0.99 |
| 43 LSA overlap—adjacent sentences | 44 LSA overlap—all sentences | +0.92 |
