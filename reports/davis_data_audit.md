# Davis data acquisition and audit

## Scope

This is a read-only structural audit of the Davis files distributed in the
official DeepDTA author repository. It does not create modeling samples, define
new splits, encode sequences, or train a model.

## Source, version, and citation

- Repository: https://github.com/hkmztrk/DeepDTA
- Immutable source commit: `a546a8433a6822e958f36171c4356ad6f414d623`
- Retrieval time (UTC): `2026-07-15T03:38:03.029242+00:00`
- DeepDTA citation: Ozturk H, Ozgur A, Ozkirimli E. *DeepDTA: deep drug-target
  binding affinity prediction.* Bioinformatics 34(17), i821-i829 (2018).
  doi:10.1093/bioinformatics/bty593.
- Original Davis citation: Davis MI et al. *Comprehensive analysis of kinase
  inhibitor selectivity.* Nature Biotechnology 29, 1046-1051 (2011).
  doi:10.1038/nbt.1990.

The repository and its data directory did not provide a clear license statement
during this audit. The manifest therefore records `license_status: unclear`.
Public visibility is not treated as permission to redistribute; raw files remain
Git-ignored.

## Downloaded files and hashes

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `data/raw/deepdta_davis/ligands_can.txt` | 5306 | `141094d99510a52091d2ea1b05be7c1f66b2c5fcaeeeb261eaf4cbf2128bde6d` |
| `data/raw/deepdta_davis/proteins.txt` | 355211 | `187cedeee10cd3b58af915a2861a5ed0c4ff42a2d728f4dea5e0b47e3d75b291` |
| `data/raw/deepdta_davis/Y` | 240605 | `9855c4f234ec6dd18295b0e0cd6ee54214cafa908c6eb1d447b47d454fc0294a` |
| `data/raw/deepdta_davis/folds/train_fold_setting1.txt` | 166040 | `bb7a63b2178c40a4e2417bc701b95511407787fa5eabb6a43a695fe6bd722f56` |
| `data/raw/deepdta_davis/folds/test_fold_setting1.txt` | 33252 | `c97589fa2fae318b01870854af0ab6fdd155dd38524cc6ac1d0319418ac6d568` |
| `data/raw/deepdta_davis/README.md` | 3454 | `d9e9dc9091e5915e520b394eb1950726c8073421ac8d443b6382fcc4534283a3` |

Every URL is a `raw.githubusercontent.com` URL pinned to the commit above. The
downloader rejects empty and HTML responses, writes into a temporary file, and
uses an atomic replace only after validation.

## Raw structure and observed counts

- `ligands_can.txt`: JSON object; insertion order maps its 68
  canonical SMILES records to matrix rows.
- `proteins.txt`: JSON object; insertion order maps its 442
  amino-acid sequences to matrix columns.
- `Y`: restricted-unpickled NumPy array with shape
  `[68, 442]` and Kd values in nM.
- Missing representation: `IEEE NaN`.
- Matrix cells: 30056; missing:
  0; valid experimental pairs:
  30056.

SMILES empty records: 0; duplicate-value
groups: 0. Protein empty
records: 0; duplicate-value groups:
18.

The observed scale matches
the commonly reported DeepDTA Davis scale of 68 drugs, 442 proteins, and 30,056
pairs. This statement is based on the downloaded files rather than assumed
constants.

## Sequence and character audit

- SMILES length: min 39, median
  60.5, max
  92.
- Protein length: min 244, median
  707.0, max
  2549.
- SMILES characters: `#().123456789=BCFINOPSlr`
- Protein characters: `ACDEFGHIKLMNPQRSTVWXY`

Per-record lengths are in `outputs/metrics/davis_entity_lengths.csv`; plots are
in `outputs/figures/`. These generated artifacts are Git-ignored and can be
regenerated.

## Kd and pKd

The source Kd unit is nM. DeepDTA documents the conversion:

`pKd = -log10(Kd_nM / 1e9)`

- Raw Kd range: 0.016 to 10000 nM.
- Converted pKd range: 5 to 10.7958800173.

The conversion function rejects zero, negative, infinite, and (by default)
missing inputs. It can explicitly preserve NaN when requested. Raw `Y` is never
modified; Kd and pKd remain separately named.

## Official fold structure and mapping

- Training/validation partition file: five disjoint lists of sizes
  `[5010, 5009, 5009, 5009, 5009]`; union size 25046.
- Fixed test list size: 5010.
- Coverage: 30056 of
  30056 valid matrix entries.
- Out-of-range indices: 0.
- Duplicate indices: 0.
- Train/test overlap: 0.

Fold indices address the arrays returned by `np.where(~np.isnan(Y))`, not the
raw flattened matrix directly. The row array gives the drug index and the column
array gives the protein index. The test set is one fixed list shared across the
five cross-validation choices; the five training lists are partitions used to
construct training/validation combinations.

## Data quality and version risks

- The files parsed consistently: dictionary sizes match matrix axes and the fold
  union covers every valid pair exactly once across train partitions and test.
- A pickle is not intrinsically safe. This project uses a restricted unpickler
  that permits only the NumPy reconstruction globals needed by `Y`; it does not
  execute repository scripts.
- Sequence identity quality and biological identifier correctness are not
  repaired in this stage. The audit preserves the author-repository version.
- License status remains unclear, so raw data must not be committed or
  redistributed from this repository without separate permission review.

## Why the TDC version is not mixed here

TDC may normalize, filter, or revise targets and samples. That can change protein
and pair counts, identifiers, ordering, and consequently every fold index. Mixing
TDC entities or affinities with the DeepDTA matrices/folds would create a dataset
with invalid provenance and potentially incorrect index mappings. TDC may later
serve as an explicitly separate cross-check, never as an in-place replacement.

## Next-stage recommendation

Freeze derived sample indices from this exact manifest and commit only those
small provenance/split artifacts. Build vocabularies from fixed public alphabets
or training data only, validate leakage separately for random, cold-drug, and
cold-protein protocols, and keep the official fixed test fold distinct from any
new pedagogical split design.
