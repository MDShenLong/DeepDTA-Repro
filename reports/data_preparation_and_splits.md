# Davis data preparation and frozen split report

## Scope and source contract

This stage expands the pinned DeepDTA Davis matrix, defines character encoders,
and freezes four split protocols. It does not implement or train a model. The
source sample CSV SHA-256 is `373f393008a176995773db5fd096c6efd65447008af4e92fcc2ec5aaeaef5aee`. Training code must
read frozen index files and must never create a split at runtime.

Because the upstream data license is unclear, the full 30,056-row sample table
and split CSV files remain local and Git-ignored. Generation code, configurations,
metadata, hashes, and aggregate summaries are tracked.

## Stable sample table

The table has 30056 rows and columns `sample_id`, matrix row/column,
`valid_pair_index`, drug/protein IDs, full SMILES and sequence,
`protein_sequence_hash`, `protein_sequence_group_id`, raw `kd_nm`, and converted
`pkd`. `valid_pair_index` exactly follows `np.where(~np.isnan(Y))`. `sample_id`
is a SHA-256 of explicit source IDs and matrix coordinates, never a Pandas row ID.
Raw Kd remains in nM and pKd is calculated exactly once.

There are 68 drugs, 442
protein IDs, and 379 unique protein
sequences. Identical full sequences share a content-derived SHA-256 group ID.

## Encoding

SMILES uses a fixed, public, audited character table adapted from the original
DeepDTA character vocabulary; protein uses the standard 20 amino acids. Fixed
tables are defined before any split, so validation/test frequencies cannot alter
tokens. PAD is 0 and UNK is 1. The SMILES vocabulary size is
78; the protein
vocabulary size is 22.
No observed SMILES character is unknown. Protein character `X` is non-standard
and maps safely to UNK. Encoders support right padding, right truncation, masks,
batching, decoding, and JSON round trips.

## Maximum lengths

- SMILES: max 92, P95 83.95,
  P99 88.65; selected maximum 100, so none are truncated.
- Protein: max 2549, P90 1253.00,
  P95 1389.60, P99 2024.95.
- Selected protein maximum 1500 truncates
  17 protein IDs,
  16 unique sequences, and
  1156 samples
  (3.846%).

Length 1500 preserves substantially more sequence than the original 1000-style
choice while bounding later CNN memory. Truncation can remove biologically useful
C-terminal context; full source sequences remain in the local table so the policy
can be revisited without changing raw data.

## Official DeepDTA setting1

For outer fold i, official training fold i is validation, the other four are
training, and the official test set is fixed and never used for tuning. Fold 0:

- train: 20036 samples, 68 drugs, 442 protein IDs, 379 unique sequences.
- validation: 5010 samples, 68 drugs, 442 protein IDs, 379 unique sequences.
- test: 5010 samples, 68 drugs, 442 protein IDs, 379 unique sequences.

Validation sizes across folds are 5010, 5009, 5009, 5009, and 5009; the matching
training sizes are 20036, 20037, 20037, 20037, and 20037. Test is always 5010.

## Random split

The random split uses seed 2025 and target 80/10/10. It is an unstratified sample
permutation: continuous pKd is not treated as a class and no label bins are used.

- train: 24045 samples, 68 drugs, 442 protein IDs, 379 unique sequences.
- validation: 3006 samples, 68 drugs, 442 protein IDs, 379 unique sequences.
- test: 3005 samples, 68 drugs, 442 protein IDs, 379 unique sequences.

Random split intentionally permits shared identities across sets: shared drugs
68, protein IDs
442, and identical-sequence
groups 379.
This makes it easier because the model can encounter both interaction partners'
identities during training.

## Cold-drug split

Groups are whole drug IDs. A deterministic 2,000-candidate search uses only group
sample sizes to minimize target-ratio deviation; it never inspects pKd.

- train: 23868 samples, 54 drugs, 442 protein IDs, 379 unique sequences.
- validation: 3094 samples, 7 drugs, 442 protein IDs, 379 unique sequences.
- test: 3094 samples, 7 drugs, 442 protein IDs, 379 unique sequences.

Shared drug IDs across partitions: 0.

## Cold-protein-by-sequence split

The formal protocol groups by `protein_sequence_group_id`, not protein ID. This
is **cold-protein-by-sequence**: different IDs with identical sequences cannot
cross partitions. A merely cold-protein-by-ID split is not produced because it
would leak identical input sequences.

- train: 24072 samples, 68 drugs, 354 protein IDs, 306 unique sequences.
- validation: 2992 samples, 68 drugs, 44 protein IDs, 32 unique sequences.
- test: 2992 samples, 68 drugs, 44 protein IDs, 41 unique sequences.

Shared sequence groups: 0; shared full-sequence hashes: 0.

## Integrity and leakage conclusions

Every audited partition has unique sample IDs, zero sample overlap, full union
coverage, valid indices, matching source hash, and unchanged pKd labels. All
frozen-file SHA-256 values match metadata. Random identity overlaps are reported
as expected behavior; cold-drug and cold-protein isolation constraints pass.

Cold splits better approximate prediction for genuinely unseen drugs or protein
sequences and are therefore expected to be harder than random splitting. Exact
sample ratios are secondary to keeping groups intact; observed deviations are
reported in `outputs/metrics/split_summary.csv`.

## Local rebuild and later training use

Run `python scripts/prepare_data.py`, then `python scripts/create_splits.py`, then
`python scripts/audit_splits.py`. Later training must select a committed metadata
record, verify the source/sample and split hashes, load the corresponding CSV,
and leave the official test set untouched until final evaluation.
