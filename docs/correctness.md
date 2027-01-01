# Correctness checks for compiler changes

Start with a small model that exercises the transformation and demonstrate
that the optimized path ran. Compare both exports with the same PyTorch
reference. Check every output, runtime status and any persistent state.
For a rewrite of Scratch blocks, compare observable lists and variables
before and after rewriting. Keep the smallest failing case as a regression.

## Running the checks

Install the development extras and run `npm ci --prefix benchmarks` for the
official Scratch VM. From the repository root, run the following checks.

| Check | Command |
|---|---|
| Optimization boundaries | `pytest tests/test_correctness_matrix.py tests/test_fusion_dataflow.py tests/test_rewrite_properties.py` |
| All regressions | `pytest tests/ -n auto` |
| Required VM parity | `CATTORCH_REQUIRE_VM=1 pytest tests/ -m vm -n auto` |
| Operator comparison | `python tests/opinfo_conformance.py --check` |
| Extended generation | `CATTORCH_TEST_PROFILE=extended pytest tests/test_rewrite_properties.py tests/test_correctness_matrix.py` |

Normal runs use 24 deterministic examples per property. Nightly and manual
runs use up to 250 randomized examples. Preserve the reproduction blob
from a failure and turn the minimized example into a named test.
A version mismatch skips the recorded OpInfo comparison. Unexpected
crashes, timeouts and numerical mismatches still fail the sweep.

Inspect changed documents with `python tests/export_hashes.py --diff NAME`.
After verifying behavior, record intentional changes with
`python tests/export_hashes.py --write` and rerun the export checks.

> **Browser math parity:** CI runs `@scratch/scratch-vm` under Node (V8).
> Firefox and Safari use different math libraries, so last-bit differences on
> transcendental operations across browsers aren't covered by Node CI.

## Second audit follow-up

The numbers below refer to the second correctness audit. A direct helper
test checks the helper's contract. It does not establish that a failing
input could reach the helper from an exported model.

| Finding | Resolution and regression coverage |
|---|---|
| 1.1 | Domain guards protect fractional powers, reciprocal square roots, log2 and inverse trig. The numerical matrix and VM tests cover invalid inputs. |
| 1.2 | Nonfinite maxima produce exceptional softmax rows. Tests include valid masked rows, all masked rows and top-one and top-two stacked routers. |
| 1.3 | Comparisons and minimum selection respect NaNs, including first-index selection and scatter reduction. |
| 1.4 | Layer and RMS normalization check exceptional rows. A separate test checks lgamma. General downstream arithmetic still has [Scratch limitations](supported-models.md). |
| 1.5–1.7 | Fusion records describe layout eligibility and consumed nodes. Differential tests cover tied QKV, singleton key reuse and mixed dynamic and static outputs. |
| 1.8 | Computed indices and interface indices share integer and range validation. Empty intervals reject every item. |
| 1.9 | Root metadata, literal last indices and populated text tables survive splitting. The tensor sharder rejects non-tail deletes and volatile indices. It assumes stable numeric indices and homogeneous tensor data. |
| 1.10 | VM comparisons cover procedure scope, large radix numbers and signed zero. Unit tests cover conversion beyond the finite range. |
| 1.11 | Corruption tests cover failed status, empty results, invalid and duplicate IDs, output types and invalid token text. Generation references use evaluation mode. |
| 1.12 | Half precision SVD uses float32 working values. Shared parameter identities cause incompatible block pruning and factorization to be skipped with a warning. |
| 1.13 | Helper tests cover local suffix collisions, NaN padding, partial interleaving and unsigned range checks. Empty quantization estimates skip the per-value division. |

### Additional observations

- Folded SentencePiece lookup uses lowercase comparisons and the scanner's
  character IDs. Repeated raw BPE merges keep the earliest rank. Small
  synthetic vocabularies exercise both behaviors.
- Cached attention starts at negative infinity. Recurrent ReLU branches on
  the sign. The router uses Scratch's ordering for NaN instead of testing
  self-inequality. These are defensive changes. The extreme cached score
  and recurrent accumulator examples were not reproduced in a full model.
- Layer banking preserves dtype and source size eligibility and declines
  incompatible alignments. General sharing and storage tests cover these
  paths. The original extreme combination of alignments remains unconfirmed.
- Callable Hugging Face gates, benchmark differences containing NaN,
  yielding ask blocks and missing project globals have focused checks.
- Capture already rejects unsupported embedding alpha and stepped dynamic
  slices. Expanded grouped-query heads avoid the synthetic graph mismatch.
  Empty normalization outputs are folded before the relevant kernels.
  Exact GELU at positive infinity agreed with the tested PyTorch version.
  Private linear and activation combinations excluded by their callers
  remain outside the supported interface.

## Cost of the numerical guards

The following local checks compare the first-audit working tree with the
second-audit changes. Each export ran on a 16 × 64 tensor of twos in the
official Node Scratch VM in Turbo Mode. The times include input validation
and output handling. Each of three VM runs used ten warmups followed by
eleven alternating batches of ten forwards per export. The table reports
the median of the three per-run medians in milliseconds per forward.

| Operation | Before | After | Blocks before → after | Uncompressed sprite JSON in bytes |
|---|---:|---:|---:|---:|
| Log2 | 1.548 | 1.948 | 126 → 149 | 24,273 → 28,173 |
| Row minimum | 1.241 | 1.802 | 123 → 130 | 23,884 → 25,041 |
| Greater than 1 | 1.680 | 2.167 | 130 → 149 | 25,111 → 28,449 |
| Layer normalization | 2.590 | 2.470 | 266 → 285 | 48,220 → 51,549 |
| Softmax | 2.458 | 2.481 | 284 → 293 | 51,484 → 53,017 |

The minimum guard checks both the candidate and the previous winner so
the first NaN retains its index. Log2 branches before multiplying a domain
error by the conversion factor. Ordered comparisons check the operand
Scratch might incorrectly rank higher. These checks run per element.
Softmax checks the maximum once per row. Normalization searches the input
once and only checks individual rows if it finds a NaN. Treat the small
timing differences on the last two rows as noise. These microbenchmarks
do not predict whole-model throughput.
