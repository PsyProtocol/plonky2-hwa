# CPU FFT, quotient and Merkle equivalence

Run the CPU regression suites from the repository root on Linux x86-64.
Use a baseline build without global SIMD flags. The runner selects
`nightly-2025-09-20` unless `CPU_TOOLCHAIN` is set.

```sh
bash plonky2/formal/check_cpu.sh core
bash plonky2/formal/check_cpu.sh dispatch stress asan formal
bash plonky2/formal/check_cpu.sh targets
cargo bench -p plonky2 --features runtime-simd --bench merkle_poseidon_batched -- poseidon-batch
```

* CI runs `core` with the CPU feature matrix, checked unit tests and
  tamper rejection. A separate integration test exchanges serialized
  proofs between default and unchecked runtime-SIMD release builds in
  both directions. The public inputs are a square and the root of a
  two-level Merkle path. One reserved row forces the second compression
  through ordinary Poseidon. The verifier must reject a change to each
  public input separately.
* `dispatch` asserts the expected widths under QEMU. Set `QEMU` to the
  user-mode x86-64 emulator path if it is not named `qemu-x86_64`.
* `stress` needs AVX2. `asan` instruments the CPU tests. `formal` needs
  Lean, Python, Z3 and objdump as described below.
* `targets` runs AVX2 and native field tests without runtime dispatch,
  then checks the WASM build. Use an AVX2-capable machine with the
  `wasm32-unknown-unknown` target installed.
* On a CUDA host with the project GPU build dependencies configured,
  `bash plonky2/formal/check_cpu.sh cuda` runs the existing GPU integration
  tests and the packed Merkle quotient comparison with both features
  enabled and requires a visible GPU.
* The benchmark reports compile-time and Merkle widths separately. It
  covers a single short row, 135-element leaves and parent pairs at
  batch sizes 8 and 128. Keep `runtime-simd-check` off when benchmarking.
  The external psy-node GUTA fixture is not part of this workspace.

## MerklePoseidonGate row equivalence

`MerklePoseidonGate.lean` models a 135-wire row at extension degree 2.
It proves the swap is boolean, orders the four pairs of child words and
keeps all four capacity words zero. The reference side reconstructs an
ordinary Poseidon row with all twelve outputs and two separate arithmetic
rows. It defines the ordinary swap, delta and round residuals independently
of the packed predicate. Extension multiplication uses coefficient pairs
on the reference side and expanded coordinates on the packed side.
`input_eq`, `standard_eq` and `arithmetic_eq` establish the correspondence
under the stated field laws and shared round functions. `soundness` extends
a packed witness to a full output state and `completeness` projects it back.
Only the first four hash outputs may be observed by the caller.

`cached_eq` covers all 118 residuals, including evaluations away from
valid witnesses. It assumes the first 12 S-box wires determine the state
used by the remaining rounds. It checks the copied range and the correction
for the four relocated digest wires. Both evaluators use the same fresh
prefix and three arithmetic residuals. The model leaves the round functions
abstract and does not verify the Rust or CUDA implementations or the
security of the proof system.

The Rust test `merkle_poseidon_witness_and_each_residual` generates real
witnesses for both swap directions and eight rotations of boundary inputs.
It checks the digest and both arithmetic outputs, then changes each of
118 constrained wires separately and checks the corresponding residual.
It compares cached and scalar evaluations with the three ordinary Rust
gates for every case. The reference reconstructs the eight missing outputs
and checks all twelve output residuals again. A second test compares all
118 retained residuals on 128 random extension-field rows and coefficients.
These checks sample the correspondence between Rust and the Lean model.

### Verifier wrapper and circuit composition

Run `python3 plonky2/formal/check_merkle_gate.py` with Rust and Lean 4.16.
This also checks the standalone row proofs. The script extracts the Rust
`eval_unfiltered` wrapper, `poseidon_wires`, column functions and constants
from the checkout. It compiles them against `merkle_symbols.rs` in a temporary
directory. Each input wire has a distinct symbolic name. The harness checks
the order of all 118 residuals, the four-output Poseidon call, and the
extension gate's operands and coefficients. It emits the 135 symbolic
sources (135 denotes zero) and the base multiply-add columns.

The script appends those values and `MerkleRefinement.lean` to the row
model. Lean checks every source index and proves `rust_packed` for arbitrary
wire values under the two delegated gate contracts. The source extractor,
Rust compiler, symbolic operators and interpretation of the trace are trusted.
This check relies on the wrapper having no data-dependent control flow.
Revisit the harness if that changes. Compiled field instructions, CUDA and
the internals of the delegated gates are outside this check.

The script also checks three parts of the gate integration.

* **Builder.** The extracted `merkle_poseidon` method runs on named input
  targets at two successive rows. It must issue exactly nine copies and
  return the four digest targets. In `MerkleWitness.lean`, `builder_sound`
  and `builder_complete` relate those copy equations to ordered inputs
  and the digest. `base_slot` checks the zero-addend specialization.
  The Rust test `merkle_poseidon_builder_copy_classes` inspects actual
  representative indices for both arithmetic slots, hash inputs, unused
  slots, renewed reservations and fallback. Allocation and the compiler
  for copy constraints are tested on these cases, not formally verified.
* **Witness generation.** `merkle_generator_symbols.rs` runs the extracted
  `dependencies` and `run_once` for both swap bits, using abstract round
  functions. It checks input locations, ordered state, identical round
  calls, deltas, all 106 intermediate writes and four digest writes.
  `generator_correct` constructs a satisfying row for arbitrary inputs
  given a correct ordinary round trace. `preserved` proves generation
  leaves input columns unchanged. The boundary tests also compare actual
  ordinary and packed generator wires.
* **Recursive evaluation.** The extracted `eval_unfiltered_circuit`
  wrapper must emit the same 118 symbolic residuals as the native wrapper,
  assuming correct extension gadgets and delegated gate evaluators.
  `merkle_poseidon_recursive_residuals` additionally evaluates real targets
  against three separate gates for swap values 0, 1, 2 and a random
  extension element. It supplies no expected outputs to the generator.

`circuit_eq` composes arbitrarily many such substitutions with shared
witness wires. It assumes the same public inputs, copy constraints, other
gates and per-row coefficients. The builder must establish this mapping.
`soundness_transfer` and `completeness_transfer` show that measuring false
acceptance or honest rejection against either relation gives the same
result for the **same** protocol runs. Any error bound for the packed
backend therefore also applies when judging those runs against the
original relation. A bound for an older backend alone is insufficient.

No concrete soundness error or honest-prover success probability follows
from these statements alone. A full protocol proof would also have to
justify the verifier and prover algorithms, polynomial identities and
permutation and lookup arguments, commitment binding, FRI, transcript
sampling and the Fiat–Shamir security model.

## Quotient equivalence

`CpuQuotient.lean` models lane projection over field elements. Assuming
the selected operations preserve zero, one, addition, subtraction and
multiplication in each lane, it proves the selector-weighted accumulation,
boundary term, permutation factors, partial products and the order of the
two Horner loops. The first-factor product optimization also uses the
left identity of multiplication. The model assumes identical input columns, challenges and gate
outputs per lane. It does not verify the Rust memory layout, every gate
formula, or the compiled quotient loop.

`core` tests both supported vector widths when available, including
noncanonical inputs, partial gate batches, multiple selector groups and
nonzero accumulation buffers. It also compares each packed quotient batch
in checked proofs against the independent point-wise reference. Quotient
equivalence uses field equality because raw representatives can differ.

## FFT equivalence

`CpuFft.lean` checks raw-word carry and borrow corrections against a
65-bit specification. The small-stage proof enumerates every valid output
position after two interleaves at widths 4 and 8. The wide-stage proof
covers any positive number of vectors per half. Both compare the two
source indices, twiddle and output half to a scalar radix-2 butterfly.
Separate lemmas cover aligned zero expansion and the fused row offsets.

`fft_eq` lifts the one-layer result to any list of supported stages with
arbitrary input words and twiddles. `ifft_eq` applies the common reversal
and scaling. These theorems require identical input after bit reversal and
zero expansion, the same stage sequence, and raw multiplication equality.
The arithmetic and assembly checks below provide separate evidence for
the multiplication premise. The models do not extract the Rust loops or
prove that the cache scheduler visits every tile exactly once. They prove
equivalence to a scalar transform under these assumptions, without deriving
the DFT or inverse identity from field axioms.

`core` runs small DFT and round-trip tests, raw boundary cases, padding,
and each available backend against the layer-by-layer scalar reference.
`dispatch` also exercises the FFT selector under QEMU. `stress` adds the
full reference suite through 2^22 elements, including arbitrary root tables.
Compare baseline and runtime FFT and IFFT timings with the same compiler
and no global target flags. Leave the diagnostic checker off.

```sh
cargo bench -p plonky2_field --features fft-reference --bench fft_fusion -- 'fft_single/(fused|inverse)/(13|18)$'
cargo bench -p plonky2_field --features fft-reference,runtime-simd --bench fft_fusion -- 'fft_single/(fused|inverse)/(13|18)$'
```

## Lean proofs

Run from the repository root with Lean 4.16.0, its bundled standard library
and Python 3. The Python command checks `CpuMerkle`, `CpuRounds` and
`CpuSparse` in a temporary directory.

```sh
lean plonky2/formal/CpuQuotient.lean
python3 plonky2/formal/check_merkle_gate.py
lean plonky2/formal/CpuFft.lean
lean plonky2/formal/CpuLanes.lean
lean plonky2/formal/CpuMul.lean
lean plonky2/formal/CpuMds.lean
python3 plonky2/formal/check_sparse.py
```

Check for a successful exit and inspect the printed axiom dependencies.
The Merkle proofs use `propext` and `Quot.sound`. The witness construction
also uses `Classical.choice`. The bit-vector
proofs also use `Classical.choice` and `Lean.ofReduceBool` through
`bv_decide`. The sparse table certificate uses `native_decide` and
`Lean.ofReduceBool`. Both tactics trust Lean's native evaluation.

## What the model proves

* `CpuLanes.lean` models the single-lane operations in
  `field/src/arch/x86_64/avx{2,512}_goldilocks_field.rs`. For every pair
  of raw 64-bit words the two models agree on canonicalization (accounting
  for the AVX2 sign flip), addition and subtraction. After canonicalization
  both arithmetic results match a 65-bit reference using reduced operands.
* `CpuMul.lean` models the shared 32-bit partial products and carry schedule
  for multiplication and the separate 33-bit shift used for squaring.
  `mul64_exact` and `square64_exact` recover the full 128-bit product.
  `reduce_eq` proves the AVX2 high-dword comparisons and AVX-512 unsigned
  corrections produce identical raw words for any 128-bit input.
  `reduce_exact` proves equality modulo the Goldilocks prime.
  `mul_exact` and `square_exact` compose these results for all 64-bit inputs.
  The model interprets duplicate and blend operations as limb selection
  and assumes the hardware implements this mapping independently per lane.
* `CpuMds.lean` proves all twelve rows of the integer frequency-domain
  transform equal direct multiplication by the circulant matrix. Each half
  of the row sum including the diagonal and a folded constant is bounded by
  `265 * (2^32 - 1)`. The model uses integer arithmetic. Applying it to
  wrapping SIMD relies on addition, subtraction and constant multiplication
  commuting with reduction modulo `2^64`.
* `CpuRounds.lean` checks every supported interleave index for widths 4
  and 8. This is a separate packed-field operation. Poseidon itself uses
  lane-wise operations. The file also checks half-word recombination,
  the seventh-power S-box and the folded constant schedule for an arbitrary
  common MDS operation. The 30-round reference uses ordinary partial rounds.
* `CpuSparse.lean` proves that the 22 ordinary partial rounds and the
  optimized sparse rounds give the same residues for every input state.
  `check_sound` proves the coefficient checker correct for any common
  S-box. It introduces a fresh variable only after comparing both S-box
  inputs modulo the field. The induction instantiates that variable with
  the actual output. `tables_ok` evaluates the checker on the extracted
  tables. `packed_equivalent` connects the folded 4/22/4 schedule to the
  sparse permutation for any lane. `merkle_equivalent` transfers the
  result to the tree under the two implementation hypotheses below.
* `canon_mod` and `finish_exact` cover every 64-bit word. The Goldilocks
  modulus is `2^64 - 2^32 + 1`. A residue at least `2^32 - 1` has a unique
  64-bit representative. Below that threshold the code recomputes the
  entire digest. Thus equality modulo the field implies bit equality after
  the fallback. This models `digest_from_values` in `src/hash/poseidon.rs`.
* `absorb_same` and `sponge_exact` lift the one-permutation hypothesis
  `LaneLaw` through any number of overwrite-mode chunks, including a
  partial final chunk. A parent uses one full chunk of two ordered digests.
* `tree_exact` substitutes equal hash functions into the same logical tree
  construction. All levels agree for any depth, so any common cap or path
  extraction agrees. `prover_exact` allows adaptive calls to this oracle
  with the same witness and random tape. `completeness` transfers a baseline
  acceptance guarantee. Pointwise prover equality also preserves acceptance
  probabilities for a common distribution of coins.
* `fixed_verifier_soundness` records the consequence of an unchanged verifier
  for fixed verifier data. This part is independent of the honest prover.
  `soundness` also handles verifier data rebuilt using the tree oracle.
  The false-acceptance event is identical for every statement, arbitrary
  proof and verifier tape, so any baseline soundness bound carries over
  under the same experiment.

## Assumptions outside Lean

This is a handwritten model. The original protocol's security guarantees
are inputs. The proof does not verify Rust, LLVM, CPU instructions or the
original protocol. In particular it assumes the following.

1. Each packed lane acts independently. The packed and scalar executables
   implement `densePerm` and `sparsePerm` respectively on residues, including
   noncanonical input words. `lane_law` derives `LaneLaw` from these two
   assumptions. The individual arithmetic and frequency-domain proofs
   remain separate from this refinement step.
2. Rust supplies the modeled chunks and pairs in order, projects lanes
   correctly, implements the scalar fallback, and stores and retrieves
   the same logical tree. The model abstracts away grouping, scheduling
   and memory layout. Short rows use the existing scalar result.
3. The rest of preprocessing, proving and verification is common to both
   builds. Computations are total in the model. Dispatch safety, panics,
   resource exhaustion and termination of the executable remain separate.

`check_sparse.py` reads eight named numeric arrays from `poseidon.rs` and
`poseidon_goldilocks.rs`, checks their shapes and field ranges, and writes
only Lean data definitions. This extraction relies on the current literal
array syntax. It does not translate Rust code or authenticate the tables
against an external specification. A change common to both schedules can
preserve equivalence while changing the permutation.

## Checking compiled CPU kernels

On Linux x86-64, use Rust nightly-2025-09-20, GNU objdump (tested with
2.47), Python 3.10+ and Z3 4.13.4 with Python bindings. Run in a virtual
environment with the repository's Cargo dependencies available.

```sh
python3 -m pip install z3-solver==4.13.4.0
python3 plonky2/formal/test_check_kernels.py
python3 plonky2/formal/check_kernels.py
```

`cpu_kernels.rs` includes the original backend files by path. Its 17
entry points expose add, subtract, multiply, square, the two-output FFT add/subtract pair and all supported
interleave block sizes using the target features in `field/src/runtime.rs`.
On a fresh checkout the checker runs `cargo generate-lockfile` with the
pinned toolchain before building with `--locked`. An existing workspace
lockfile is preserved. Archive that ignored file to reproduce the exact
dependency resolution. Both Cargo and the wrapper compilation enable
`runtime-simd`. The checker builds a temporary shared library and prints its SHA-256.
It disassembles the functions and reads their constants from ELF
`.rodata`. It does not execute the library. Use `--binary PATH` to recheck
an existing verification library with the same ABI.

The checker rejects aligned vector loads from caller buffers and aligned
stores to them. The packed field ABI guarantees only eight-byte alignment.
For `vmovdqa64` loads from `.rodata`, it checks the effective address
against the vector width, assuming the usual page-aligned ELF load base.

The checker models each input word as a separate symbolic bit vector and
asks Z3 whether any output word can differ from the reference. All queries
must return UNSAT. For multiplication and squaring it first checks both
halves of the product, generalizing matched 32-bit partial products to
independent words. Then it replaces the verified register pair with
arbitrary high and low words and checks reduction. The AVX2 reference
uses the signed high-dword corrections from `CpuMul.lean`. Changes to the
register allocation or instruction set can require new cut points or
instruction models. Missing cuts, unsupported instructions and solver
timeouts fail the check.

This result covers the isolated compiled entry points. It assumes valid,
nonoverlapping input and output buffers, the indicated CPU features and
the x86-64 calling convention. It trusts objdump, the handwritten Python
instruction and reference models, their correspondence with Lean, and Z3.
It does not establish Rust memory safety or cover a differently inlined
prover binary, runtime dispatch, or the whole compiled Poseidon permutation.

The `runtime-simd-check` feature tests the implementation against scalar
outputs on executed batches. It does not discharge these assumptions.

## Hardware stress test

Run on an x86-64 AVX2 host with a baseline build. The test runs each
supported backend explicitly. Check the output for both backend names
when testing on an AVX-512 host.

```sh
cargo test --release -p plonky2 --features runtime-simd-check --lib -- \
  --include-ignored --nocapture runtime_simd::stress folded_rounds_match_sparse_coefficients
```

The fixed-seed sweep checks interleave indexing, arithmetic against widened integer remainders,
raw products and squares against the modeled reduction,
permutations and MDS against scalar operations, and raw Merkle digests
against single-input hashing. Counts include scalar tails and mixed-length
fallbacks. A separate test sweeps all four digest positions around the
ambiguity threshold, the field modulus, zero and the sign bit.

The coefficient test uses the repository's scalar sparse matrices and
single-lane folded MDS implementation. It represents each state word as
an affine expression in the original twelve inputs and fresh symbols for
S-box outputs. It checks all coefficients before sharing a new symbol for
each of the 118 S-boxes and compares all twelve final expressions. This
checks the round tables assuming correct linear operations and a common
S-box. It does not validate the compiled instructions.

## Dispatch and memory checks

On x86-64 Linux, build for the baseline target without global target
features. QEMU user mode can run the same test executable under smaller
CPU feature sets. The expected batch widths are 1 for Nehalem, 4 for
Haswell and 1 for Haswell without AVX2. Test width 8 on real hardware
supporting AVX2 and AVX-512 F, DQ, BW, CD and VL.

```sh
cargo test --release -p plonky2_field --features runtime-simd --lib runtime::
for cpu in Nehalem Haswell Haswell,-avx2; do
  CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="qemu-x86_64 -cpu $cpu" \
    cargo test --release -p plonky2 --features runtime-simd --lib -- \
    --test-threads=1 --nocapture runtime_simd::tests state_layout_preserves_raw_lanes
done
cargo test --release -p plonky2 --features runtime-simd --lib -- \
  --nocapture runtime_simd::tests state_layout_preserves_raw_lanes
```

The lane conversion module forbids unsafe code. Its layout test checks
each raw word before and after conversion using distinct noncanonical
representatives. The packed-field implementations and target-feature
entry points still contain unsafe operations. Run AddressSanitizer on
the exercised CPU paths with a supported nightly toolchain.

```sh
RUSTFLAGS="-Zsanitizer=address -Cforce-frame-pointers=yes" RUST_MIN_STACK=16777216 \
  cargo +nightly-2025-09-20 test --release --target x86_64-unknown-linux-gnu \
  -p plonky2 --features runtime-simd-check --lib -- runtime_simd::tests \
  merkle_tree::tests folded_rounds_match_sparse_coefficients state_layout_preserves_raw_lanes
```
