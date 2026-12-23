# Plonky2

Plonky2 is a SNARK implementation based on techniques from PLONK and FRI. It is the successor of [Plonky](https://github.com/0xPolygonZero/plonky), which was based on PLONK and Halo.

Plonky2 is built for speed, and features a highly efficient recursive circuit. On a Macbook Pro, recursive proofs can be generated in about 170 ms.


## Optional CPU SIMD for FFTs, quotients and Merkle hashing

Enable `plonky2/runtime-simd` on the dependency used by the prover. For a
portable x86-64 release, keep the baseline compilation target. Global
`-C target-cpu=native` or `-C target-feature=+avx512f` can produce instructions
outside the guarded kernels that other machines cannot execute.

* On baseline x86-64, Goldilocks FFTs, IFFTs, padded FFTs and Poseidon
  Merkle batches select AVX-512 (8 lanes), AVX2 (4 lanes), or scalar code.
  FFTs smaller than two vectors use the original path. Explicit AVX2 and
  AVX-512 builds retain their compile-time FFT packing and representation.
  Extension fields still follow the compilation target.
* Goldilocks quotient batches without lookups use a wider runtime backend
  when available and the batch fits whole vectors. Built-in packed gates
  share that selection. Other gates keep their existing evaluators.
  Lookup circuits and `PLONKY2_QUOTIENT_REFERENCE=1` keep the reference
  quotient path.
* ARM, WASM and CUDA builds retain their original FFT and hash paths. The feature requires
  `std` and is off by default.

```sh
cargo test --release -p plonky2_field --features runtime-simd --lib -- runtime:: runtime_fft::
cargo test --release -p plonky2 --features runtime-simd --lib
```

### Checking prover equivalence

Enable `plonky2/runtime-simd-check` on the prover to check every dispatched
transform, quotient batch and Merkle batch in release builds. This enables `runtime-simd`.
It repeats the FFT butterfly stages on a scalar copy of the bit-reversed
input and recomputes Merkle digests with the single-input functions.
These checks compare raw Goldilocks words. For quotient evaluation, the
checker recomputes each batch via the reference path and compares field
values for every point and challenge before division by the vanishing
polynomial. Any mismatch panics. Use this for validation only.
Each concurrent checked FFT needs an extra 8 bytes per input element.
CUDA builds exclude the runtime dispatchers and their checks.

* **Soundness.** For fixed circuit and verifier data, the verifier accepts
  the same proofs. It still verifies Merkle paths with the single-input
  functions. The constraints and transcript rules are unchanged.
* **Completeness.** For identical leaves, equal leaf digests and equal
  compression of each ordered pair imply equal digests at every level by
  induction. With the same tree layout this preserves caps and authentication
  paths, so the verifier sees the same commitments for fixed prover inputs
  and randomness.

The checks cover the batches executed in a run. They do not formally prove
equivalence for every input or guarantee that proving always terminates.
The [Lean model](formal/README.md) proves conditional preservation of
soundness and completeness and lists the remaining implementation assumptions.

## License

Licensed under either of

* Apache License, Version 2.0, ([LICENSE-APACHE](../LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
* MIT license ([LICENSE-MIT](../LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.


### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
