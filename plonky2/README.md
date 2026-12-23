# Plonky2

Plonky2 is a SNARK implementation based on techniques from PLONK and FRI. It is the successor of [Plonky](https://github.com/0xPolygonZero/plonky), which was based on PLONK and Halo.

Plonky2 is built for speed, and features a highly efficient recursive circuit. On a Macbook Pro, recursive proofs can be generated in about 170 ms.


## Optional CPU Merkle hashing

Enable `plonky2/runtime-simd` on the dependency used by the prover. For a
portable x86-64 release, keep the baseline compilation target. Global
`-C target-cpu=native` or `-C target-feature=+avx512f` can produce instructions
outside the guarded kernels that other machines cannot execute.

* On x86-64, Goldilocks Poseidon Merkle batches select AVX-512 (8 lanes),
  AVX2 (4 lanes), or the original scalar path. FFT and quotient packing
  still follow the compilation target.
* ARM, WASM and CUDA builds retain their original hash paths. The feature requires
  `std` and is off by default.

```sh
cargo test --release -p plonky2_field --features runtime-simd --lib runtime::
cargo test --release -p plonky2 --features runtime-simd --lib
```

### Checking prover equivalence

Enable `plonky2/runtime-simd-check` on the prover to check every dispatched
Merkle batch, including in release builds. This enables `runtime-simd` and
recomputes each leaf and parent with the original single-input functions.
It checks the count, order and raw Goldilocks limbs before returning the
batch. A mismatch panics. This costs extra CPU time and is intended for
validation. Unit tests enable these checks automatically with `runtime-simd`.
CUDA builds exclude the dispatcher and its checks.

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
