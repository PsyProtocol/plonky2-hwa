#!/usr/bin/env bash
# Run from a baseline Linux x86-64 build without global SIMD target flags.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
export RUST_MIN_STACK="${RUST_MIN_STACK:-16777216}"
export RUSTUP_TOOLCHAIN="${CPU_TOOLCHAIN:-nightly-2025-09-20}"
unset PLONKY2_TEST_READ_PROOF PLONKY2_TEST_WRITE_PROOF PLONKY2_TEST_WIDTH
test_args=(test --release -p plonky2)
interop=(cargo "${test_args[@]}" --test runtime_simd_interop)
if [[ $# == 0 ]]; then set -- core; fi
for suite in "$@"; do
    case "$suite" in
        core)
            cargo test --release -p plonky2_field --features runtime-simd --lib -- \
                runtime:: runtime_fft:: fused_fft_matches_naive_dft
            cargo "${test_args[@]}" --lib merkle_poseidon
            cargo "${test_args[@]}" --features runtime-simd-check --lib
            dir=$(mktemp -d)
            trap 'rm -f "$dir/plain" "$dir/simd"; rmdir "$dir"' EXIT
            PLONKY2_TEST_WIDTH=1 PLONKY2_TEST_WRITE_PROOF="$dir/plain" "${interop[@]}"
            test -s "$dir/plain"
            PLONKY2_TEST_READ_PROOF="$dir/plain" PLONKY2_TEST_WRITE_PROOF="$dir/simd" \
                "${interop[@]}" --features runtime-simd
            test -s "$dir/simd"
            PLONKY2_TEST_WIDTH=1 PLONKY2_TEST_READ_PROOF="$dir/simd" "${interop[@]}"
            ;;
        stress)
            cargo test --release -p plonky2_field --features runtime-simd --lib fft_equivalence_tests
            cargo "${test_args[@]}" --features runtime-simd-check --lib -- \
                --include-ignored --nocapture runtime_simd::stress folded_rounds_match_sparse_coefficients
            ;;
        targets)
            for flags in '-Ctarget-feature=+avx2' '-Ctarget-cpu=native'; do
                RUSTFLAGS="$flags" cargo test --release -p plonky2_field --lib arch::x86_64
            done
            cargo check -p plonky2 --target wasm32-unknown-unknown --no-default-features \
                --features runtime-simd --lib
            ;;
        cuda)
            # Use the real CUDA build script and libraries on a configured GPU host.
            PSY_REQUIRE_GPU=1 PLONKY2_GPU=1 PLONKY2_GPU_QUOTIENT=1 \
                cargo "${test_args[@]}" --features cuda,runtime-simd --lib merkle_poseidon_quotient_on_gpu
            PSY_REQUIRE_GPU=1 PLONKY2_GPU="${PLONKY2_GPU:-1}" \
                cargo test --release -p plonky2 --features cuda,runtime-simd --test gpu_pipeline
            ;;
        dispatch)
            for cpu in Nehalem Haswell Haswell,-avx2; do
                width=1
                if [[ "$cpu" == Haswell ]]; then width=4; fi
                PLONKY2_TEST_WIDTH="$width" \
                CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="${QEMU:-qemu-x86_64} -cpu $cpu" \
                    cargo test --release -p plonky2_field --features runtime-simd --lib \
                    runtime_fft::dispatch_and_padding
                PLONKY2_TEST_WIDTH="$width" \
                CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="${QEMU:-qemu-x86_64} -cpu $cpu" \
                    "${interop[@]}" --features runtime-simd -- --nocapture
            done
            ;;
        asan)
            RUSTFLAGS="-Zsanitizer=address -Cforce-frame-pointers=yes" \
                cargo test --release -p plonky2_field --target x86_64-unknown-linux-gnu \
                --features runtime-simd-check --lib runtime_fft::
            RUSTFLAGS="-Zsanitizer=address -Cforce-frame-pointers=yes" \
                cargo "${test_args[@]}" --target x86_64-unknown-linux-gnu --features runtime-simd-check \
                --lib -- runtime_simd::tests merkle_tree::tests folded_rounds_match_sparse_coefficients \
                state_layout_preserves_raw_lanes eval_fns runtime_quotient_matches_scalar test_proof_compression merkle_poseidon
            ;;
        formal)
            for module in CpuLanes CpuMul CpuMds CpuFft CpuQuotient; do
                "${LEAN:-lean}" -DwarningAsError=true "plonky2/formal/$module.lean"
            done
            python3 plonky2/formal/check_merkle_gate.py
            python3 plonky2/formal/check_sparse.py
            python3 -B plonky2/formal/test_check_kernels.py
            python3 plonky2/formal/check_kernels.py
            ;;
        *) echo "Unknown suite: $suite" >&2; exit 2 ;;
    esac
done
