//! Compare recursive verification with and without arithmetic in Merkle rows.
//! RAYON_NUM_THREADS=8 cargo run --release -p plonky2 --example bench_merkle_poseidon -- 13 12
//! With --features cuda, set PLONKY2_GPU=1 PLONKY2_GPU_QUOTIENT=1.
//! Counts exclude the inner proof and warmup. PSY_REQUIRE_GPU=1 rejects CPU runs.
use std::time::Instant;

use anyhow::{ensure, Result};
use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::gates::noop::NoopGate;
use plonky2::iop::witness::{PartialWitness, WitnessWrite};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::CircuitConfig;
use plonky2::plonk::config::PoseidonGoldilocksConfig;

type C = PoseidonGoldilocksConfig;
type Builder = CircuitBuilder<GoldilocksField, 2>;

#[cfg(feature = "cuda")]
#[derive(Default)]
struct QuotientCounts {
    gpu: u64,
    cpu: u64,
    mismatch: u64,
}

fn main() -> Result<()> {
    let require_gpu = std::env::var("PSY_REQUIRE_GPU").as_deref() == Ok("1");
    ensure!(
        !require_gpu || cfg!(feature = "cuda"),
        "GPU required, build with --features cuda"
    );
    let mut args = std::env::args().skip(1);
    let bits: usize = args.next().unwrap_or_else(|| "13".into()).parse()?;
    let rounds: usize = args.next().unwrap_or_else(|| "12".into()).parse()?;
    ensure!((2..usize::BITS as usize).contains(&bits) && rounds > 0);
    let config = CircuitConfig::standard_recursion_config();
    let mut builder = Builder::new(config.clone());
    for _ in 0..(1 << (bits - 1)) + 1 {
        builder.add_gate(NoopGate, vec![]);
    }
    let inner = builder.build::<C>();
    ensure!(inner.common.degree_bits() == bits);
    let proof = inner.prove(PartialWitness::new())?;
    let mut circuits = Vec::new();
    for packed in [false, true] {
        let mut b = Builder::new(config.clone());
        let pt = b.add_virtual_proof_with_pis(&inner.common);
        let count = if packed {
            let rows = pt.proof.opening_proof.num_merkle_compressions();
            ensure!(rows > 0);
            b.reserve_merkle_poseidon_rows(rows);
            rows
        } else {
            0
        };
        let vd = b.add_virtual_verifier_data(config.fri_config.cap_height);
        b.verify_proof::<C>(&pt, &vd, &inner.common);
        let gates = b.num_gates();
        let data = b.build::<C>();
        let mut pw = PartialWitness::new();
        pw.set_proof_with_pis_target(&pt, &proof)?;
        pw.set_verifier_data_target(&vd, &inner.verifier_only)?;
        println!(
            "reserved={count} gates_before_build={gates} degree_bits={}",
            data.common.degree_bits()
        );
        circuits.push((data, pw));
    }
    let mut samples = [Vec::new(), Vec::new()];
    #[cfg(feature = "cuda")]
    let mut counts = [QuotientCounts::default(), QuotientCounts::default()];
    for i in 0..=rounds {
        for j in [i % 2, 1 - i % 2] {
            let (data, pw) = &circuits[j];
            let witness = pw.clone();
            #[cfg(feature = "cuda")]
            let before = plonky2::gpu::stats();
            let start = Instant::now();
            let outer = data.prove(witness)?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            #[cfg(feature = "cuda")]
            if i != 0 {
                let after = plonky2::gpu::stats();
                counts[j].gpu += after.quotient_gpu - before.quotient_gpu;
                counts[j].cpu += after.quotient_cpu - before.quotient_cpu;
                counts[j].mismatch += after.quotient_mismatch - before.quotient_mismatch;
            }
            data.verify(outer)?;
            if i != 0 {
                samples[j].push(ms);
            }
        }
    }
    for (j, mut times) in samples.into_iter().enumerate() {
        let label = ["standard", "packed"][j];
        times.sort_by(f64::total_cmp);
        let median = (times[(rounds - 1) / 2] + times[rounds / 2]) / 2.;
        print!("{label} rounds={rounds} median_ms={median:.2}");
        #[cfg(feature = "cuda")]
        {
            let c = &counts[j];
            println!(
                " quotient_gpu={} quotient_cpu_fallback={} quotient_mismatch={} cpu_only={}",
                c.gpu,
                c.cpu,
                c.mismatch,
                (rounds as u64).saturating_sub(c.gpu + c.cpu)
            );
            ensure!(c.mismatch == 0, "{label}: CPU/GPU quotient mismatch");
            ensure!(
                !require_gpu || (c.gpu == rounds as u64 && c.cpu == 0),
                "{label}: not all measured quotients ran on GPU"
            );
        }
        #[cfg(not(feature = "cuda"))]
        println!(" cpu_only={rounds}");
    }
    Ok(())
}
