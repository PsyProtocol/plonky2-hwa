#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};
use core::marker::PhantomData;

use crate::field::extension::{Extendable, FieldExtension};
use crate::hash::hash_types::{HashOut, HashOutTarget, MerkleCapTarget, RichField};
use crate::hash::hashing::PlonkyPermutation;
use crate::hash::merkle_tree::MerkleCap;
use crate::iop::ext_target::ExtensionTarget;
use crate::iop::target::Target;
use crate::plonk::circuit_builder::CircuitBuilder;
use crate::plonk::config::{AlgebraicHasher, GenericHashOut, Hasher};

/// Observes prover messages, and generates challenges by hashing the transcript, a la Fiat-Shamir.
#[derive(Clone, Debug)]
pub struct Challenger<F: RichField, H: Hasher<F>> {
    scalar_state: [[u8; 32]; 4],
    scalar_tokens: Vec<[u8; 32]>,
    pub(crate) sponge_state: H::Permutation,
    pub(crate) input_buffer: Vec<F>,
    output_buffer: Vec<F>,
}

/// Observes prover messages, and generates verifier challenges based on the transcript.
///
/// The implementation is roughly based on a duplex sponge with a Rescue permutation. Note that in
/// each round, our sponge can absorb an arbitrary number of prover messages and generate an
/// arbitrary number of verifier challenges. This might appear to diverge from the duplex sponge
/// design, but it can be viewed as a duplex sponge whose inputs are sometimes zero (when we perform
/// multiple squeezes) and whose outputs are sometimes ignored (when we perform multiple
/// absorptions). Thus the security properties of a duplex sponge still apply to our design.
impl<F: RichField, H: Hasher<F>> Challenger<F, H> {
    pub fn new() -> Challenger<F, H> {
        Challenger {
            scalar_state: [[0; 32]; 4],
            scalar_tokens: Vec::new(),
            sponge_state: H::Permutation::new(core::iter::repeat(F::ZERO)),
            input_buffer: Vec::with_capacity(H::Permutation::RATE),
            output_buffer: Vec::with_capacity(H::Permutation::RATE),
        }
    }

    pub fn observe_element(&mut self, element: F) {
        // Any buffered outputs are now invalid, since they wouldn't reflect this input.
        self.output_buffer.clear();

        self.input_buffer.push(element);
        if H::USE_SCALAR_TRANSCRIPT {
            if self.input_buffer.len() == 3 {
                self.scalar_flush_words();
            }
            return;
        }

        if self.input_buffer.len() == H::Permutation::RATE {
            self.duplexing();
        }
    }

    fn scalar_token(&mut self, t: [u8; 32]) {
        // A full block leaves no pending tokens for get_challenge to detect.
        self.output_buffer.clear();
        self.scalar_tokens.push(t);
        if self.scalar_tokens.len() == 3 {
            H::scalar_transcript_round(&mut self.scalar_state, &self.scalar_tokens, 1);
            self.scalar_tokens.clear();
        }
    }
    fn scalar_flush_words(&mut self) {
        if self.input_buffer.is_empty() {
            return;
        }
        let packet = Self::scalar_pack_words(&self.input_buffer);
        self.input_buffer.clear();
        self.scalar_token(packet);
    }

    fn scalar_pack_words(words: &[F]) -> [u8; 32] {
        // A high length bit distinguishes packets of one, two, or three words.
        let mut packet = [0; 32];
        packet[8 * words.len()] = 1;
        for (i, word) in words.iter().enumerate() {
            packet[8 * i..8 * i + 8].copy_from_slice(&word.to_canonical_u64().to_le_bytes());
        }
        packet
    }

    /// Prepare observe_element(nonce) followed by get_challenge() for scalar grinding.
    /// Observing the nonce discards any previously squeezed outputs.
    pub(crate) fn scalar_pow_response(&self) -> impl Fn(F) -> F {
        let mut words = [F::ZERO; 3];
        let nonce_index = self.input_buffer.len();
        words[..nonce_index].copy_from_slice(&self.input_buffer);

        let token_index = self.scalar_tokens.len();
        let mut prefix = [[0; 32]; 3];
        prefix[..token_index].copy_from_slice(&self.scalar_tokens);
        prefix[token_index] = Self::scalar_pack_words(&words[..=nonce_index]);
        let initial_state = self.scalar_state;

        move |nonce| {
            let mut state = initial_state;
            let mut block = prefix;
            let offset = 8 * nonce_index;
            block[token_index][offset..offset + 8]
                .copy_from_slice(&nonce.to_canonical_u64().to_le_bytes());
            let count = token_index + 1;
            let pending = if count == block.len() {
                H::scalar_transcript_round(&mut state, &block, 1);
                &block[..0]
            } else {
                &block[..count]
            };
            H::scalar_transcript_round(&mut state, pending, 2 + pending.len() as u64)[2]
        }
    }

    pub fn observe_extension_element<const D: usize>(&mut self, element: &F::Extension)
    where
        F: RichField + Extendable<D>,
    {
        self.observe_elements(&element.to_basefield_array());
    }

    pub fn observe_elements(&mut self, elements: &[F]) {
        for &element in elements {
            self.observe_element(element);
        }
    }

    pub fn observe_extension_elements<const D: usize>(&mut self, elements: &[F::Extension])
    where
        F: RichField + Extendable<D>,
    {
        for element in elements {
            self.observe_extension_element(element);
        }
    }

    pub fn observe_hash<OH: Hasher<F>>(&mut self, hash: OH::Hash) {
        // The outer Merkle hasher contributes a tagged scalar. Hashes from
        // the inner hasher (including the public-input hash) contribute field words.
        if H::USE_SCALAR_TRANSCRIPT && core::any::TypeId::of::<OH>() == core::any::TypeId::of::<H>()
        {
            assert_eq!(OH::HASH_SIZE, 32, "scalar transcript requires 32-byte digests");
            let digest = hash.to_bytes().try_into()
                .expect("scalar digest serialization must contain 32 bytes");
            self.scalar_flush_words();
            let mut tag = [0; 32];
            tag[25] = 1;
            self.scalar_token(tag);
            self.scalar_token(digest);
            return;
        }
        self.observe_elements(&hash.to_vec())
    }

    pub fn observe_cap<OH: Hasher<F>>(&mut self, cap: &MerkleCap<F, OH>) {
        for &hash in &cap.0 {
            self.observe_hash::<OH>(hash);
        }
    }

    pub fn get_challenge(&mut self) -> F {
        // If we have buffered inputs, we must perform a duplexing so that the challenge will
        // reflect them. Or if we've run out of outputs, we must perform a duplexing to get more.
        if H::USE_SCALAR_TRANSCRIPT {
            if !self.input_buffer.is_empty() || !self.scalar_tokens.is_empty() {
                self.output_buffer.clear();
            }
            if self.output_buffer.is_empty() {
                self.scalar_flush_words();
                let tag = 2 + self.scalar_tokens.len() as u64;
                let v = H::scalar_transcript_round(&mut self.scalar_state, &self.scalar_tokens, tag);
                self.scalar_tokens.clear();
                self.output_buffer.extend(v);
            }
            return self.output_buffer.pop().unwrap();
        }
        if !self.input_buffer.is_empty() || self.output_buffer.is_empty() {
            self.duplexing();
        }

        self.output_buffer
            .pop()
            .expect("Output buffer should be non-empty")
    }

    pub fn get_n_challenges(&mut self, n: usize) -> Vec<F> {
        (0..n).map(|_| self.get_challenge()).collect()
    }

    pub fn get_hash(&mut self) -> HashOut<F> {
        HashOut {
            elements: [
                self.get_challenge(),
                self.get_challenge(),
                self.get_challenge(),
                self.get_challenge(),
            ],
        }
    }

    pub fn get_extension_challenge<const D: usize>(&mut self) -> F::Extension
    where
        F: RichField + Extendable<D>,
    {
        let mut arr = [F::ZERO; D];
        arr.copy_from_slice(&self.get_n_challenges(D));
        F::Extension::from_basefield_array(arr)
    }

    pub fn get_n_extension_challenges<const D: usize>(&mut self, n: usize) -> Vec<F::Extension>
    where
        F: RichField + Extendable<D>,
    {
        (0..n)
            .map(|_| self.get_extension_challenge::<D>())
            .collect()
    }

    /// Absorb any buffered inputs. After calling this, the input buffer will be empty, and the
    /// output buffer will be full.
    fn duplexing(&mut self) {
        assert!(self.input_buffer.len() <= H::Permutation::RATE);

        // Overwrite the first r elements with the inputs. This differs from a standard sponge,
        // where we would xor or add in the inputs. This is a well-known variant, though,
        // sometimes called "overwrite mode".
        self.sponge_state
            .set_from_iter(self.input_buffer.drain(..), 0);

        // Apply the permutation.
        self.sponge_state.permute();

        self.output_buffer.clear();
        self.output_buffer
            .extend_from_slice(self.sponge_state.squeeze());
    }

    pub fn compact(&mut self) -> H::Permutation {
        assert!(
            !H::USE_SCALAR_TRANSCRIPT,
            "scalar transcript state cannot be exported as a Goldilocks permutation"
        );
        if !self.input_buffer.is_empty() {
            self.duplexing();
        }
        self.output_buffer.clear();
        self.sponge_state
    }
}

impl<F: RichField, H: AlgebraicHasher<F>> Default for Challenger<F, H> {
    fn default() -> Self {
        Self::new()
    }
}

/// A recursive version of `Challenger`. The main difference is that `RecursiveChallenger`'s input
/// buffer can grow beyond `H::Permutation::RATE`. This is so that `observe_element` etc do not need access
/// to the `CircuitBuilder`.
#[derive(Debug)]
pub struct RecursiveChallenger<F: RichField + Extendable<D>, H: AlgebraicHasher<F>, const D: usize>
{
    sponge_state: H::AlgebraicPermutation,
    input_buffer: Vec<Target>,
    output_buffer: Vec<Target>,
    __: PhantomData<(F, H)>,
}

impl<F: RichField + Extendable<D>, H: AlgebraicHasher<F>, const D: usize>
    RecursiveChallenger<F, H, D>
{
    pub fn new(builder: &mut CircuitBuilder<F, D>) -> Self {
        let zero = builder.zero();
        Self {
            sponge_state: H::AlgebraicPermutation::new(core::iter::repeat(zero)),
            input_buffer: Vec::new(),
            output_buffer: Vec::new(),
            __: PhantomData,
        }
    }

    pub fn from_state(sponge_state: H::AlgebraicPermutation) -> Self {
        Self {
            sponge_state,
            input_buffer: vec![],
            output_buffer: vec![],
            __: PhantomData,
        }
    }

    pub fn observe_element(&mut self, target: Target) {
        // Any buffered outputs are now invalid, since they wouldn't reflect this input.
        self.output_buffer.clear();

        self.input_buffer.push(target);
    }

    pub fn observe_elements(&mut self, targets: &[Target]) {
        for &target in targets {
            self.observe_element(target);
        }
    }

    pub fn observe_hash(&mut self, hash: &HashOutTarget) {
        self.observe_elements(&hash.elements)
    }

    pub fn observe_cap(&mut self, cap: &MerkleCapTarget) {
        for hash in &cap.0 {
            self.observe_hash(hash)
        }
    }

    pub fn observe_extension_element(&mut self, element: ExtensionTarget<D>) {
        self.observe_elements(&element.0);
    }

    pub fn observe_extension_elements(&mut self, elements: &[ExtensionTarget<D>]) {
        for &element in elements {
            self.observe_extension_element(element);
        }
    }

    pub fn get_challenge(&mut self, builder: &mut CircuitBuilder<F, D>) -> Target {
        self.absorb_buffered_inputs(builder);

        if self.output_buffer.is_empty() {
            // Evaluate the permutation to produce `r` new outputs.
            self.sponge_state = builder.permute::<H>(self.sponge_state);
            self.output_buffer = self.sponge_state.squeeze().to_vec();
        }

        self.output_buffer
            .pop()
            .expect("Output buffer should be non-empty")
    }

    pub fn get_n_challenges(
        &mut self,
        builder: &mut CircuitBuilder<F, D>,
        n: usize,
    ) -> Vec<Target> {
        (0..n).map(|_| self.get_challenge(builder)).collect()
    }

    pub fn get_hash(&mut self, builder: &mut CircuitBuilder<F, D>) -> HashOutTarget {
        HashOutTarget {
            elements: [
                self.get_challenge(builder),
                self.get_challenge(builder),
                self.get_challenge(builder),
                self.get_challenge(builder),
            ],
        }
    }

    pub fn get_extension_challenge(
        &mut self,
        builder: &mut CircuitBuilder<F, D>,
    ) -> ExtensionTarget<D> {
        self.get_n_challenges(builder, D).try_into().unwrap()
    }

    pub fn get_n_extension_challenges(
        &mut self,
        builder: &mut CircuitBuilder<F, D>,
        n: usize,
    ) -> Vec<ExtensionTarget<D>> {
        (0..n)
            .map(|_| self.get_extension_challenge(builder))
            .collect()
    }

    /// Absorb any buffered inputs. After calling this, the input buffer will be empty, and the
    /// output buffer will be full.
    fn absorb_buffered_inputs(&mut self, builder: &mut CircuitBuilder<F, D>) {
        if self.input_buffer.is_empty() {
            return;
        }

        for input_chunk in self.input_buffer.chunks(H::AlgebraicPermutation::RATE) {
            // Overwrite the first r elements with the inputs. This differs from a standard sponge,
            // where we would xor or add in the inputs. This is a well-known variant, though,
            // sometimes called "overwrite mode".
            self.sponge_state.set_from_slice(input_chunk, 0);
            self.sponge_state = builder.permute::<H>(self.sponge_state);
        }

        self.output_buffer = self.sponge_state.squeeze().to_vec();

        self.input_buffer.clear();
    }

    pub fn compact(&mut self, builder: &mut CircuitBuilder<F, D>) -> H::AlgebraicPermutation {
        self.absorb_buffered_inputs(builder);
        self.output_buffer.clear();
        self.sponge_state
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use alloc::vec::Vec;

    use crate::field::types::Sample;
    use crate::iop::challenger::{Challenger, RecursiveChallenger};
    use crate::iop::generator::generate_partial_witness;
    use crate::iop::target::Target;
    use crate::iop::witness::{PartialWitness, Witness};
    use crate::plonk::circuit_builder::CircuitBuilder;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::{GenericConfig, PoseidonGoldilocksConfig};

    // A deterministic test round makes each squeeze distinguishable without a
    // dependency on the outer wrapper's field implementation.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct TestTranscript<const BYTES: usize>;

    type Fp = crate::field::goldilocks_field::GoldilocksField;
    use crate::field::types::{Field, PrimeField64};
    use crate::hash::poseidon::PoseidonHash;
    use crate::plonk::config::Hasher;

    impl<const BYTES: usize> Hasher<Fp> for TestTranscript<BYTES> {
        const USE_SCALAR_TRANSCRIPT: bool = true;
        const HASH_SIZE: usize = BYTES;
        type Hash = <PoseidonHash as Hasher<Fp>>::Hash;
        type Permutation = <PoseidonHash as Hasher<Fp>>::Permutation;

        fn scalar_transcript_round(state: &mut [[u8; 32]; 4], inputs: &[[u8; 32]], tag: u64) -> [Fp; 3] {
            let mut value = Fp::from_canonical_u64(u64::from_le_bytes(state[0][..8].try_into().unwrap()));
            value = value * Fp::TWO + Fp::from_canonical_u64(tag);
            for &byte in inputs.iter().flatten() {
                value = value * Fp::TWO + Fp::from_canonical_u8(byte);
            }
            state[0][..8].copy_from_slice(&value.to_canonical_u64().to_le_bytes());
            [value, value + Fp::ONE, value + Fp::TWO]
        }

        fn hash_no_pad(input: &[Fp]) -> Self::Hash {
            PoseidonHash::hash_no_pad(input)
        }

        fn two_to_one(left: Self::Hash, right: Self::Hash) -> Self::Hash {
            PoseidonHash::two_to_one(left, right)
        }
    }

    #[test]
    fn scalar_pending_inputs_invalidate_cached_challenges() {
        let mut challenger = Challenger::<Fp, TestTranscript<32>>::new();
        let mut reference = challenger.clone();
        challenger.get_challenge();
        reference.get_challenge();
        // Simulate an absorption path that leaves cached challenges behind.
        challenger.input_buffer.push(Fp::ONE);
        reference.observe_element(Fp::ONE);
        assert_eq!(challenger.get_challenge(), reference.get_challenge());
        challenger.scalar_tokens.push([0; 32]);
        reference.scalar_token([0; 32]);
        assert_eq!(challenger.get_challenge(), reference.get_challenge());
        for _ in 0..3 {
            challenger.scalar_token([0; 32]);
        }
        assert!(challenger.scalar_tokens.is_empty());
        assert!(challenger.output_buffer.is_empty());
    }

    #[test]
    fn scalar_pow_matches_observe_and_squeeze() {
        type H = TestTranscript<32>;
        for count in 0..9 {
            let mut challenger = Challenger::<Fp, H>::new();
            challenger.get_challenge();
            for i in 0..count {
                challenger.observe_element(Fp::from_canonical_u64(i + 1));
            }
            let response = challenger.scalar_pow_response();
            for nonce in [Fp::ZERO, Fp::ONE, Fp::NEG_ONE] {
                let mut reference = challenger.clone();
                reference.observe_element(nonce);
                assert_eq!(response(nonce), reference.get_challenge());
            }
        }
    }

    #[test]
    #[should_panic(expected = "scalar transcript requires 32-byte digests")]
    fn scalar_rejects_incompatible_digest_size() {
        type H = TestTranscript<16>;
        let mut challenger = Challenger::<Fp, H>::new();
        challenger.observe_hash::<H>(H::hash_no_pad(&[Fp::ONE]));
    }

    #[test]
    fn no_duplicate_challenges() {
        const D: usize = 2;
        type C = PoseidonGoldilocksConfig;
        type F = <C as GenericConfig<D>>::F;
        let mut challenger = Challenger::<F, <C as GenericConfig<D>>::InnerHasher>::new();
        let mut challenges = Vec::new();

        for i in 1..10 {
            challenges.extend(challenger.get_n_challenges(i));
            challenger.observe_element(F::rand());
        }

        let dedup_challenges = {
            let mut dedup = challenges.clone();
            dedup.dedup();
            dedup
        };
        assert_eq!(dedup_challenges, challenges);
    }

    /// Tests for consistency between `Challenger` and `RecursiveChallenger`.
    #[test]
    fn test_consistency() {
        const D: usize = 2;
        type C = PoseidonGoldilocksConfig;
        type F = <C as GenericConfig<D>>::F;

        // These are mostly arbitrary, but we want to test some rounds with enough inputs/outputs to
        // trigger multiple absorptions/squeezes.
        let num_inputs_per_round = [2, 5, 3];
        let num_outputs_per_round = [1, 2, 4];

        // Generate random input messages.
        let inputs_per_round: Vec<Vec<F>> = num_inputs_per_round
            .iter()
            .map(|&n| F::rand_vec(n))
            .collect();

        let mut challenger = Challenger::<F, <C as GenericConfig<D>>::InnerHasher>::new();
        let mut outputs_per_round: Vec<Vec<F>> = Vec::new();
        for (r, inputs) in inputs_per_round.iter().enumerate() {
            challenger.observe_elements(inputs);
            outputs_per_round.push(challenger.get_n_challenges(num_outputs_per_round[r]));
        }

        let config = CircuitConfig::standard_recursion_config();
        let mut builder = CircuitBuilder::<F, D>::new(config);
        let mut recursive_challenger =
            RecursiveChallenger::<F, <C as GenericConfig<D>>::InnerHasher, D>::new(&mut builder);
        let mut recursive_outputs_per_round: Vec<Vec<Target>> = Vec::new();
        for (r, inputs) in inputs_per_round.iter().enumerate() {
            recursive_challenger.observe_elements(&builder.constants(inputs));
            recursive_outputs_per_round.push(
                recursive_challenger.get_n_challenges(&mut builder, num_outputs_per_round[r]),
            );
        }
        let circuit = builder.build::<C>();
        let inputs = PartialWitness::new();
        let witness =
            generate_partial_witness(inputs, &circuit.prover_only, &circuit.common).unwrap();
        let recursive_output_values_per_round: Vec<Vec<F>> = recursive_outputs_per_round
            .iter()
            .map(|outputs| witness.get_targets(outputs))
            .collect();

        assert_eq!(outputs_per_round, recursive_output_values_per_round);
    }
}
