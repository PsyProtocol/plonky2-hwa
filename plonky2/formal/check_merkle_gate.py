"""Specialize the production verifier wrapper to symbolic wires and check its Lean contract."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

here = Path(__file__).resolve().parent
src = here.parent / "src"


def extract(work):
    gate = (src / "gates/merkle_poseidon.rs").read_text()
    poseidon = (src / "gates/poseidon.rs").read_text()
    params = (src / "hash/poseidon.rs").read_text()
    hashes = (src / "hash/hash_types.rs").read_text()
    base = (src / "gates/arithmetic_base.rs").read_text()

    def const(text, name):
        (item,) = re.findall(rf"\bconst {name}: usize = [^;]+;", text)
        return item + "\n"

    def function(text, signature, indent):
        # These items end with a closing brace at the signature indentation.
        (item,) = re.findall(rf"^{indent}.*?\b{signature}\b[^\n]*\n[\s\S]*?^{indent}\}}$", text, re.M)
        return item + "\n"

    code = const(hashes, "NUM_HASH_OUT_ELTS")
    code += "".join(const(params, n) for n in ("SPONGE_RATE", "SPONGE_CAPACITY", "SPONGE_WIDTH"))
    code += "mod poseidon {\n" + "".join("pub " + const(params, n) for n in (
        "HALF_N_FULL_ROUNDS", "N_FULL_ROUNDS_TOTAL", "N_PARTIAL_ROUNDS")) + "}\n"
    code += const(poseidon, "POSEIDON_CONSTRAINTS") + const(poseidon, "POSEIDON_WIRES")
    code += "impl ArithmeticGate {\n" + "".join(
        function(base, "const fn wire_ith_" + n, "    ")
        for n in ("multiplicand_0", "multiplicand_1", "addend", "output")) + "}\n"
    code += gate[gate.index("pub(super) const CHILDREN"):gate.index("const _: ()")].replace("pub(super)", "")
    code += function(gate, "fn poseidon_wires", "")
    code += "impl<F: Field<Extension=Sym>, const D: usize> Gate<F, D> for MerklePoseidonGate {\n"
    code += function(gate, "fn eval_unfiltered", "    ")
    code += function(gate, "fn eval_unfiltered_circuit", "    ") + "}\n"
    code += "impl<F: Field, const D: usize> CircuitBuilder<F, D> {\n"
    code += function(gate, "fn merkle_poseidon", "    ") + "}\n"
    code += "impl<F, const D: usize> PoseidonGate<F, D> {\n"
    code += poseidon[poseidon.index("    pub(crate) const WIRE_SWAP:"):poseidon.index("    /// End of wire indices")]
    code += "}\n"
    generator = "impl<const MERKLE: bool> Generator<MERKLE> {\n"
    generator += function(poseidon, "fn dependencies", "    ")
    generator += function(poseidon, "fn run_once", "    ") + "}\n"
    Path(work, "generator.rs").write_text(generator)
    return code


def main():
    with tempfile.TemporaryDirectory() as work:
        def run(*args, **opts):
            return subprocess.run(args, check=True, cwd=work, **opts)

        Path(work, "extracted.rs").write_text(extract(work))
        for name in ("merkle_symbols.rs", "merkle_generator_symbols.rs"):
            Path(work, name).write_bytes((here / name).read_bytes())
        run("rustc", "--edition=2021", "merkle_symbols.rs", "-o", "symbols")
        words = list(map(int, run("./symbols", stdout=subprocess.PIPE, text=True).stdout.split()))
        if len(words) != 139 or any(not 0 <= i <= 135 for i in words) or max(words[-4:]) >= 135:
            raise ValueError("invalid symbolic output")
        data = f"def route : Array Nat := #{words[:135]}\n"
        for name, column in zip(("outCol", "xCol", "yCol", "zCol"), words[-4:]):
            data += f"def {name} : Fin 135 := {column}\n"
        model = (here / "MerklePoseidonGate.lean").read_text()
        proof = (here / "MerkleRefinement.lean").read_text()
        proof += (here / "MerkleWitness.lean").read_text()
        Path(work, "Check.lean").write_text(model + "\nnamespace MerklePoseidonGate\n" + data + proof)
        run(os.environ.get("LEAN", "lean"), "-DwarningAsError=true", "Check.lean")


if __name__ == "__main__":
    main()
