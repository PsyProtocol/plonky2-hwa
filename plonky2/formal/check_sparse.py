"""Run the sparse-round proof against the Rust tables, without cached inputs."""
import ast
import os
from pathlib import Path
import re
import subprocess
import tempfile

here = Path(__file__).resolve().parent
src = here.parent / "src" / "hash"
poseidon = (src / "poseidon.rs").read_text()
gold = (src / "poseidon_goldilocks.rs").read_text()


def table(text, name, *shape):
    match = re.search(rf"\bconst {name}\s*:[^=]+=\s*(\[.*?\])\s*;", text, re.S)
    if not match:
        raise ValueError(f"missing {name}")
    values = ast.literal_eval(re.sub(r"//[^\n]*", "", match[1]))

    def flatten(xs, dims):
        if not dims:
            if type(xs) is not int or not 0 <= xs < 0xffffffff00000001:
                raise ValueError(f"invalid field constant in {name}")
            yield xs
        else:
            if type(xs) is not list or len(xs) != dims[0]:
                raise ValueError(f"unexpected dimensions in {name}")
            for row in xs:
                yield from flatten(row, dims[1:])

    return list(flatten(values, shape))


def main():
    for name, n in [("HALF_N_FULL_ROUNDS", 4), ("N_PARTIAL_ROUNDS", 22)]:
        if not re.search(rf"\bconst {name}: usize = {n};", poseidon):
            raise ValueError(f"unexpected {name}")
    tables = {
        "roundK": table(poseidon, "ALL_ROUND_CONSTANTS", 360),
        "circ": table(gold, "MDS_MATRIX_CIRC", 12),
        "diag": table(gold, "MDS_MATRIX_DIAG", 12),
        "firstK": table(gold, "FAST_PARTIAL_FIRST_ROUND_CONSTANT", 12),
        "partialK": table(gold, "FAST_PARTIAL_ROUND_CONSTANTS", 22),
        "vs": table(gold, "FAST_PARTIAL_ROUND_VS", 22, 11),
        "hats": table(gold, "FAST_PARTIAL_ROUND_W_HATS", 22, 11),
        "initial": table(gold, "FAST_PARTIAL_ROUND_INITIAL_MATRIX", 11, 11),
    }
    lean = os.environ.get("LEAN", "lean")
    with tempfile.TemporaryDirectory() as work:
        data = "import Std\nnamespace CpuSparse\n" + "".join(
            f"def {name} : Array Nat := #{values}\n" for name, values in tables.items()
        ) + "end CpuSparse\n"
        Path(work, "CpuTables.lean").write_text(data)
        for name in ("CpuMerkle.lean", "CpuRounds.lean", "CpuSparse.lean"):
            Path(work, name).write_text((here / name).read_text())
        for args in [
            ["-o", "CpuTables.olean", "CpuTables.lean"],
            ["-o", "CpuMerkle.olean", "CpuMerkle.lean"],
            ["-o", "CpuRounds.olean", "CpuRounds.lean"],
            ["CpuSparse.lean"],
        ]:
            subprocess.run([lean, "-DwarningAsError=true", *args], cwd=work, check=True,
                           env={**os.environ, "LEAN_PATH": work})


if __name__ == "__main__":
    main()
