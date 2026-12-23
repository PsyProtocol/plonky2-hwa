"""Translation validation for the isolated x86-64 Goldilocks entry points.

Only straight-line instructions emitted by the pinned compiler are supported.
An unknown instruction, addressing mode, missing store, or solver timeout fails.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

import z3 as z

ROOT = Path(__file__).resolve().parents[2]
TOOLCHAIN = "+nightly-2025-09-20"
P = 0xffffffff00000001
EPS = 0xffffffff


def build(work):
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve()
    # The workspace ignores Cargo.lock. Preserve an existing resolution.
    if not (ROOT / "Cargo.lock").exists():
        subprocess.run(["cargo", TOOLCHAIN, "generate-lockfile"], cwd=ROOT, check=True)
    subprocess.run(["cargo", TOOLCHAIN, "build", "--locked", "--release",
                    "--features", "runtime-simd", "-p", "plonky2_field",
                    "--target-dir", target], cwd=ROOT, check=True)
    lib = target / "release"
    binary = work / "kernels.so"
    subprocess.run(["rustc", TOOLCHAIN, "--edition=2021", "-O", "--crate-type=cdylib",
                    "--cfg", 'feature="runtime-simd"',
                    "--extern", f"plonky2_field={lib}/libplonky2_field.rlib",
                    "-L", f"dependency={lib}/deps", Path(__file__).with_name("cpu_kernels.rs"),
                    "-o", binary], cwd=ROOT, check=True)
    return binary


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def word(n):
    return z.BitVecVal(n, 64)


def split(xs):
    return [z.Extract(i+31, i, x) for x in xs for i in (0, 32)]


def join(xs):
    return [z.Concat(hi, lo) for lo, hi in zip(xs[::2], xs[1::2], strict=True)]


def mul32(a, b):
    # Share the same partial products even if LLVM commutes operands.
    x, y = sorted((z.simplify(z.Extract(31, 0, v)) for v in (a, b)), key=str)
    return z.ZeroExt(32, x) * z.ZeroExt(32, y)


def vector_op(op, args, old):
    if op in ("vmovdqu", "vmovdqu64", "vmovups", "vmovdqa64", "vpbroadcastq"):
        a, = args
        return a
    if op in ("vpsllq", "vpsrlq", "vpshufd"):
        a, imm = args
        if op == "vpsllq":
            return [x << imm for x in a]
        if op == "vpsrlq":
            return [z.LShR(x, imm) for x in a]
        d = split(a)
        return join([d[(i & ~3) + ((imm >> (2*(i%4))) & 3)] for i in range(len(d))])
    if op in ("vpblendd", "vperm2f128", "vshufi64x2", "vinserti64x4"):
        a, b, imm = args
        if op == "vpblendd":
            return join([y if imm >> i & 1 else x
                         for i, (x, y) in enumerate(zip(split(a), split(b), strict=True))])
        if op == "vperm2f128":
            require(imm in (0x20, 0x31), imm)
            return [(a+b)[2*((imm >> (4*(i//2))) & 3) + i%2] for i in range(4)]
        if op == "vinserti64x4":
            require(imm == 1, imm)
            return a[:4] + b
        return [(a if i < 4 else b)[2*((imm >> (2*(i//2))) & 3) + i%2] for i in range(8)]
    a, b = args
    if op in ("vpermi2q", "vpermi2d"):
        dwords = op == "vpermi2d"
        data = split(a+b) if dwords else a+b
        ids = split(old) if dwords else old
        result = [data[z.simplify(i).as_long() % len(data)] for i in ids]
        return join(result) if dwords else result
    if op in ("vunpcklpd", "vunpckhpd"):
        start = int(op == "vunpckhpd")
        return [v for i in range(start, len(a), 2) for v in (a[i], b[i])]
    if op == "vpcmpgtd":
        return join([z.If(x > y, z.BitVecVal(-1, 32), z.BitVecVal(0, 32))
                     for x, y in zip(split(a), split(b), strict=True)])
    fn = {
        "vpaddq": lambda x, y: x+y,
        "vpsubq": lambda x, y: x-y,
        "vpand": lambda x, y: x & y,
        "vpandn": lambda x, y: (~x) & y,
        "vpandd": lambda x, y: x & y,
        "vpandq": lambda x, y: x & y,
        "vpxor": lambda x, y: x ^ y,
        "vpcmpgtq": lambda x, y: z.If(x > y, word(-1), word(0)),
        "vpcmpltuq": z.ULT,
        "vpcmpnleuq": z.UGT,
        "vpmuludq": mul32,
    }[op]
    return [fn(x, y) for x, y in zip(a, b, strict=True)]


def disassemble(binary):
    blob = binary.read_bytes()
    print("ELF SHA256", hashlib.sha256(blob).hexdigest())
    sections = subprocess.check_output(["objdump", "-h", binary], text=True)
    row = next(line.split() for line in sections.splitlines() if " .rodata " in line)
    size, addr, offset = (int(row[i], 16) for i in (2, 3, 5))
    data = blob[offset:offset+size]
    asm = subprocess.check_output(["objdump", "-d", "-Mintel", "--no-show-raw-insn",
                                   binary], text=True)
    return asm, addr, data


# Cut after the last instruction assembling the low word. These are
# compiler-specific proof hints, never axioms. Check the selected registers
# before replacing their contents by universally quantified words.
CUTS = {
    "mul4": ("vpblendd", "ymm0", "ymm1"),
    "mul8": ("vpermi2d", "zmm2", "zmm1"),
    "square4": ("vpaddq", "ymm0", "ymm1"),
    "square8": ("vpaddq", "zmm0", "zmm1"),
}


def execute(image, name, xs, ys):
    asm, base, data = image
    width = len(xs)
    reg = "ymm" if width == 4 else "zmm"
    mem = "YMMWORD" if width == 4 else "ZMMWORD"
    regs, stores = {}, {}
    reduction = None
    text = asm.split(f"<{name}>:\n")
    require(len(text) == 2, name)
    lines = text[1].split("\n\n", 1)[0].splitlines()

    def operand(src, comment):
        if src.startswith("0x"):
            return int(src, 16)
        if src in regs:
            return regs[src]
        # Packed fields only guarantee 8-byte alignment. Never assume that
        # caller buffers meet the full vector alignment of VMOVDQA64.
        if op == "vmovdqa64":
            require(src.startswith(f"{mem} PTR [rip"), f"unproven aligned load: {src}")
        if src == f"{mem} PTR [rdi]":
            return xs
        if src == f"{mem} PTR [rsi]":
            return ys
        if src == "YMMWORD PTR [rsi]" and width == 8 and op == "vinserti64x4":
            return ys[:4]
        mode, sep, _ = src.partition(" [rip")
        require(sep and mode in ("QWORD PTR", "QWORD BCST", f"{mem} PTR"), src)
        require(mode != "QWORD PTR" or op == "vpbroadcastq", src)
        address = int(comment.split()[0], 16)
        if op == "vmovdqa64":
            require(address % (8 * width) == 0, f"misaligned constant: {address:#x}")
        pos = address - base
        count = width if mode == f"{mem} PTR" else 1
        require(0 <= pos <= len(data)-8*count, pos)
        return [word(int.from_bytes(data[i:i+8], "little"))
                for i in range(pos, pos+8*count, 8)] * (width//count)

    for line in lines:
        code, _, comment = line.split(":", 1)[1].partition("#")
        code = code.strip()
        if code == "ret":
            require(set(stores) == ({0, 1} if name.startswith(("zip", "pair")) else {0}), stores.keys())
            require((reduction is not None) == (name in CUTS), f"missing cut in {name}")
            return stores[0] + stores.get(1, []), reduction
        if code == "vzeroupper":
            regs.clear()
            continue
        op, rest = code.split(None, 1)
        dst, *src = rest.split(",")
        if dst.startswith("xmm"):
            require(op == "vpxor" and src == [dst, dst], line)
            regs[reg + dst[3:]] = [word(0)] * width
            continue
        if dst.startswith(mem):
            require(op in ("vmovups", "vmovdqu", "vmovdqu64"), line)
            index = [f"{mem} PTR [rdx]", f"{mem} PTR [rdx+{width*8:#x}]"].index(dst)
            require(index not in stores and len(src) == 1, line)
            stores[index] = regs[src[0]]
            continue
        match = re.fullmatch(rf"({reg}\d+|k\d+)(?:\{{(k[1-7])\}})?", dst)
        require(match, line)
        dst, mask = match.groups()
        values = vector_op(op, [operand(s, comment) for s in src], regs.get(dst))
        require(len(values) == width, line)
        if mask and dst.startswith("k"):
            # Masked comparisons zero inactive predicate bits.
            require(op == "vpcmpltuq", line)
            values = [z.And(m, v) for m, v in zip(regs[mask], values, strict=True)]
        elif mask:
            require(op in ("vpaddq", "vpsubq"), line)
            values = [z.If(m, v, prev) for m, v, prev in
                      zip(regs[mask], values, regs[dst], strict=True)]
        regs[dst] = values
        if name in CUTS and reduction is None and (op, dst) == CUTS[name][:2]:
            _, low, high = CUTS[name]
            for i in range(width):
                (hi, lo), terms = reference(name[:-1], xs[i], ys[i])
                prove(name + ".high", i, regs[high][i], hi, terms)
                prove(name + ".low", i, regs[low][i], lo, terms)
            regs[high] = [z.BitVec(f"hi{i}", 64) for i in range(width)]
            regs[low] = [z.BitVec(f"lo{i}", 64) for i in range(width)]
            reduction = [reduce_word(h, l, width)
                         for h, l in zip(regs[high], regs[low], strict=True)]
    raise ValueError(f"no return in {name}")


def add(x, y):
    total = x + y
    return z.If(z.ULT(total, y), total - P, total)


def sub(x, y):
    return z.If(z.ULT(x, y), x - y + P, x - y)


def reduce_word(h, l, width):
    # (h mod 2^32) * (2^32-1), with no wide symbolic multiplication.
    scaled = (h << 32) - (h & EPS)
    if width == 8:
        return add(sub(l, z.LShR(h, 32)), scaled)
    # CpuMul.sub2s/add2s compare signed high dwords after a sign flip.
    # Their equivalence to the full-width corrections is proved in Lean.
    sign = word(1 << 63)
    top = lambda x: z.Extract(63, 32, x)
    x = l ^ sign
    diff = x - z.LShR(h, 32)
    y = diff - z.If(top(diff) > top(x), word(EPS), word(0))
    total = y + scaled
    return (total + z.If(top(y) > top(total), word(EPS), word(0))) ^ sign


def reference(op, x, y):
    if op in ("add", "sub"):
        canonical = z.If(z.UGE(y, P), y-P, y)
        return (add if op == "add" else sub)(x, canonical), []

    # Compare the compiler's carry schedule against CpuMul.lean. Replace
    # identical 32x32 products on both sides by arbitrary 64-bit words.
    # UNSAT with independent words implies UNSAT with their actual values.
    square = op == "square"
    require(square or op == "mul", op)
    if square:
        y = x
    x0, x1 = split([x])
    y0, y1 = split([y])
    terms = []

    def product(a, b):
        a, b = sorted((a, b), key=str)
        term = z.ZeroExt(32, a) * z.ZeroExt(32, b)
        terms.append((term, z.FreshConst(z.BitVecSort(64))))
        return term

    ll = product(x0, y0)
    lh = product(x0, y1)
    hh = product(x1, y1)
    if square:
        hi = hh + z.LShR(lh + z.LShR(ll, 33), 31)
        lo = ll + (lh << 33)
    else:
        hl = product(x1, y0)
        t0 = hl + z.LShR(ll, 32)
        t1 = lh + (t0 & EPS)
        hi = hh + z.LShR(t0, 32) + z.LShR(t1, 32)
        lo = (ll & EPS) | (t1 << 32)
    return (hi, lo), terms


def prove(name, lane, actual, expected, terms=()):
    solver = z.SolverFor("QF_BV")
    solver.set(timeout=15000)
    solver.add(z.substitute(actual != expected, *terms))
    result = solver.check()
    if result != z.unsat:
        reason = solver.reason_unknown() if result == z.unknown else "mismatch"
        raise RuntimeError(f"{name} lane {lane}: {reason}")


def verify(image):
    for width in (4, 8):
        x = [z.BitVec(f"x{i}", 64) for i in range(width)]
        y = [z.BitVec(f"y{i}", 64) for i in range(width)]
        for op in ("add", "sub", "mul", "square"):
            name = f"{op}{width}"
            actual, reduction = execute(image, name, x, y)
            for lane in range(width):
                if reduction is None:
                    prove(name, lane, actual[lane], *reference(op, x[lane], y[lane]))
                else:
                    prove(name + ".reduce", lane, actual[lane], reduction[lane])
            print(name, width, "lanes verified", flush=True)
        name = f"pair{width}"
        actual, _ = execute(image, name, x, y)
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            # Widen before applying the scalar carry/borrow corrections.
            u, v = z.ZeroExt(1, a), z.ZeroExt(1, b)
            total, diff = u + v, u - v
            for _ in range(2):
                total = z.If(z.UGE(total, 1 << 64), total - P, total)
                diff = z.If(diff < 0, diff + P, diff)
            prove(name, i, actual[i], z.Extract(63, 0, total))
            prove(name, width+i, actual[width+i], z.Extract(63, 0, diff))
        print(name, len(actual), "lanes verified", flush=True)
        for block in (1, 2, 4, 8):
            if block > width:
                continue
            name = f"zip{width}_{block}"
            actual, reduction = execute(image, name, x, y)
            chunks = [v[i:i+block] for i in range(0, width, block) for v in (x, y)]
            expected = x+y if block == width else [
                w for side in range(2) for i in range(side*2, len(chunks), 4)
                for chunk in chunks[i:i+2] for w in chunk
            ]
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                prove(name, i, a, b)
            print(name, len(actual), "lanes verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="check an already built verification ELF")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        verify(disassemble(args.binary or build(Path(tmp))))
