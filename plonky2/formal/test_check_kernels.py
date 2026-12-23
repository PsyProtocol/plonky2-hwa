"""Memory operand checks for the verification-only x86 wrappers."""
import unittest

from check_kernels import execute, word


class AlignmentTests(unittest.TestCase):
    def run_move(self, width, source, opcode="vmovdqa64"):
        reg, mem = {4: ("ymm0", "YMMWORD"), 8: ("zmm0", "ZMMWORD")}[width]
        asm = (f"<move>:\n  0: {opcode} {reg},{mem} PTR {source}\n"
               f"  1: vmovdqu64 {mem} PTR [rdx],{reg}\n  2: ret\n")
        words = [word(0)] * width
        return execute((asm, 0x1000, bytes(128)), "move", words, words)

    def test_caller_alignment(self):
        for width in (4, 8):
            for source in ("[rdi]", "[rsi]"):
                with self.assertRaisesRegex(ValueError, "unproven aligned load"):
                    self.run_move(width, source)
                self.run_move(width, source, "vmovdqu64")

    def test_constant_alignment(self):
        self.run_move(4, "[rip+0x10] # 1020")
        self.run_move(8, "[rip+0x10] # 1040")
        with self.assertRaisesRegex(ValueError, "misaligned constant"):
            self.run_move(8, "[rip+0x10] # 1020")
        with self.assertRaisesRegex(ValueError, "misaligned constant"):
            self.run_move(4, "[rip+0x10] # 1008")


if __name__ == "__main__":
    unittest.main()
