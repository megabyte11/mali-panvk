#!/usr/bin/env python3
# Copyright 2026 PanVK contributors
# SPDX-License-Identifier: MIT
#
# Compile a GLSL compute shader to a comma-separated uint32_t SPIR-V C array
# initializer, running spirv-opt -O when available so per-mode shaders fold away
# unused modes and lookup tables.

import os
import shutil
import struct
import subprocess
import sys
import tempfile


def main():
    if len(sys.argv) < 4:
        sys.exit("usage: panvk_bc_spv_gen.py <glslang> <input> <output> [glslang flags...]")

    glslang = sys.argv[1]
    inp = sys.argv[2]
    out = sys.argv[3]
    extra = sys.argv[4:]

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_spv = os.path.join(tmpdir, "raw.spv")
        opt_spv = os.path.join(tmpdir, "opt.spv")

        cmd = [glslang, "-V", "--target-env", "vulkan1.1", "-S", "comp",
               *extra, "-o", raw_spv, inp]
        subprocess.run(cmd, check=True)

        spirv_opt = shutil.which("spirv-opt")
        spv_path = raw_spv
        if spirv_opt:
            subprocess.run([spirv_opt, "-O", raw_spv, "-o", opt_spv], check=True)
            spv_path = opt_spv

        with open(spv_path, "rb") as f:
            data = f.read()

    if len(data) % 4 != 0:
        sys.exit(f"SPIR-V output size {len(data)} is not a multiple of 4")

    words = struct.unpack(f"<{len(data) // 4}I", data)
    lines = []
    for i in range(0, len(words), 8):
        chunk = words[i:i + 8]
        lines.append("\t" + ", ".join(f"0x{w:08x}" for w in chunk) + ",")

    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
