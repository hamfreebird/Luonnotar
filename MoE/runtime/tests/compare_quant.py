"""Compare the C++ scalar quant kernels with the Python reference decoders
on real blocks cut from the downloaded GGUF files."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "MoE"))
from moe_research.gguf_index import read_gguf_index
from moe_research.quant_k import dequantize_q4_k, dequantize_q6_k
from moe_research.quant_mxfp4 import dequantize_mxfp4


QWEN = Path(r"D:\Dev\Luonnotar\library-qwen4-35b-a3b-q4_K_M\model-daea797ee6a0.gguf")
MISTRAL = Path(r"D:\Dev\Luonnotar\library-mistral-5-nano-95b-a7b-q4_K_M\model-958508076de8.gguf")


def q5_0_ref(data: bytes) -> np.ndarray:
    block = np.frombuffer(data, dtype=np.uint8)
    d = np.frombuffer(data[:2], dtype="<f2")[0].astype(np.float32)
    qh = struct.unpack_from("<I", data, 2)[0]
    qs = block[6:22]
    out = np.empty(32, dtype=np.float32)
    for j in range(16):
        xh0 = ((qh >> j) << 4) & 0x10
        xh1 = (qh >> (j + 12)) & 0x10
        x0 = ((int(qs[j]) & 0x0f) | xh0) - 16
        x1 = ((int(qs[j]) >> 4) | xh1) - 16
        out[j] = x0 * d
        out[j + 16] = x1 * d
    return out


def extract_block(index, tensor_name: str, block_bytes: int, n_elements: int, path: Path) -> bytes:
    t = next(t for t in index.tensors if t.name == tensor_name)
    if t.dims[0] % n_elements:
        raise ValueError(f"{tensor_name}: first dim {t.dims[0]} not divisible by {n_elements}")
    with path.open("rb") as f:
        f.seek(index.data_offset + t.offset)
        raw = f.read(block_bytes)
    if len(raw) != block_bytes:
        raise EOFError(f"{tensor_name}: short block")
    return raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--dir", default=str(REPO / "MoE" / "vendor" / "quant-test"))
    args = ap.parse_args()
    outdir = Path(args.dir)
    outdir.mkdir(parents=True, exist_ok=True)
    qwen_idx = read_gguf_index(QWEN)
    mistral_idx = read_gguf_index(MISTRAL)
    cases = [
        ("Q4_K", 12, 256, 144, qwen_idx, QWEN, "blk.0.ffn_gate_exps.weight", dequantize_q4_k),
        ("Q6_K", 14, 256, 210, qwen_idx, QWEN, "blk.0.ffn_down_exps.weight", dequantize_q6_k),
        ("Q5_0", 6, 32, 22, qwen_idx, QWEN, "per_layer_token_embd.weight", lambda b: q5_0_ref(b)),
        ("MXFP4", 39, 32, 17, mistral_idx, MISTRAL, "blk.3.ffn_up_exps.weight", dequantize_mxfp4),
    ]
    ok = True
    for name, type_id, n, nbytes, index, path, tensor, ref_fn in cases:
        t = next(t for t in index.tensors if t.name == tensor)
        assert t.type_id == type_id
        raw = extract_block(index, tensor, nbytes, n, path)
        inp = outdir / f"{name}.blocks.bin"
        out = outdir / f"{name}.cpp.f32"
        inp.write_bytes(raw)
        subprocess.run([args.exe, name, str(inp), str(out), str(n)], check=True)
        got = np.fromfile(out, dtype=np.float32)
        ref = ref_fn(raw).astype(np.float32)
        max_abs = float(np.max(np.abs(got - ref)))
        same = np.allclose(got, ref, rtol=1e-6, atol=1e-6)
        print(f"{name:6s} {tensor:36s} max_abs={max_abs:.9g} allclose={same}")
        ok &= same and got.size == ref.size == n
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
