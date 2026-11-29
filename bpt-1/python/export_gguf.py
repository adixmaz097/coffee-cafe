"""
Export BPT-1 bf16 master weights -> packed 1.58-bit GGUF-style file.
BitNet b1.58 2B4T releases: bf16 (training) + 1.58-bit packed (inference)
+ GGUF (for bitnet.cpp). This script does bf16 -> packed ternary.
"""
import argparse
import struct
import torch


def pack_ternary(w: torch.Tensor) -> bytes:
    # -1->0, 0->1, +1->2, 2 bits each, 4 per byte
    q = torch.round(w / w.abs().mean().clamp(min=1e-8)).clamp(-1, 1)
    code = (q + 1).to(torch.uint8)  # 0,1,2
    n = code.numel()
    packed = bytearray((n + 3) // 4)
    flat = code.flatten().tolist()
    for i, c in enumerate(flat):
        packed[i // 4] |= (c << ((i % 4) * 2)) & 0xFF
    return bytes(packed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="./ckpt/bpt1.gguf")
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu")
    with open(args.out, "wb") as f:
        f.write(b"BPT1GGUF")  # magic
        f.write(struct.pack("<I", 1))  # version
        for name, w in sd.items():
            if "emb" in name or "norm" in name:
                continue  # embeddings/norms stay FP16 in BitNet
            packed = pack_ternary(w.float())
            f.write(struct.pack("<I", len(name)))
            f.write(name.encode())
            f.write(struct.pack("<Q", len(packed)))
            f.write(packed)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
