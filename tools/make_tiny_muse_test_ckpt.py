#!/usr/bin/env python3
"""Generate a tiny valid 4-layer Muse-Glimmer BF16 safetensors checkpoint (~22 MB)
using pure Python stdlib (no PyTorch or NumPy required).

Purpose:
  End-to-end smoke testing of `amperegen` (Windows & Linux) on small GPUs such as
  a 12 GB RTX 3060: exercises safetensors mmap, native BPE tokenizer + minja chat
  template, SWA + Global FlashAttention, paged KV cache, CUDA graphs, OpenAI SSE
  streaming (/v1/chat/completions), /metrics, and /dashboard in ~200 MB VRAM.
  (Weights are small deterministic values, so generated tokens are synthetic.)

Usage:
  python3 tools/make_tiny_muse_test_ckpt.py --out ./tiny-muse-test
  amperegen --model-path ./tiny-muse-test --kv-pool-gb 0.5 --context-length 4096
"""
import argparse
import json
import os
import struct
from pathlib import Path


def float_to_bf16_u16(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return (bits >> 16) & 0xFFFF


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def write_tokenizer(out_dir: Path, vocab_size: int) -> None:
    b2u = bytes_to_unicode()
    vocab = {}
    for b in range(256):
        vocab[b2u[b]] = b
    specials = [
        (256, "<bos>"),
        (257, "<eos>"),
        (258, "<|im_start|>"),
        (259, "<|im_end|>"),
    ]
    for tid, tok in specials:
        vocab[tok] = tid
    for tid in range(260, vocab_size):
        vocab[f"<extra_{tid}>"] = tid

    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": tid,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for tid, tok in specials
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tokenizer_json, indent=2), encoding="utf-8")

    chat_template = (
        "{%- for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}"
    )
    tok_cfg = {
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "chat_template": chat_template,
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")


def write_checkpoint(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    H = 512
    INTER = 1024
    NUM_LAYERS = 4
    NUM_Q = 4
    NUM_KV = 2
    HEAD_DIM = 128
    Q_DIM = NUM_Q * HEAD_DIM
    KV_DIM = NUM_KV * HEAD_DIM
    V = 1024

    config = {
        "architectures": ["MuseGlimmerTextForCausalLM"],
        "model_type": "muse_glimmer_text",
        "hidden_size": H,
        "intermediate_size": INTER,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": NUM_Q,
        "num_key_value_heads": NUM_KV,
        "head_dim": HEAD_DIM,
        "sliding_window": 1024,
        "vocab_size": V,
        "max_position_embeddings": 8192,
        "bos_token_id": 256,
        "eos_token_id": 257,
        "rms_norm_eps": 1e-6,
        "post_norm_eps": 1e-6,
        "qk_scale_factor": 1.0,
        "output_multiplier": 1.0,
        "final_logit_softcapping": 30.0,
        "tie_word_embeddings": True,
        "rope_theta": 10000.0,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "layer_rope_theta": [10000.0, 10000.0, 10000.0, 0.0],
        "torch_dtype": "bfloat16",
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 256, "eos_token_id": [257, 259]}, indent=2),
        encoding="utf-8",
    )
    write_tokenizer(out_dir, V)

    # Small deterministic BF16 patterns (non-zero, well-conditioned, zero NaN/Inf)
    one_bf16 = struct.pack("<H", float_to_bf16_u16(1.0))
    # Build a 1024-element small pseudo-random BF16 block and tile it for fast generation
    vals = []
    rng = 0x12345678
    for _ in range(1024):
        rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
        u = ((rng >> 8) & 0xFFFF) / 32768.0 - 1.0  # [-1, 1]
        vals.append(float_to_bf16_u16(u * 0.02))
    small_tile = struct.pack("<1024H", *vals)

    def make_bytes(numel: int, is_norm: bool) -> bytes:
        if is_norm:
            return one_bf16 * numel
        reps, rem = divmod(numel, 1024)
        return (small_tile * reps) + small_tile[: rem * 2]

    specs = [
        ("model.embed_tokens.weight", [V, H], False),
        ("model.norm.weight", [H], True),
    ]
    for l in range(NUM_LAYERS):
        lp = f"model.layers.{l}."
        specs.extend([
            (lp + "input_layernorm.weight", [H], True),
            (lp + "post_attention_layernorm.weight", [H], True),
            (lp + "pre_feedforward_layernorm.weight", [H], True),
            (lp + "post_feedforward_layernorm.weight", [H], True),
            (lp + "self_attn.q_proj.weight", [Q_DIM, H], False),
            (lp + "self_attn.k_proj.weight", [KV_DIM, H], False),
            (lp + "self_attn.v_proj.weight", [KV_DIM, H], False),
            (lp + "self_attn.gate_proj.weight", [Q_DIM, H], False),
            (lp + "self_attn.o_proj.weight", [H, Q_DIM], False),
            (lp + "mlp.gate_proj.weight", [INTER, H], False),
            (lp + "mlp.up_proj.weight", [INTER, H], False),
            (lp + "mlp.down_proj.weight", [H, INTER], False),
        ])

    header = {"__metadata__": {"format": "pt", "purpose": "amperegen_tiny_smoke_test"}}
    blobs = []
    offset = 0
    for name, shape, is_norm in specs:
        numel = 1
        for d in shape:
            numel *= d
        raw = make_bytes(numel, is_norm)
        header[name] = {
            "dtype": "BF16",
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad

    st_path = out_dir / "model.safetensors"
    with open(st_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)

    total_mb = st_path.stat().st_size / (1024 * 1024)
    print(f"Wrote tiny MuseGlimmer BF16 smoke-test checkpoint to {out_dir}")
    print(f"  model.safetensors: {total_mb:.1f} MB ({len(specs)} tensors, 4 layers, H={H}, V={V})")
    print(f"  Run with: amperegen --model-path {out_dir} --kv-pool-gb 0.5 --context-length 4096 --port 8000")


def main():
    ap = argparse.ArgumentParser(description="Generate a tiny ~22 MB MuseGlimmer smoke-test checkpoint")
    ap.add_argument("--out", default="./tiny-muse-test", help="Output directory")
    args = ap.parse_args()
    write_checkpoint(Path(args.out))


if __name__ == "__main__":
    main()
