#!/usr/bin/env python3
"""Reproducibly build Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-hyb7a.gguf.

Fetches ONLY the 10 ultra-low-bit tensor BF16 slices (1,326 MiB total) from
`meta-models/Muse-Glimmer-1.5-30B` via HTTP Range requests, applies the verified
interleaved RoPE head permutation on `attn_q.weight`, quantizes each tensor with
`libggml-base.so`'s `ggml_quantize_chunk` (preserving all fused RDNA 4 SwiGLU and
QKV tensor pairs), and splices them into a copy of the GSQ-RCO IQ3_S GGUF while
keeping every other tensor and all KV metadata byte-identical (+136.37 MiB).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import struct
import urllib.request
from pathlib import Path

HF_BASE = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/resolve/main"

# (gguf_name, hf_name, shard, target_ggml_type, apply_rope_permute)
# Type IDs: Q3_K=11, Q4_K=12 (no imatrix required; preserve mmq-few SwiGLU & QKV pairs)
UPGRADE_SPEC: list[tuple[str, str, str, int, bool]] = [
    ("blk.10.ffn_up.weight",    "model.language_model.layers.10.mlp.up_proj.weight",        "model-00004-of-00012.safetensors", 11, False),
    ("blk.11.ffn_up.weight",    "model.language_model.layers.11.mlp.up_proj.weight",        "model-00004-of-00012.safetensors", 11, False),
    ("blk.12.ffn_gate.weight",  "model.language_model.layers.12.mlp.gate_proj.weight",      "model-00004-of-00012.safetensors", 11, False),
    ("blk.14.ffn_up.weight",    "model.language_model.layers.14.mlp.up_proj.weight",        "model-00005-of-00012.safetensors", 11, False),
    ("blk.18.attn_gate.weight", "model.language_model.layers.18.self_attn.gate_proj.weight","model-00006-of-00012.safetensors", 12, False),
    ("blk.37.attn_gate.weight", "model.language_model.layers.37.self_attn.gate_proj.weight","model-00009-of-00012.safetensors", 12, False),
    ("blk.45.attn_q.weight",    "model.language_model.layers.45.self_attn.q_proj.weight",   "model-00011-of-00012.safetensors", 11, True),
    ("blk.46.attn_q.weight",    "model.language_model.layers.46.self_attn.q_proj.weight",   "model-00011-of-00012.safetensors", 11, True),
    ("blk.49.attn_q.weight",    "model.language_model.layers.49.self_attn.q_proj.weight",   "model-00011-of-00012.safetensors", 11, True),
    ("blk.50.attn_q.weight",    "model.language_model.layers.50.self_attn.q_proj.weight",   "model-00012-of-00012.safetensors", 11, True),
]

TO_FLOAT = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)


class GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", TO_FLOAT),
        ("from_float_ref", ctypes.c_void_p),
    ]


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _write_str(f, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _skip_val(f, vt: int) -> None:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vt == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif vt == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        for _ in range(cnt):
            _skip_val(f, et)
    else:
        f.seek(sizes[vt], 1)


def _rope_src_row(gguf_row: int, head_dim: int = 128) -> int:
    h = gguf_row // head_dim
    i = gguf_row % head_dim
    return h * head_dim + (i % 2) * (head_dim // 2) + (i // 2)


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-30)


def fetch_bf16_slices(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    hdr_cache: dict[str, tuple[str, int, dict]] = {}
    for gg, hf, shard, _qt, _rp in UPGRADE_SPEC:
        dst = cache_dir / f"{gg}.bf16"
        if shard not in hdr_cache:
            url = f"{HF_BASE}/{shard}"
            r = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-7"}),
                timeout=30,
            )
            hlen = struct.unpack("<Q", r.read(8))[0]
            r2 = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes=8-{8 + hlen - 1}"}),
                timeout=30,
            )
            hdr_cache[shard] = (url, 8 + hlen, json.loads(r2.read().decode()))
        url, base, hdr = hdr_cache[shard]
        o0, o1 = hdr[hf]["data_offsets"]
        expected = o1 - o0
        if dst.exists() and dst.stat().st_size == expected:
            continue
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={base + o0}-{base + o1 - 1}"},
        )
        part = dst.with_suffix(".bf16.part")
        got = 0
        with urllib.request.urlopen(req, timeout=180) as r, open(part, "wb") as f:
            while True:
                buf = r.read(4 * 1024 * 1024)
                if not buf:
                    break
                f.write(buf)
                got += len(buf)
        if got != expected:
            raise RuntimeError(f"{gg}: fetched {got} != {expected} bytes")
        os.rename(part, dst)
        print(f"FETCHED {gg}: {got / (1024 * 1024):.1f} MiB", flush=True)


def build_hybrid(src_gguf: Path, out_gguf: Path, libggml_base: Path, cache_dir: Path) -> str:
    lib = ctypes.CDLL(str(libggml_base))
    lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
    lib.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)
    lib.ggml_bf16_to_fp32_row.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t

    upgrades = {gg: (qt, rp) for gg, _hf, _sh, qt, rp in UPGRADE_SPEC}

    def tensor_nbytes(dims: tuple[int, ...], tt: int) -> int:
        tr = lib.ggml_get_type_traits(tt).contents
        ne = 1
        for d in dims:
            ne *= d
        return (ne // tr.blck_size) * tr.type_size

    with open(src_gguf, "rb") as f:
        _magic, _ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        align = 32
        for _ in range(nkv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                align = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_val(f, vt)
        kv_end = f.tell()
        f.seek(0)
        hdr_prefix = f.read(kv_end)
        tensor_list = []
        for _ in range(nt):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensor_list.append((name, dims, tt, off))
        hdr_end = f.tell()
        data_start = (hdr_end + align - 1) // align * align

    new_tensor_list = []
    cur_off = 0
    for name, dims, old_tt, old_off in tensor_list:
        new_tt = upgrades[name][0] if name in upgrades else old_tt
        old_sz = tensor_nbytes(dims, old_tt)
        new_sz = tensor_nbytes(dims, new_tt)
        new_tensor_list.append((name, dims, old_tt, old_off, old_sz, new_tt, cur_off, new_sz))
        cur_off = (cur_off + new_sz + align - 1) // align * align

    tmp_out = out_gguf.with_suffix(".gguf.tmp")
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    with open(src_gguf, "rb") as fin, open(tmp_out, "wb") as fout:
        fout.write(hdr_prefix)
        for name, dims, _old_tt, _old_off, _old_sz, new_tt, new_off, _new_sz in new_tensor_list:
            _write_str(fout, name)
            fout.write(struct.pack("<I", len(dims)))
            for d in dims:
                fout.write(struct.pack("<Q", d))
            fout.write(struct.pack("<IQ", new_tt, new_off))
        pad = data_start - fout.tell()
        assert pad >= 0
        fout.write(b"\x00" * pad)

        for name, dims, old_tt, old_off, old_sz, new_tt, new_off, new_sz in new_tensor_list:
            assert fout.tell() == data_start + new_off
            if name in upgrades:
                qtype, do_rope = upgrades[name]
                n_per_row, nrows = dims[0], dims[1]
                raw_bf16 = (cache_dir / f"{name}.bf16").read_bytes()
                f32_buf = (ctypes.c_float * (n_per_row * nrows))()
                if do_rope:
                    for gr in range(nrows):
                        hr = _rope_src_row(gr, 128)
                        src_slice = raw_bf16[hr * n_per_row * 2 : (hr + 1) * n_per_row * 2]
                        dst_ptr = ctypes.cast(ctypes.byref(f32_buf, gr * n_per_row * 4), ctypes.POINTER(ctypes.c_float))
                        lib.ggml_bf16_to_fp32_row(src_slice, dst_ptr, n_per_row)
                else:
                    lib.ggml_bf16_to_fp32_row(raw_bf16, f32_buf, n_per_row * nrows)
                q_out = (ctypes.c_char * new_sz)()
                written = lib.ggml_quantize_chunk(qtype, f32_buf, q_out, 0, nrows, n_per_row, None)
                assert written == new_sz, f"{name}: wrote {written} != {new_sz}"
                fout.write(q_out.raw)
                tr_old = lib.ggml_get_type_traits(old_tt).contents
                tr_new = lib.ggml_get_type_traits(new_tt).contents
                fin.seek(data_start + old_off)
                rb_old = (n_per_row // tr_old.blck_size) * tr_old.type_size
                rb_new = (n_per_row // tr_new.blck_size) * tr_new.type_size
                fo = (ctypes.c_float * n_per_row)()
                fn = (ctypes.c_float * n_per_row)()
                tr_old.to_float(fin.read(rb_old), fo, n_per_row)
                tr_new.to_float(q_out.raw[:rb_new], fn, n_per_row)
                c_old = _cos(list(fo), list(f32_buf[:n_per_row]))
                c_new = _cos(list(fn), list(f32_buf[:n_per_row]))
                if c_new < 0.98:
                    raise RuntimeError(f"{name}: unexpected low cos={c_new:.4f}")
                print(
                    f"UPGRADED {name:26s} {tr_old.type_name.decode()}(cos={c_old:.4f}) -> "
                    f"{tr_new.type_name.decode()}(cos={c_new:.4f}) +{(new_sz - old_sz)/(1024*1024):.1f} MiB",
                    flush=True,
                )
            else:
                fin.seek(data_start + old_off)
                rem = old_sz
                while rem > 0:
                    chunk = fin.read(min(rem, 16 * 1024 * 1024))
                    assert chunk
                    fout.write(chunk)
                    rem -= len(chunk)
            end_pos = fout.tell() - data_start
            next_pos = (end_pos + align - 1) // align * align
            if next_pos > end_pos:
                fout.write(b"\x00" * (next_pos - end_pos))

    os.rename(tmp_out, out_gguf)
    h = hashlib.sha256()
    with open(out_gguf, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-gguf", type=Path, required=True)
    ap.add_argument("--out-gguf", type=Path, required=True)
    ap.add_argument("--libggml-base", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    args = ap.parse_args()
    fetch_bf16_slices(args.cache_dir)
    sha = build_hybrid(args.src_gguf, args.out_gguf, args.libggml_base, args.cache_dir)
    print(f"SHA256 {sha}  {args.out_gguf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
