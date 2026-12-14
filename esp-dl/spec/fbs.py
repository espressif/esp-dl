# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Pure-Python .espdl (EDL1/EDL2/PDL1/PDL2/PDL3 + FlatBuffers) reader.

Uses only the Python standard library (`struct`) so it runs in any default
ESP-IDF Python virtual environment without requiring `flatbuffers` or `numpy`.
Vtable slot offsets (`vt_off = 4 + 2 * field_id`) match `fbs_loader/espdl.fbs`.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

# FlatBuffers vtable offsets from esp-dl/fbs_loader/espdl.fbs
_VT_MODEL_GRAPH = 18  # Model.graph (field 7)
_VT_MODEL_METADATA_PROPS = 20  # Model.metadata_props (field 8)

_VT_ENTRY_KEY = 4  # StringStringEntry.key (field 0)
_VT_ENTRY_VALUE = 6  # StringStringEntry.value (field 1)

_VT_GRAPH_NODE = 4  # Graph.node (field 0)
_VT_GRAPH_INITIALIZER = 8  # Graph.initializer (field 2)
_VT_GRAPH_INPUT = 12  # Graph.input (field 4)
_VT_GRAPH_OUTPUT = 14  # Graph.output (field 5)
_VT_GRAPH_VALUE_INFO = 16  # Graph.value_info (field 6)

_VT_TENSOR_DIMS = 4  # Tensor.dims (field 0)
_VT_TENSOR_DATA_TYPE = 6  # Tensor.data_type (field 1)
_VT_TENSOR_INT32_DATA = 10  # Tensor.int32_data (field 3)
_VT_TENSOR_INT64_DATA = 14  # Tensor.int64_data (field 5)
_VT_TENSOR_NAME = 16  # Tensor.name (field 6)
_VT_TENSOR_RAW_DATA = 20  # Tensor.raw_data (field 8, [AlignedBytes])
_VT_TENSOR_EXPONENTS = 30  # Tensor.exponents (field 13)

_VT_VALUE_INFO_NAME = 4  # ValueInfo.name (field 0)
_VT_VALUE_INFO_TYPE = 6  # ValueInfo.value_info_type (field 1)
_VT_VALUE_INFO_EXPONENTS = 10  # ValueInfo.exponents (field 3)

_VT_TYPE_INFO_VALUE = 6  # TypeInfo.value (field 1)
_VT_TTS_ELEM_TYPE = 4  # TensorTypeAndShape.elem_type (field 0)
_VT_TTS_SHAPE = 6  # TensorTypeAndShape.shape (field 1)
_VT_SHAPE_DIM = 4  # TensorShape.dim (field 0)
_VT_DIM_VALUE = 4  # Dimension.value (field 0)
_VT_DIM_VALUE_INT = 6  # DimensionValue.dim_value (field 1)

_VT_NODE_INPUT = 4  # Node.input (field 0)
_VT_NODE_OUTPUT = 6  # Node.output (field 1)
_VT_NODE_NAME = 8  # Node.name (field 2)
_VT_NODE_OP_TYPE = 10  # Node.op_type (field 3)
_VT_NODE_ATTRIBUTE = 14  # Node.attribute (field 5)

_VT_ATTR_NAME = 4  # Attribute.name (field 0)
_VT_ATTR_F = 12  # Attribute.f (field 4, AttributeF struct)
_VT_ATTR_I = 14  # Attribute.i (field 5, attribute struct)
_VT_ATTR_S = 16  # Attribute.s (field 6, [ubyte])
_VT_ATTR_INTS = 26  # Attribute.ints (field 11, [int64])


def _u16(buf: bytes, off: int) -> int:
    return struct.unpack_from("<H", buf, off)[0]


def _i32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<i", buf, off)[0]


def _u32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _i64(buf: bytes, off: int) -> int:
    return struct.unpack_from("<q", buf, off)[0]


def _f32(buf: bytes, off: int) -> float:
    return struct.unpack_from("<f", buf, off)[0]


def _fb_root(buf: bytes, base: int = 0) -> int:
    return base + _u32(buf, base)


def _fb_field(buf: bytes, pos: int, vt_off: int) -> int:
    vt = pos - _i32(buf, pos)
    if vt_off >= _u16(buf, vt):
        return 0
    off = _u16(buf, vt + vt_off)
    return (pos + off) if off else 0


def _fb_indirect(buf: bytes, pos: int) -> int:
    return pos + _u32(buf, pos)


def _fb_str(buf: bytes, pos: int) -> str:
    s = _fb_indirect(buf, pos)
    n = _u32(buf, s)
    return buf[s + 4 : s + 4 + n].decode("utf-8")


def _fb_bytes(buf: bytes, pos: int) -> bytes:
    v = _fb_indirect(buf, pos)
    n = _u32(buf, v)
    return bytes(buf[v + 4 : v + 4 + n])


def _fb_vec(buf: bytes, pos: int) -> tuple[int, int]:
    v = _fb_indirect(buf, pos)
    return v + 4, _u32(buf, v)


def _fb_vec_i64(buf: bytes, pos: int) -> list[int]:
    v_start, n = _fb_vec(buf, pos)
    return [_i64(buf, v_start + i * 8) for i in range(n)]


def _fb_vec_str(buf: bytes, pos: int) -> list[str]:
    v_start, n = _fb_vec(buf, pos)
    return [_fb_str(buf, v_start + i * 4) for i in range(n)]


def parse_aes_key(
    key_input: bytes | bytearray | str | Path, source: Any = "<key>"
) -> bytes:
    """Parse a 128-bit AES key from a .key file path, C-style hex string ('0x12, 0x34, ...'),
    32-char hex string, or 16 raw bytes.
    """
    if isinstance(key_input, (bytes, bytearray)):
        if len(key_input) == 16:
            return bytes(key_input)
        text = bytes(key_input).decode("utf-8")
    elif isinstance(key_input, Path):
        if not key_input.is_file():
            raise ValueError(f"AES key file not found: {key_input}")
        raw = key_input.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            if len(raw) == 16:
                return raw
            raise ValueError(
                f"{key_input}: invalid binary AES key (expected 16 bytes, got {len(raw)})"
            )
        source = key_input
    else:
        s = str(key_input).strip()
        p = Path(s)
        if p.is_file():
            return parse_aes_key(p, source=p)
        if s.lower().endswith(".key") or "/" in s or "\\" in s:
            raise ValueError(f"AES key file not found: {s}")
        text = s

    cleaned = text.strip().strip("{}[]")
    if "," in cleaned or " " in cleaned:
        tokens = [
            tok.strip() for tok in cleaned.replace(",", " ").split() if tok.strip()
        ]
        try:
            key_bytes = bytes(int(tok, 16) for tok in tokens)
        except ValueError as exc:
            raise ValueError(f"{source}: invalid hex byte in AES key: {exc}") from exc
    else:
        hex_str = cleaned[2:] if cleaned.lower().startswith("0x") else cleaned
        try:
            key_bytes = bytes.fromhex(hex_str)
        except ValueError as exc:
            raise ValueError(f"{source}: invalid hex string in AES key: {exc}") from exc

    if len(key_bytes) != 16:
        raise ValueError(
            f"{source}: AES-128 key must be exactly 16 bytes (128 bits), got {len(key_bytes)} bytes"
        )
    return key_bytes


def _aes_decrypt_ctr(ciphertext: bytes, key: bytes, source: Path) -> bytes:
    try:
        from cryptography.hazmat.backends import default_backend
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    except ImportError as exc:
        raise RuntimeError(
            f"{source}: decrypting encrypted .espdl models requires the 'cryptography' Python package"
        ) from exc

    iv = bytes(range(16, 32))
    cipher = Cipher(algorithms.AES(key), modes.CTR(iv), backend=default_backend())
    decryptor = cipher.decryptor()
    plaintext = decryptor.update(ciphertext) + decryptor.finalize()
    if len(plaintext) < 8:
        raise ValueError(
            f"{source}: decrypted payload is too short ({len(plaintext)} bytes)"
        )
    root_off = _u32(plaintext, 0)
    if root_off < 4 or root_off >= len(plaintext):
        raise ValueError(
            f"{source}: failed to parse decrypted FlatBuffers header (invalid AES key?)"
        )
    return plaintext


def _resolve_model_key(
    source: Path,
    key: bytes | bytearray | str | Path | None,
) -> bytes | None:
    if key is not None:
        return parse_aes_key(key)
    auto_key_path = source.with_suffix(".key")
    if auto_key_path.is_file():
        return parse_aes_key(auto_key_path, source=auto_key_path)
    return None


def _unpack_edl_buffers(
    data: bytes,
    source: Path,
    key: bytes | bytearray | str | Path | None = None,
) -> list[bytes]:
    magic = data[:4]
    if magic in (b"EDL1", b"EDL2"):
        hdr = 12 if magic == b"EDL1" else 16
        if len(data) < hdr:
            raise ValueError(
                f"{source}: truncated {magic.decode()} header ({len(data)} bytes, need {hdr})"
            )
        mode, size = struct.unpack_from("<II", data, 4)
        if size == 0 or hdr + size > len(data):
            raise ValueError(
                f"{source}: {magic.decode()} payload declares {size} bytes, "
                f"but only {len(data) - hdr} follow the header"
            )
        payload = data[hdr : hdr + size]
        if mode == 0:
            return [payload]
        if mode == 1:
            aes_key = _resolve_model_key(source, key)
            if aes_key is None:
                raise ValueError(
                    f"{source}: encrypted .espdl model (mode=1) requires an AES-128 key; "
                    f"pass --key <model.key> or place {source.with_suffix('.key').name!r} next to the model"
                )
            return [_aes_decrypt_ctr(payload, aes_key, source)]
        raise ValueError(f"{source}: unsupported .espdl cryptographic mode={mode}")
    if magic in (b"PDL1", b"PDL2", b"PDL3"):
        num_off = 56 if magic == b"PDL3" else 4
        entry_off = 60 if magic == b"PDL3" else 8
        if len(data) < entry_off:
            raise ValueError(
                f"{source}: truncated {magic.decode()} header ({len(data)} bytes, need {entry_off})"
            )
        n = _u32(data, num_off)
        if n == 0:
            raise ValueError(
                f"{source}: {magic.decode()} package declares no sub-model"
            )
        if entry_off + n * 12 > len(data):
            raise ValueError(
                f"{source}: {magic.decode()} entry table for {n} sub-models does not fit "
                f"the {len(data)}-byte file"
            )
        out: list[bytes] = []
        for i in range(n):
            off = _u32(data, entry_off + i * 12)
            if not entry_off <= off < len(data):
                raise ValueError(
                    f"{source}: {magic.decode()} sub-model {i} offset {off} is outside the payload"
                )
            out.extend(_unpack_edl_buffers(data[off:], source, key=key))
        return out
    raise ValueError(f"{source}: unrecognized .espdl magic {magic!r}")


def _parse_fb_tensor(buf: bytes, t: int) -> dict[str, Any]:
    name_f = _fb_field(buf, t, _VT_TENSOR_NAME)
    dims_f = _fb_field(buf, t, _VT_TENSOR_DIMS)
    dt_f = _fb_field(buf, t, _VT_TENSOR_DATA_TYPE)
    exp_f = _fb_field(buf, t, _VT_TENSOR_EXPONENTS)
    dims = _fb_vec_i64(buf, dims_f) if dims_f else []
    dtype = _i32(buf, dt_f) if dt_f else 0
    info: dict[str, Any] = {
        "name": _fb_str(buf, name_f) if name_f else "",
        "dims": dims,
        "has_dims": bool(dims_f),
        "dtype": dtype,
        "exponents": _fb_vec_i64(buf, exp_f) if exp_f else [],
    }
    # Extract small integer parameter tensors (e.g. Reduce axes, Slice starts/ends)
    if dtype in (6, 7):
        num_elems = 1
        for d in dims:
            num_elems *= int(d)
        if 0 < num_elems <= 64:
            i64_f = _fb_field(buf, t, _VT_TENSOR_INT64_DATA)
            i32_f = _fb_field(buf, t, _VT_TENSOR_INT32_DATA)
            raw_f = _fb_field(buf, t, _VT_TENSOR_RAW_DATA)
            if i64_f:
                info["int_data"] = _fb_vec_i64(buf, i64_f)
            elif i32_f:
                v_start, n = _fb_vec(buf, i32_f)
                info["int_data"] = [_i32(buf, v_start + i * 4) for i in range(n)]
            elif raw_f:
                r_start, r_n = _fb_vec(buf, raw_f)
                raw_bytes = buf[r_start : r_start + r_n * 16]
                if dtype == 7 and len(raw_bytes) >= num_elems * 8:
                    info["int_data"] = list(
                        struct.unpack_from(f"<{num_elems}q", raw_bytes, 0)
                    )
                elif dtype == 6 and len(raw_bytes) >= num_elems * 4:
                    info["int_data"] = list(
                        struct.unpack_from(f"<{num_elems}i", raw_bytes, 0)
                    )
    return info


def _parse_fb_value_info(buf: bytes, vi: int) -> dict[str, Any]:
    name_f = _fb_field(buf, vi, _VT_VALUE_INFO_NAME)
    vit_f = _fb_field(buf, vi, _VT_VALUE_INFO_TYPE)
    exp_f = _fb_field(buf, vi, _VT_VALUE_INFO_EXPONENTS)
    dims: list[int] = []
    has_dims = False
    elem_type = 0
    if vit_f:
        ti = _fb_indirect(buf, vit_f)
        val_f = _fb_field(buf, ti, _VT_TYPE_INFO_VALUE)
        if val_f:
            tts = _fb_indirect(buf, val_f)
            et_f = _fb_field(buf, tts, _VT_TTS_ELEM_TYPE)
            elem_type = _i32(buf, et_f) if et_f else 0
            shape_f = _fb_field(buf, tts, _VT_TTS_SHAPE)
            if shape_f:
                sh = _fb_indirect(buf, shape_f)
                dim_f = _fb_field(buf, sh, _VT_SHAPE_DIM)
                if dim_f:
                    has_dims = True
                    dv_start, dn = _fb_vec(buf, dim_f)
                    for j in range(dn):
                        d = _fb_indirect(buf, dv_start + j * 4)
                        dval_f = _fb_field(buf, d, _VT_DIM_VALUE)
                        if dval_f:
                            dv = _fb_indirect(buf, dval_f)
                            dv_val_f = _fb_field(buf, dv, _VT_DIM_VALUE_INT)
                            if dv_val_f:
                                dims.append(_i64(buf, dv_val_f))
                            else:
                                dims.append(0)
                                has_dims = False
                        else:
                            has_dims = False
    return {
        "name": _fb_str(buf, name_f) if name_f else "",
        "dims": dims,
        "has_dims": has_dims,
        "dtype": elem_type,
        "exponents": _fb_vec_i64(buf, exp_f) if exp_f else [],
    }


def _parse_fb_graph(
    buf: bytes, graph: int
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    inits: dict[str, Any] = {}
    init_f = _fb_field(buf, graph, _VT_GRAPH_INITIALIZER)
    if init_f:
        v_start, n = _fb_vec(buf, init_f)
        for i in range(n):
            info = _parse_fb_tensor(buf, _fb_indirect(buf, v_start + i * 4))
            inits[info["name"]] = info

    val_infos: dict[str, Any] = {}
    for vt_off in (_VT_GRAPH_INPUT, _VT_GRAPH_OUTPUT, _VT_GRAPH_VALUE_INFO):
        f = _fb_field(buf, graph, vt_off)
        if f:
            v_start, n = _fb_vec(buf, f)
            for i in range(n):
                info = _parse_fb_value_info(buf, _fb_indirect(buf, v_start + i * 4))
                val_infos[info["name"]] = info

    nodes: list[dict[str, Any]] = []
    node_f = _fb_field(buf, graph, _VT_GRAPH_NODE)
    if node_f:
        v_start, n = _fb_vec(buf, node_f)
        for i in range(n):
            nd = _fb_indirect(buf, v_start + i * 4)
            in_f = _fb_field(buf, nd, _VT_NODE_INPUT)
            out_f = _fb_field(buf, nd, _VT_NODE_OUTPUT)
            name_f = _fb_field(buf, nd, _VT_NODE_NAME)
            op_f = _fb_field(buf, nd, _VT_NODE_OP_TYPE)
            attr_f = _fb_field(buf, nd, _VT_NODE_ATTRIBUTE)

            attrs: dict[str, Any] = {}
            if attr_f:
                av_start, an = _fb_vec(buf, attr_f)
                for j in range(an):
                    at = _fb_indirect(buf, av_start + j * 4)
                    aname_f = _fb_field(buf, at, _VT_ATTR_NAME)
                    aname = _fb_str(buf, aname_f) if aname_f else ""
                    if _fb_field(buf, at, _VT_ATTR_I):
                        attrs[aname] = _i64(buf, _fb_field(buf, at, _VT_ATTR_I))
                    elif _fb_field(buf, at, _VT_ATTR_S):
                        attrs[aname] = (
                            _fb_bytes(buf, _fb_field(buf, at, _VT_ATTR_S))
                            .decode("utf-8", errors="replace")
                            .rstrip("\x00")
                        )
                    elif _fb_field(buf, at, _VT_ATTR_INTS):
                        attrs[aname] = _fb_vec_i64(
                            buf, _fb_field(buf, at, _VT_ATTR_INTS)
                        )
                    elif _fb_field(buf, at, _VT_ATTR_F):
                        attrs[aname] = _f32(buf, _fb_field(buf, at, _VT_ATTR_F))

            nodes.append(
                {
                    "name": _fb_str(buf, name_f) if name_f else "",
                    "op_type": _fb_str(buf, op_f) if op_f else "",
                    "inputs": _fb_vec_str(buf, in_f) if in_f else [],
                    "outputs": _fb_vec_str(buf, out_f) if out_f else [],
                    "attrs": attrs,
                }
            )

    return nodes, inits, val_infos


def _parse_fb_metadata_props(buf: bytes, model: int) -> dict[str, str]:
    props: dict[str, str] = {}
    mp_f = _fb_field(buf, model, _VT_MODEL_METADATA_PROPS)
    if mp_f:
        v_start, n = _fb_vec(buf, mp_f)
        for i in range(n):
            entry = _fb_indirect(buf, v_start + i * 4)
            key_f = _fb_field(buf, entry, _VT_ENTRY_KEY)
            val_f = _fb_field(buf, entry, _VT_ENTRY_VALUE)
            key = _fb_str(buf, key_f) if key_f else ""
            val = _fb_str(buf, val_f) if val_f else ""
            if key:
                props[key] = val
    return props


def parse_espdl_metadata(
    path: Path,
    key: bytes | bytearray | str | Path | None = None,
) -> list[dict[str, str]]:
    """Return the Model.metadata_props dictionary for each sub-model in an .espdl file."""
    data = path.read_bytes()
    buffers = _unpack_edl_buffers(data, path, key=key)
    return [_parse_fb_metadata_props(buf, _fb_root(buf, 0)) for buf in buffers]


def parse_espdl_graphs(
    path: Path,
    key: bytes | bytearray | str | Path | None = None,
) -> list[tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]]:
    data = path.read_bytes()
    buffers = _unpack_edl_buffers(data, path, key=key)
    graphs: list[tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]] = []
    for buf in buffers:
        model = _fb_root(buf, 0)
        graph_f = _fb_field(buf, model, _VT_MODEL_GRAPH)
        if graph_f:
            graphs.append(_parse_fb_graph(buf, _fb_indirect(buf, graph_f)))
    if not graphs:
        raise ValueError(f"{path}: no FlatBuffers Model.graph found in any sub-model")
    return graphs
