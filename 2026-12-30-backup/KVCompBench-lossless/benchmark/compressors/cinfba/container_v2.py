"""Batched row-major c∞ba container (v2).

A frame holds one or more logical KV pages and a global escape list.  Each
page uses the original c∞ba 12-byte record (8 low bytes + 4 code bytes) but in
row-major record order, which makes the GPU encoder a single row-per-program
launch.  Escape targets are byte offsets into the batch raw image and are
installed by the decoder after the hot pass.
"""
from __future__ import annotations

import struct
import numpy as np

PAGE_MAGIC = b"CINFBA02"
PAGE_VERSION = 2
RAW_FLAG = 1
PAGE_HEADER = struct.Struct("<8sIIIIQQIIIIQ")
PAGE_HEADER_SIZE = PAGE_HEADER.size

BATCH_MAGIC = b"CINFBA0B"
BATCH_VERSION = 1
BATCH_HEADER = struct.Struct("<8sIIQQIIQQQ")
BATCH_HEADER_SIZE = BATCH_HEADER.size
ESCAPE_BYTES = 4 + 16


def page_geometry(size: int):
    """Return (rows, k_steps, R, tail_len) for a BF16 page byte length."""
    if size < 0 or size % 2:
        raise ValueError("BF16 pages must have an even byte length")
    k_steps = (size // 2) // (64 * 16)
    rows = 64 if k_steps else 0
    R = 2 * k_steps
    tail_len = size - 1024 * R if R else 0
    return rows, k_steps, R, tail_len


def page_header(flags: int, k_steps: int, rows: int, raw_bytes: int,
                tail_len: int, payload_len: int, centers_len: int) -> bytes:
    return PAGE_HEADER.pack(PAGE_MAGIC, PAGE_VERSION, flags, k_steps, rows,
                            raw_bytes, tail_len, payload_len, centers_len, 0, 0, 0)


def batch_header(n_pages: int, total_raw_bytes: int, pages_bytes: int,
                 escape_count: int) -> bytes:
    return BATCH_HEADER.pack(BATCH_MAGIC, BATCH_VERSION, n_pages, total_raw_bytes,
                             pages_bytes, escape_count, 0, 0, 0, 0)


def parse_batch(frame, expected_raw: int | None = None):
    """Validate and split a v2 batch frame.

    The returned page slices are memoryviews into the frame.  Escape arrays are
    numpy views in little-endian byte order.
    """
    view = memoryview(frame)
    if len(view) < BATCH_HEADER_SIZE:
        raise ValueError("Truncated cinfba batch header")
    (magic, version, n_pages, total_raw_bytes, pages_bytes, escape_count,
     reserved0, reserved1, reserved2, reserved3) = BATCH_HEADER.unpack_from(view)
    if magic != BATCH_MAGIC or version != BATCH_VERSION:
        raise ValueError("Invalid cinfba batch header")
    if reserved0 or reserved1 or reserved2 or reserved3:
        raise ValueError("Invalid cinfba batch reserved fields")
    if expected_raw is not None and total_raw_bytes != expected_raw:
        raise ValueError("cinfba batch raw length mismatch")
    pages_start = BATCH_HEADER_SIZE
    pages_end = pages_start + pages_bytes
    if pages_end > len(view):
        raise ValueError("Truncated cinfba page table")
    if n_pages == 0:
        raise ValueError("Empty cinfba batch")
    pages = []
    cursor = pages_start
    raw_cursor = 0
    for index in range(n_pages):
        if cursor + PAGE_HEADER_SIZE > pages_end:
            raise ValueError("Truncated cinfba page header")
        (pmagic, pversion, flags, k_steps, rows, raw_bytes, tail_len,
         payload_len, centers_len, r0, r1, r2) = PAGE_HEADER.unpack_from(view, cursor)
        if pmagic != PAGE_MAGIC or pversion != PAGE_VERSION:
            raise ValueError(f"Invalid cinfba page header at page {index}")
        if r0 or r1 or r2 or flags & ~RAW_FLAG:
            raise ValueError(f"Invalid cinfba page flags at page {index}")
        body = cursor + PAGE_HEADER_SIZE
        if flags & RAW_FLAG:
            if k_steps or rows or payload_len or centers_len or tail_len != raw_bytes:
                raise ValueError(f"Invalid RAW page at page {index}")
            page_end = body + raw_bytes
            if page_end > pages_end:
                raise ValueError("Truncated cinfba RAW page")
            pages.append(dict(index=index, offset=raw_cursor, flags=flags, raw=True,
                              k_steps=0, rows=0, R=0, raw_bytes=raw_bytes,
                              tail_len=raw_bytes, payload_len=0, centers_len=0,
                              raw_data=view[body:page_end]))
            cursor = page_end
        else:
            if not k_steps or rows != 64 or centers_len != 64:
                raise ValueError(f"Invalid page shape at page {index}")
            R = 2 * k_steps
            if R > 128:
                raise ValueError(f"Unsupported row width at page {index}")
            if payload_len != 64 * R * 12:
                raise ValueError(f"Invalid payload length at page {index}")
            shape_bytes = 1024 * R
            if raw_bytes < shape_bytes or tail_len != raw_bytes - shape_bytes:
                raise ValueError(f"Invalid page/tail length at page {index}")
            page_end = body + payload_len + centers_len + tail_len
            if page_end > pages_end:
                raise ValueError("Truncated cinfba compressed page")
            payload_end = body + payload_len
            centers_end = payload_end + centers_len
            pages.append(dict(index=index, offset=raw_cursor, flags=flags, raw=False,
                              k_steps=k_steps, rows=64, R=R, raw_bytes=raw_bytes,
                              tail_len=tail_len, payload_len=payload_len,
                              centers_len=centers_len,
                              payload=view[body:payload_end],
                              centers=view[payload_end:centers_end],
                              tail=view[centers_end:page_end]))
            cursor = page_end
        raw_cursor += raw_bytes
    if cursor != pages_end:
        raise ValueError("cinfba page table length mismatch")
    if raw_cursor != total_raw_bytes:
        raise ValueError("cinfba page raw length mismatch")
    if pages_end + escape_count * ESCAPE_BYTES != len(view):
        raise ValueError("cinfba escape table length mismatch")
    if escape_count:
        targets = np.frombuffer(view, dtype="<u4", count=escape_count,
                                offset=pages_end).astype(np.int64)
        values = np.frombuffer(view, dtype="<u2", count=escape_count * 8,
                               offset=pages_end + escape_count * 4).reshape(escape_count, 8)
        if np.any(targets + 16 > total_raw_bytes) or np.any(targets & 3):
            raise ValueError("cinfba escape target out of range")
    else:
        targets = np.empty(0, dtype=np.int64)
        values = np.empty((0, 8), dtype=np.uint16)
    return dict(total_raw_bytes=total_raw_bytes, pages=pages,
                escape_targets=targets, escape_values=values)


def decode_v2(frame, expected_bytes: int | None = None) -> bytes:
    """Reference CPU decoder for v2 batch frames."""
    info = parse_batch(frame, expected_bytes)
    total = info["total_raw_bytes"]
    out = np.zeros(total, dtype=np.uint8)
    for page in info["pages"]:
        off = page["offset"]
        if page["raw"]:
            out[off:off + page["raw_bytes"]] = np.frombuffer(page["raw_data"], dtype=np.uint8)
            continue
        R = page["R"]
        records = 64 * R
        payload = np.frombuffer(page["payload"], dtype=np.uint8).reshape(records, 12)
        low = payload[:, :8]
        code = np.ascontiguousarray(payload[:, 8:12]).view("<u4").reshape(records)
        centers = np.frombuffer(page["centers"], dtype=np.uint8)
        H = centers[np.repeat(np.arange(64), R)].astype(np.uint32)
        rot = ((code >> 4) | (code << 28)).astype(np.uint32)
        vals = np.zeros((records, 8), dtype=np.uint16)
        for j in range(4):
            hi0 = ((code >> (8 * j)) & 0x87).astype(np.uint32) + H
            hi1 = ((rot >> (8 * j)) & 0x87).astype(np.uint32) + H
            vals[:, j] = low[:, j].astype(np.uint16) | ((hi0 & 0xFFFF).astype(np.uint16) << 8)
            vals[:, 4 + j] = low[:, 4 + j].astype(np.uint16) | ((hi1 & 0xFFFF).astype(np.uint16) << 8)
        shape_bytes = 1024 * R
        out[off:off + shape_bytes] = np.frombuffer(vals.tobytes(), dtype=np.uint8)
        if page["tail_len"]:
            out[off + shape_bytes:off + shape_bytes + page["tail_len"]] = np.frombuffer(page["tail"], dtype=np.uint8)
    if info["escape_targets"].size:
        out16 = out.view("<u2")
        targets = info["escape_targets"]
        values = info["escape_values"]
        chunk = 1 << 16
        cols = np.arange(8, dtype=np.int64)[None, :]
        for start in range(0, len(targets), chunk):
            t = targets[start:start + chunk]
            v = values[start:start + chunk]
            out16[(t[:, None] // 2) + cols] = v
    return bytes(out)
