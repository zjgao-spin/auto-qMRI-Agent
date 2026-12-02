"""The shareable preview sequences the three official Demo figures."""

from __future__ import annotations

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIF = ROOT / "docs" / "demo_outputs" / "demo_preview.gif"
README = ROOT / "README.md"


def _skip_subblocks(data: bytes, index: int) -> int:
    while True:
        if index >= len(data):
            raise AssertionError("truncated GIF sub-block")
        size = data[index]
        index += 1
        if size == 0:
            return index
        index += size
        if index > len(data):
            raise AssertionError("truncated GIF sub-block")


def gif_frame_delays_cs(data: bytes) -> list[int]:
    """Delay of each image, in centiseconds, from the graphic-control extensions."""
    if data[:6] != b"GIF89a":
        raise AssertionError("not a GIF89a")
    index = 13
    if data[10] & 0x80:
        index += 3 * (1 << ((data[10] & 0x07) + 1))
    delays: list[int] = []
    pending: int | None = None
    while index < len(data):
        block = data[index]
        if block == 0x3B:
            break
        if block == 0x21:
            label = data[index + 1]
            index += 2
            if label == 0xF9:
                if data[index] != 4:
                    raise AssertionError("graphic-control block is not 4 bytes")
                pending = struct.unpack_from("<H", data, index + 2)[0]
            index = _skip_subblocks(data, index)
            continue
        if block == 0x2C:
            delays.append(0 if pending is None else pending)
            pending = None
            packed = data[index + 9]
            index += 10
            if packed & 0x80:
                index += 3 * (1 << ((packed & 0x07) + 1))
            index += 1  # LZW minimum code size
            index = _skip_subblocks(data, index)
            continue
        raise AssertionError(f"unexpected GIF block {block:#x} at {index}")
    return delays


def test_demo_preview_is_a_short_three_frame_loop():
    data = GIF.read_bytes()
    assert data[:6] == b"GIF89a"
    # Shareable on GitHub: well under a few MB, and not a huge canvas.
    assert len(data) < 1_500_000
    width, height = struct.unpack_from("<HH", data, 6)
    assert width <= 1200
    assert height <= 1400
    delays = gif_frame_delays_cs(data)
    assert delays == [200, 200, 300]
    # Netscape sub-block: loop count 0 means forever. The trailing 0 ends the block.
    assert b"NETSCAPE2.0\x03\x01\x00\x00\x00" in data


def test_readme_demo_leads_with_the_preview_and_keeps_the_static_panels():
    readme = README.read_text()
    demo = readme.split("## Demo", 1)[1].split("## Limits", 1)[0]
    preview = demo.index("docs/demo_outputs/demo_preview.gif")
    waveform = demo.index("docs/demo_outputs/sequence_waveform.png")
    method = demo.index("docs/demo_outputs/method_schematic.png")
    overview = demo.index("docs/demo_outputs/demo_overview.png")
    assert preview < waveform < method < overview
    assert "not a clinical diagnostic tool, and not in-vivo or scanner validation." in demo
    assert "Maps are not redrawn." in demo
    # The hero table and the MTsat rounding note stay as they were.
    assert "| T1 | 0.0090 | +0.00035 s | 0.9980 |" in demo
    assert "MTsat R² is **0.9996** (JSON **0.999559**), not 1.000." in demo
