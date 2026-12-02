#!/usr/bin/env python3
"""Build a looping GIF that sequences the three official BrainWeb demo figures.

Reads only these committed files:

  docs/demo_outputs/sequence_waveform.png
  docs/demo_outputs/method_schematic.png
  docs/demo_outputs/demo_overview.png

Writes ``docs/demo_outputs/demo_preview.gif``.

Each frame is one of those PNGs, uniformly scaled down to fit a shared canvas
and letterboxed on white. Captions sit outside the figure. There is no
crossfade, so the GIF never invents a frame between the official figures.
Maps are not redrawn, recolored, cropped, or sharpened.

The script does not import the fitting code and does not read ``metrics.json``.
It does not run ``scripts/run_demo.py``. Regenerate the PNGs first, with the
command in the README Demo section, only when those files themselves should
change.

Pillow is used only for this preview. It is not part of the demo fitting stack
and is not in ``requirements.txt``. The GIF in git was written with Pillow
13.0.0. Another Pillow version can change bytes and the palette; the source
figures do not.

  pip install pillow
  python scripts/make_demo_preview.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Pillow is required to build the preview: pip install pillow")


ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "docs" / "demo_outputs"
DEFAULT_OUT = DEMO_DIR / "demo_preview.gif"

# Shared canvas. Wide enough that the BrainWeb overview stays recognizable
# in a GitHub README column, narrow enough that the caption stays large.
CANVAS_W = 1000
MARGIN_X = 32
MARGIN_Y = 22
CHIP_H = 36
CHIP_GAP = 10

BG = (255, 255, 255)
INK = (22, 22, 22)
MUTED = (60, 60, 60)
RULE = (214, 214, 214)
WHITE = (255, 255, 255)
CHIP_ACTIVE = (28, 28, 28)
CHIP_INACTIVE = (246, 246, 246)
CHIP_BORDER = (186, 186, 186)

# Hundredths of a second would be the GIF unit; Pillow takes milliseconds.
# Results stays up longer so the overview can be read. No frame is a flicker.
DURATIONS_MS = (2000, 2000, 3000)
N_COLORS = 256

TITLE = "Educational digital-phantom demo"
DISCLAIMER = "Not a clinical diagnostic tool. Not in-vivo or scanner validation."
META = "BrainWeb subject 04, mid-axial z = 182. This is not the circular WM/GM/CSF disk."


@dataclass(frozen=True)
class PreviewFrame:
    filename: str
    step: str
    caption: str


FRAMES: tuple[PreviewFrame, ...] = (
    PreviewFrame(
        "sequence_waveform.png",
        "Waveform",
        "Pulse sequence: pypulseq spoiled GRE, written as a Pulseq .seq file. It has not been run on a scanner.",
    ),
    PreviewFrame(
        "method_schematic.png",
        "Method",
        "Method: analytic spoiled GRE and a mono-exponential spin echo, Sled–Pike RP for MT, then qMRLab-style fitting.",
    ),
    PreviewFrame(
        "demo_overview.png",
        "Results",
        "Results: BrainWeb maps and masked metrics from that same run. Internal consistency on this phantom, not physical validation.",
    ),
)


def _font_path(bold: bool) -> Path:
    """DejaVu Sans, so a rerun on another machine uses the same outlines."""
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu") / filename,
        Path("/usr/share/fonts/dejavu") / filename,
        Path("/usr/local/share/fonts/dejavu") / filename,
    ]
    try:
        import matplotlib
    except ImportError:
        matplotlib = None
    if matplotlib is not None:
        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / filename)
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit(
        f"Could not find {filename}. Install DejaVu Sans so the preview text is deterministic."
    )


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    regular = str(_font_path(False))
    bold = str(_font_path(True))
    return {
        "title": ImageFont.truetype(bold, 26),
        "body": ImageFont.truetype(regular, 18),
        "meta": ImageFont.truetype(regular, 16),
        "chip": ImageFont.truetype(bold, 16),
        "note": ImageFont.truetype(regular, 15),
    }


def _line_step(font: ImageFont.FreeTypeFont) -> int:
    ascent, descent = font.getmetrics()
    return ascent + descent + 5


def _wrap(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if font.getlength(trial) <= max_width:
            current = trial
            continue
        if not current:
            raise SystemExit(f"Caption word does not fit the canvas: {word}")
        lines.append(current)
        current = word
    if current:
        lines.append(current)
    return lines


def _load_rgb(path: Path) -> Image.Image:
    if not path.is_file():
        raise SystemExit(
            f"Missing {path}. This preview is built only from the committed Demo figures "
            "(python scripts/run_demo.py --phantom brain --seed 42)."
        )
    image = Image.open(path)
    image.load()
    if image.mode == "RGB":
        return image
    # Matplotlib saves an opaque RGBA. Flatten so the GIF canvas is white,
    # which is the same background the PNG already uses.
    flat = Image.new("RGB", image.size, BG)
    if image.mode == "RGBA":
        flat.paste(image, mask=image.getchannel("A"))
        return flat
    return image.convert("RGB")


def _fit_downscale(image: Image.Image, max_w: int, max_h: int) -> Image.Image:
    """Uniform downscale only. Never enlarge, crop, or filter per map."""
    scale = min(max_w / image.width, max_h / image.height, 1.0)
    if scale == 1.0:
        return image
    size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
    return image.resize(size, Image.Resampling.LANCZOS)


def _slot_size(overview: Image.Image, content_w: int) -> tuple[int, int]:
    """The results figure defines the slot, so it is not letterboxed away."""
    scale = min(content_w / overview.width, 1.0)
    return content_w, max(1, int(round(overview.height * scale)))


def _paste_figure(
    canvas: Image.Image,
    source: Image.Image,
    slot_origin: tuple[int, int],
    slot: tuple[int, int],
) -> None:
    fitted = _fit_downscale(source, slot[0], slot[1])
    x = slot_origin[0] + (slot[0] - fitted.width) // 2
    y = slot_origin[1] + (slot[1] - fitted.height) // 2
    canvas.paste(fitted, (x, y))


def _draw_chips(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont,
    origin: tuple[int, int],
    content_w: int,
    active: int,
) -> None:
    chip_w = (content_w - CHIP_GAP * (len(FRAMES) - 1)) // len(FRAMES)
    x = origin[0]
    y = origin[1]
    for index, frame in enumerate(FRAMES):
        active_chip = index == active
        fill = CHIP_ACTIVE if active_chip else CHIP_INACTIVE
        outline = CHIP_ACTIVE if active_chip else CHIP_BORDER
        text_fill = WHITE if active_chip else INK
        box = [x, y, x + chip_w - 1, y + CHIP_H - 1]
        draw.rounded_rectangle(box, radius=6, fill=fill, outline=outline, width=1)
        label = f"{index + 1}  {frame.step}"
        draw.text(
            (x + chip_w / 2, y + CHIP_H / 2),
            label,
            font=font,
            fill=text_fill,
            anchor="mm",
        )
        x += chip_w + CHIP_GAP


def _draw_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    xy: tuple[int, int],
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    step: int,
) -> None:
    x, y = xy
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill, anchor="lt")
        y += step


def compose_frames(sources: list[Image.Image], fonts: dict[str, ImageFont.FreeTypeFont]) -> list[Image.Image]:
    """RGB frames. Every frame shares one canvas so the loop does not jump."""
    content_w = CANVAS_W - 2 * MARGIN_X
    slot = _slot_size(sources[-1], content_w)
    title_step = _line_step(fonts["title"])
    body_step = _line_step(fonts["body"])
    meta_step = _line_step(fonts["meta"])
    note_step = _line_step(fonts["note"])

    disclaimer = _wrap(DISCLAIMER, fonts["body"], content_w)
    meta = _wrap(META, fonts["meta"], content_w)
    captions = [_wrap(frame.caption, fonts["body"], content_w) for frame in FRAMES]
    notes = [
        _wrap(
            f"File {frame.filename}, uniformly scaled to fit. The figure is not redrawn.",
            fonts["note"],
            content_w,
        )
        for frame in FRAMES
    ]
    caption_rows = max(len(lines) for lines in captions)
    note_rows = max(len(lines) for lines in notes)

    y = MARGIN_Y
    y_title = y
    y = y_title + title_step + 6
    y_disclaimer = y
    y = y_disclaimer + body_step * len(disclaimer) + 2
    y_meta = y
    y = y_meta + meta_step * len(meta) + 12
    y_rule = y
    y = y_rule + 1 + 12
    y_chips = y
    y = y_chips + CHIP_H + 14
    y_slot = y
    y = y_slot + slot[1] + 14
    y_caption = y
    y = y_caption + body_step * caption_rows + 4
    y_note = y
    height = y_note + note_step * note_rows + MARGIN_Y

    frames: list[Image.Image] = []
    for index, (source, frame) in enumerate(zip(sources, FRAMES)):
        canvas = Image.new("RGB", (CANVAS_W, height), BG)
        draw = ImageDraw.Draw(canvas)
        draw.text((MARGIN_X, y_title), TITLE, font=fonts["title"], fill=INK, anchor="lt")
        _draw_lines(draw, disclaimer, (MARGIN_X, y_disclaimer), fonts["body"], INK, body_step)
        _draw_lines(draw, meta, (MARGIN_X, y_meta), fonts["meta"], MUTED, meta_step)
        draw.line([(MARGIN_X, y_rule), (CANVAS_W - MARGIN_X, y_rule)], fill=RULE, width=1)
        _draw_chips(draw, fonts["chip"], (MARGIN_X, y_chips), content_w, index)
        _paste_figure(canvas, source, (MARGIN_X, y_slot), slot)
        _draw_lines(draw, captions[index], (MARGIN_X, y_caption), fonts["body"], INK, body_step)
        _draw_lines(draw, notes[index], (MARGIN_X, y_note), fonts["note"], MUTED, note_step)
        frames.append(canvas)
    return frames


def quantize_frame(image: Image.Image) -> Image.Image:
    """Median-cut, no k-means. Floyd–Steinberg is deterministic for a fixed image."""
    return image.quantize(
        colors=N_COLORS,
        method=Image.Quantize.MEDIANCUT,
        kmeans=0,
        dither=Image.Dither.FLOYDSTEINBERG,
    )


def write_gif(frames: list[Image.Image], out_path: Path) -> None:
    if len(frames) != len(DURATIONS_MS):
        raise SystemExit("Frame count and durations do not match.")
    sizes = {frame.size for frame in frames}
    if len(sizes) != 1:
        raise SystemExit(f"Frames differ in size: {sorted(sizes)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette_frames = [quantize_frame(frame) for frame in frames]
    palette_frames[0].save(
        out_path,
        format="GIF",
        save_all=True,
        append_images=palette_frames[1:],
        duration=list(DURATIONS_MS),
        loop=0,
        disposal=2,
        optimize=False,
    )


def build_preview(out_path: Path = DEFAULT_OUT) -> Path:
    fonts = _load_fonts()
    sources = [_load_rgb(DEMO_DIR / frame.filename) for frame in FRAMES]
    # The third source is the overview and defines the slot. Keep that order.
    if FRAMES[-1].filename != "demo_overview.png":
        raise SystemExit("The results figure must stay last so it defines the canvas slot.")
    frames = compose_frames(sources, fonts)
    write_gif(frames, out_path)
    return out_path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="GIF path (default: docs/demo_outputs/demo_preview.gif)",
    )
    args = parser.parse_args(argv)
    out_path = build_preview(args.out)
    size = out_path.stat().st_size
    print(f"Wrote {out_path} ({len(FRAMES)} frames, {size} bytes, Pillow {Image.__version__})")
    for frame in FRAMES:
        path = DEMO_DIR / frame.filename
        print(f"  {frame.filename} sha256 {_sha256(path)}")
    print(f"  gif sha256 {_sha256(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
