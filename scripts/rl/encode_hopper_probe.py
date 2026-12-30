"""Add the live chamber reading to a 30 Hz hopper render and encode it."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

SIZE = (1600, 900)
PHASES = {
    "start": "Start", "fill1": "Pass 1", "fill2": "Pass 2",
    "hold1": "Settling", "hold2": "Settling", "reposition": "Reposition",
    "settle": "Settled", "return": "Return", "shoot": "Shooting",
}


@lru_cache
def face(size):
    for name in ("seguisb.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=128)
def badge(load, phase):
    # Supersample only the small overlay. Keep the divider and phase fixed
    # when the reading crosses 9 or 99.
    s = 3
    panel = Image.new("RGBA", (252*s, 56*s))
    draw = ImageDraw.Draw(panel)
    draw.rounded_rectangle((0, 0, panel.width-1, panel.height-1), 13*s,
                           fill=(11, 19, 30, 221), outline=(102, 113, 126, 155), width=2)
    draw.line((127*s, 15*s, 127*s, 41*s), fill=(97, 111, 128, 239), width=s)
    number, unit = face(31*s), face(16*s)
    left = (127*s-number.getlength(str(load))-7*s-unit.getlength("FUEL"))/2
    draw.text((left, 39*s), str(load), font=number, anchor="ls", fill="#FAFCFF")
    draw.text((left+number.getlength(str(load))+7*s, 37*s), "FUEL",
              font=unit, anchor="ls", fill="#D5E1EF")
    label = PHASES.get(phase, phase.replace("_", " ").title())
    font = face(18*s)
    if font.getlength(label) > 111*s:
        font = face(max(1, int(18*s * 111*s / font.getlength(label))))
    draw.text((189*s, 34*s), label, font=font, anchor="ms", fill="#E5ECF4")
    return panel.resize((252, 56), Image.Resampling.LANCZOS)


def annotate(out, row):
    path = out/"frames"/f"{row['frame']:04d}.jpg"
    with Image.open(path) as source:
        if source.size != SIZE:
            raise ValueError(f"Unexpected size {source.size} for {path}")
        image = source.convert("RGB")
    overlay = badge(row["load"], row["phase"])
    image.paste(overlay, (28, 26), overlay)
    return image


def export(out, preview=None):
    rows = json.loads((out/"plan.json").read_text(encoding="utf-8-sig"))
    if not rows or any(row["frame"] != i for i, row in enumerate(rows)):
        raise ValueError("Expected a nonempty, consecutive frame plan starting at zero")
    if preview is not None:
        if not 0 <= preview < len(rows):
            raise ValueError(f"Preview frame outside 0..{len(rows)-1}")
        dest = out/"preview.jpg"
        annotate(out, rows[preview]).save(dest, quality=97, subsampling=0)
        return dest

    for i in range(len(rows)):
        path = out/"frames"/f"{i:04d}.jpg"
        if not path.is_file():
            raise FileNotFoundError(path)
    dest = out/"intake.mp4"
    with TemporaryDirectory(dir=out, prefix=".encode-") as scratch:
        part = Path(scratch)/dest.name
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}",
            "-r", "30", "-i", "-", "-an", "-filter_threads", "2",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:v", "libx264", "-threads", "4", "-crf", "16", "-preset", "fast",
            "-movflags", "+faststart", str(part),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as video:
            for row in rows:
                video.stdin.write(annotate(out, row).tobytes())
        if video.returncode:
            raise subprocess.CalledProcessError(video.returncode, command)
        part.replace(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Render directory with plan.json and frames/")
    parser.add_argument("--preview", type=int, metavar="FRAME", help="Write only preview.jpg")
    args = parser.parse_args()
    print(export(args.out, args.preview))
