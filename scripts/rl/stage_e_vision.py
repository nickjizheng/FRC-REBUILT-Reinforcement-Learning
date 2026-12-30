"""Compose a 10 Hz onboard replay from camera pixels and their RGB-D projection.

The map shows the visible RGB surface before inference. The triangle, meter
grid and match counters are display annotations only.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from frc_rebuilt.rl.team_timing import AUTO_TICKS, HZ, MATCH_FRAMES, active_tick, frame_count
from frc_rebuilt.rules import MATCH_SEGMENTS


BACKGROUND = "#0B1420"
PANEL = "#132234"
TEXT = "#F4F7FB"
MUTED = "#B4C6D8"
EDGE = "#35465C"
BLUE = "#78BAFF"
GREEN = "#51D9CD"
GOLD = "#FFD36E"
VIDEO_SIZE = (1920, 1080)
CAMERAS = (("Intake", "FRONT"), ("Shooter", "REAR"),
           ("Navigation", "LEFT"), ("Navigation", "RIGHT"))
TILES = ((48, 138), (632, 138), (48, 532), (632, 532))
MAP = (1232, 195)


@lru_cache(maxsize=None)
def font(size, mono=False):
    files = (("consolab.ttf", "DejaVuSansMono-Bold.ttf") if mono else
             ("seguisb.ttf", "DejaVuSans-Bold.ttf"))
    for file in files:
        try:
            return ImageFont.truetype(file, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.0
        return ImageFont.load_default()


def label(canvas, x, y, text, size=26, color=TEXT, anchor="lm", mono=False):
    canvas.text((x, y), str(text), font=font(size, mono), fill=color, anchor=anchor)


def clock(tick, pause):
    t = active_tick(tick, pause)
    if AUTO_TICKS <= tick < AUTO_TICKS + pause:
        segment = "DISABLED"
    else:
        segment = next(s.phase.value.replace("_", " ").upper() for s in MATCH_SEGMENTS
                       if s.start_s * HZ <= t < s.end_s * HZ)
    return t, segment, f"{t//600}:{t//10%60:02d}.{t%10}"


class Dashboard:
    def __init__(self, slot, count):
        self.slot = slot
        self.pause = count - MATCH_FRAMES
        frame_count(self.pause)
        self.base = Image.new("RGB", VIDEO_SIZE, BACKGROUND)
        draw = ImageDraw.Draw(self.base)
        draw.line((48, 111, 1872, 111), EDGE, width=2)
        draw.line((1212, 139, 1212, 904), EDGE, width=2)
        draw.line((48, 936, 1872, 936), EDGE, width=2)
        draw.rectangle((48, 31, 55, 79), fill=BLUE)
        label(draw, 78, 55, f"ROBOT {slot+1:02d}", 34)
        label(draw, 302, 56, "/", 31, EDGE)
        label(draw, 1244, 45, "/ 2:40", 25, MUTED, "rm", True)
        label(draw, 1498, 56, "HELD", 23, MUTED, "rm", True)
        label(draw, 1774, 56, "TEAM", 23, MUTED, "rm", True)
        for (x, y), (name, side) in zip(TILES, CAMERAS, strict=True):
            draw.rounded_rectangle((x-1, y, x+560, y+372), radius=9, fill=PANEL)
            label(draw, x+16, y+28, name, 28)
            label(draw, x+545, y+29, side, 23, BLUE, "rm", True)
        label(draw, 1232, 166, "Fused RGB", 29)
        label(draw, 1872, 167, "160 × 160", 25, BLUE, "rm", True)
        draw.rectangle((1231, 194, 1872, 835), outline=EDGE)
        draw.line((1232, 879, 1312, 879), TEXT, width=3)
        for x in (1233, 1311):
            draw.line((x, 872, x, 886), TEXT, width=3)
        label(draw, 1330, 878, "1 m", 26, MUTED)
        label(draw, 1872, 878, "↑   Robot forward", 26, GREEN, "rm")
        label(draw, 48, 978, "CAMERA INPUT", 22, MUTED, mono=True)
        label(draw, 48, 1020, "4 × 640 × 360 RGB-D", 31, BLUE)
        label(draw, 632, 978, "VALID DEPTH SAMPLES", 22, MUTED, mono=True)
        label(draw, 1232, 978, "OBSERVED CELLS", 22, MUTED, mono=True)

    def draw(self, tick, rows, rgb, grid_rgb, points, observed):
        image = self.base.copy()
        for tile, (x, y) in zip(rgb, TILES, strict=True):
            camera = Image.fromarray(tile).resize((560, 315), Image.Resampling.LANCZOS)
            image.paste(camera, (x, y+56))
        fused = Image.fromarray(grid_rgb).resize((640, 640), Image.Resampling.NEAREST)
        lines = ImageDraw.Draw(fused, "RGBA")
        for p in range(80, 640, 80):
            lines.line((p, 0, p, 640), (190, 205, 222, 54))
            lines.line((0, p, 640, p), (190, 205, 222, 54))
        lines.polygon([(320, 287), (342, 344), (320, 334), (298, 344)],
                      fill=GREEN, outline=BACKGROUND, width=3)
        image.paste(fused, MAP)
        draw = ImageDraw.Draw(image)
        row = rows[self.slot]
        t, segment, elapsed = clock(tick, self.pause)
        label(draw, 346, 57, str(row["phase"]).upper(), 33, GREEN, mono=True)
        label(draw, 632, 43, segment, 24, mono=True)
        label(draw, 1120, 43, elapsed, 30, anchor="rm", mono=True)
        for part in MATCH_SEGMENTS:
            left = 632 + round(part.start_s * 3.84)
            right = 632 + round(part.end_s * 3.84) - 5
            draw.rectangle((left, 74, right, 79), fill=EDGE)
            progress = min(1., (t/HZ - part.start_s) / (part.end_s - part.start_s))
            if progress > 0:
                draw.rectangle((left, 74, left+round((right-left)*progress), 79), fill=BLUE)
        label(draw, 1566, 54, int(row["load"]), 40, TEXT, "rm", True)
        label(draw, 1872, 54, int(rows["goals"].sum()), 41, GOLD, "rm", True)
        label(draw, 632, 1020, f"{points:,}", 34, TEXT, mono=True)
        label(draw, 1232, 1020, f"{observed:>6,} / 25,600", 33, GOLD, mono=True)
        label(draw, 1872, 1020, f"{observed/25600:.1%}", 33, GREEN, "rm", True)
        return image


def movie(path, data, slot, observations):
    """Stream synchronized uncompressed frames into a single H.264 file."""
    import imageio_ffmpeg

    path = Path(path)
    partial = path.with_suffix(".part.mp4")
    if path.suffix.lower() != ".mp4" or path.exists() or partial.exists():
        raise ValueError("Choose a fresh MP4 output path")
    path.parent.mkdir(parents=True, exist_ok=True)
    display = Dashboard(slot, len(data))
    args = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "1920x1080",
            "-framerate", str(HZ), "-i", "pipe:0", "-filter_threads", "2",
            "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
            "-an", "-c:v", "libx264", "-threads", "5", "-crf", "15", "-preset", "fast",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", "-metadata", f"title=Robot {slot+1} | Four RGB-D views and fused map",
            "-metadata", "comment=Isaac Sim camera re-render from the recorded robot, slide and FUEL poses.",
            str(partial)]
    count = 0
    with subprocess.Popen(args, stdin=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            for tick, rgb, _, grid, report in observations:
                if tick != count or report["robot"] != slot+1 or report["tick"] != tick:
                    raise ValueError("Camera frames out of order")
                image = display.draw(tick, data[tick], rgb, grid.rgb, report["points"], report["observed_cells"])
                pixels = image.tobytes()
                if proc.stdin.write(pixels) != len(pixels):
                    raise IOError("Incomplete RGB frame")
                count += 1
                if count % HZ == 1:
                    print("CAMERA_COVERAGE", tick, *report["point_counts"], report["observed_cells"], flush=True)
                if count % 100 == 0 or count == len(data):
                    print("VISION_FRAME", count, "of", len(data), flush=True)
        finally:
            proc.stdin.close()
        if proc.wait(timeout=120) or count != len(data):
            raise RuntimeError("Incomplete vision replay")
    partial.replace(path)
