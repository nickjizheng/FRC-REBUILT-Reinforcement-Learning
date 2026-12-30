"""Render the logged 10 Hz solo match as an overhead diagram, without Isaac.

Example: python scripts/rl/export_original_telemetry.py 0131_train.json match.mp4
Requires Pillow, NumPy, OpenCV and imageio-ffmpeg on the Windows viewer.
"""
import argparse
from bisect import bisect_right
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT, FPS = 1600, 900, 10
BG, WHITE, MUTED, LINE = "#0a121d", "#f3f7fd", "#a1b4cb", "#2d3e52"
GOLD, TEAL, BLUE, RED = "#ffce63", "#61ead0", "#6ea8ff", "#ff8095"
PHASES = {"exit": ("Exiting", "#b0c4ec"), "collect": ("Collecting", TEAL),
          "return": ("Returning", "#c7aaff"), "shoot": ("Shooting", GOLD)}
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
FACES = {"text": "seguisb.ttf", "bold": "segoeuib.ttf", "heavy": "seguibl.ttf",
         "mono": "consolab.ttf"}


@lru_cache(None)
def font(size, face):
    return ImageFont.truetype(str(FONT_DIR / FACES[face]), size)


def label(draw, x, y, value, size=20, color=WHITE, face="text", anchor="lm"):
    draw.text((x, y), str(value), font=font(size, face), fill=color, anchor=anchor)


@lru_cache(None)
def rgb(color):
    return tuple(bytes.fromhex(color[1:]))


def point(x, y):
    # X grows downwards and Y rightwards from the centre of the field.
    return 607 + y*68, 387 + x*68


def field():
    """Static landmark diagram in field metres using the dashboard geometry."""
    scale = 2
    img = Image.new("RGB", (WIDTH*scale, HEIGHT*scale), BG)
    d = ImageDraw.Draw(img)

    def p(y, x):
        return tuple(round(v*scale) for v in point(x, y))

    def box(a, b, c, e, fill=None, stroke=None, thick=1):
        xa, ya = p(a, b)
        xb, yb = p(c, e)
        d.rectangle((min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)),
                    fill, outline=stroke, width=thick*scale)

    def line(a, b, c, e, fill, thick=1):
        d.line((p(a, b), p(c, e)), fill, thick*scale)

    box(-8.27, -4.035, 8.27, 4.035, "#141f2c")
    for side, bg, ink, grid in [(-1, "#122b47", BLUE, "#213e5c"),
                                 (1, "#2b202d", RED, "#3a2c39")]:
        box(8.27*side, -4.035, 3.645*side, 4.035, bg)
        for i in range(1, 9):
            line(i*side, -4, i*side, 4, grid if i > 3 else "#1e2b3a")
        for i in range(-4, 5):
            line(0, i, 3.645*side, i, "#1e2b3a")
            line(3.645*side, i, 8.27*side, i, grid)
        box(8.14*side, -4.035, 8.27*side, 4.035, ink)
        for a in range(-400, 400, 31):
            line(3.645*side, a/100, 3.645*side, a/100 + .15, ink, 2)
        for sign in (-1, 1):
            box(3.08*side, .597*sign, 4.21*side, 2.451*sign, "#2c3a4c", "#677990", 2)
            for i in range(10):
                x = (.71 + i*.18)*sign
                line(3.14*side, x, 4.15*side, x, "#506178", 2)
            box(3.05*side, 2.45*sign, 4.24*side, 2.68*sign, "#526176", "#8393aa", 2)
            for i in range(4):
                y = (3.1 + i*.36)*side
                line(y, 2.76*sign, y, 3.94*sign, "#304d72" if side < 0 else "#573444", 4)
        box(3.045*side, -.6, 4.245*side, .6, "#0a111c", ink, 4)
        ring = [p(3.645*side+.43*math.cos(a*math.pi/4+math.pi/8),
                  .43*math.sin(a*math.pi/4+math.pi/8)) for a in range(8)]
        d.polygon(ring, "#192a3e" if side < 0 else "#3d2533", outline=ink, width=scale*2)
        label(d, *p(3.645*side, 0), "HUB", 16*scale, ink, "bold", "mm")
    for k in range(-395, 396, 35):
        line(0, k/100, 0, k/100+.17, "#52647a", 2)
    box(-8.27, -4.035, 8.27, 4.035, stroke="#58687e", thick=2)
    return img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def clock(t):
    return f"{t//600:02}:{t//10%60:02}.{t%10}"


def robot(pixels, centre, motion, intake):
    """Heading and intake command are recorded. The footprint is schematic."""
    yaw = math.atan2(motion[0], motion[1])
    forward = np.array((math.sin(yaw), math.cos(yaw)))
    across = np.array((-forward[1], forward[0]))

    def poly(coords, color, edge=None, width=2):
        points = np.rint([16*(centre + 68*(u*forward + v*across))
                           for u, v in coords]).astype(np.int32)
        cv2.fillPoly(pixels, [points], rgb(color), cv2.LINE_AA, shift=4)
        if edge:
            cv2.polylines(pixels, [points], True, rgb(edge), width, cv2.LINE_AA, shift=4)

    def rect(u, v, w, h, color, edge=None):
        poly([(u, v), (w, v), (w, h), (u, h)], color, edge)

    rect(-.55, -.44, .32, .44, "#0c1725", WHITE)
    rect(-.48, -.35, .25, .35, "#255292", BLUE)
    for v in (-.435, .335):
        for u in (-.49, .01):
            rect(u, v, u+.25, v+.10, "#192538")
    rect(.33, -.43, .52, .43, TEAL if intake else "#77889f", "#07101b")
    poly([(.32, 0), (-.29, -.225), (-.17, 0), (-.29, .225)], WHITE)


def timeline(t):
    return round(48 + (1552-48)*t/1599)


class Plot:
    def __init__(self, source):
        data = json.loads(source.read_bytes())
        self.rows = rows = data["paths"][0]
        self.motion = data["motion"][0]
        episode = data["episodes"][0]
        if (episode["slot"] != 0 or episode["layout"] != "official"
                or data["summary"]["label"] != "0131_train" or len(rows) != 1600
                or len(self.motion) != len(rows) or rows[-1][5:7] != [294, 282]
                or [r[0] for r in rows] != list(range(1600))):
            raise ValueError("Expected the complete original 0131_train official trace")
        self.starts = [i for i, r in enumerate(rows) if r[1]=="exit" and
                       (i == 0 or rows[i-1][1] != "exit")]
        self.ends = self.starts[1:]+[len(rows)]
        self.centres = np.asarray([point(r[2], r[3]) for r in rows])
        self.trail = np.rint(self.centres*16).astype(np.int32)
        self.graph = np.array([(timeline(r[0]), 842-round(96*r[4]/64)) for r in rows],
                              dtype=np.int32)
        self.base = field()
        d = ImageDraw.Draw(self.base)
        label(d, 44, 36, "SOLO MATCH    /    OFFICIAL FIELD    /    0131", 17, TEAL, "bold")
        label(d, 42, 76, "Original logged telemetry", 34, WHITE, "bold")
        label(d, 1212, 36, "ELAPSED", 17, MUTED, "bold")
        d.line((1190, 113, 1190, 661), LINE, 2)
        label(d, 1216, 134, "FUEL SCORED", 18, GOLD, "bold")
        label(d, 1216, 279, "Launched", 21, MUTED)
        label(d, 1216, 325, "In hopper", 21, MUTED)
        label(d, 1216, 371, "Intake command", 21, MUTED)
        d.line((1216, 409, 1552, 409), LINE, 2)
        label(d, 1216, 550, "Scored this trip", 21, MUTED)
        label(d, 1216, 592, "Trip time", 21, MUTED)
        label(d, 1216, 634, "Peak load", 21, MUTED)
        for (name, color), x in zip(PHASES.values(), [560, 695, 859, 1026]):
            d.line((x, 77, x+21, 77), color, 4)
            label(d, x+31, 76, name, 19)
        label(d, 45, 694, "Hopper load", 24, WHITE, "bold")
        label(d, 1552, 694, "10 Hz    /    Individual FUEL paths omitted", 18, MUTED, anchor="rm")
        for y, n in [(746, 64), (794, 32), (842, 0)]:
            d.line((48, y, 1552, y), LINE, 1)
            label(d, 36, y, n, 16, MUTED, "mono", "rm")
        for t in range(0, 1601, 200):
            x = timeline(t)
            label(d, x, 869, f"{t//10}s", 18, MUTED, "mono", "mm")
        for start in self.starts:
            x = timeline(start)
            d.line((x, 735, x, 842), "#485b72", 2)
        self.base = np.array(self.base)
        cv2.polylines(self.base, [self.graph], False, rgb("#46596f"), 2, cv2.LINE_AA)

    def frame(self, t):
        r = self.rows[t]
        trip = bisect_right(self.starts, t)-1
        a = self.starts[trip]
        held, shots, goals = r[4:7]
        intake = r[10] > .25
        phase, tint = PHASES[r[1]]
        pane = Image.fromarray(self.base)
        d = ImageDraw.Draw(pane)
        label(d, 1210, 76, clock(t), 40, WHITE, "mono")
        label(d, 1552, 76, "/  02:40", 28, MUTED, "mono", "rm")
        label(d, 1210, 197, goals, 99, GOLD, "heavy")
        label(d, 1552, 279, shots, 34, WHITE, "mono", "rm")
        label(d, 1552, 325, held, 34, WHITE, "mono", "rm")
        label(d, 1552, 371, "ON" if intake else "OFF", 23, TEAL if intake else MUTED, "bold", "rm")
        label(d, 1216, 448, f"TRIP   {trip+1:02}   /   {len(self.starts):02}", 19, MUTED, "bold")
        label(d, 1214, 494, phase, 39, tint, "bold")
        for y, value in [(550, f"+{goals-self.rows[a][6]}"),
                         (592, f"{(t-a)/FPS:.1f}s"),
                         (634, max(q[4] for q in self.rows[a:t+1]))]:
            label(d, 1552, y, value, 29, WHITE, "mono", "rm")
        for j in range(trip+1):
            start = self.starts[j]
            end = min(t, self.ends[j]-1)
            x = (timeline(start) + timeline(self.ends[j]-1))//2
            color = WHITE if j == trip else MUTED
            label(d, x, 727, f"Trip {j+1}   +{self.rows[end][6]-self.rows[start][6]}",
                  17, color, "bold", "mm")
        pix = np.array(pane)
        edges = [a]+[i for i in range(a+1,t+1) if self.rows[i][1]!=self.rows[i-1][1]]+[t]
        for u,v in zip(edges,edges[1:]):
            curve = self.trail[u:v+1]
            cv2.polylines(pix, [curve], False, rgb("#0a1928"), 8, cv2.LINE_AA, shift=4)
            cv2.polylines(pix, [curve], False, rgb(PHASES[self.rows[u][1]][1]), 4, cv2.LINE_AA, shift=4)
        cv2.circle(pix, tuple(self.trail[a]), 6*16, rgb(WHITE), 2, cv2.LINE_AA, shift=4)
        robot(pix, self.centres[t], self.motion[t], intake)
        cv2.polylines(pix, [self.graph[:t+1]], False, rgb(TEAL), 3, cv2.LINE_AA)
        x, y = self.graph[t]
        cv2.line(pix, (x,740), (x,844), rgb(WHITE), 1, cv2.LINE_AA)
        cv2.circle(pix, (x,y), 6, rgb(WHITE), -1, cv2.LINE_AA)
        return pix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    plot = Plot(args.source)
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    partial = args.dest.with_suffix(".partial.mp4")
    argv = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-filter_threads", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "1", "-preset", "veryfast",
            "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
    with subprocess.Popen(argv, stdin=subprocess.PIPE,
                          creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)) as enc:
        with enc.stdin:
            for t in range(len(plot.rows)):
                enc.stdin.write(plot.frame(t))
                if t%200 == 0:
                    print("Encoded frame", t, flush=True)
        if enc.wait():
            raise RuntimeError("H.264 encode failed")
    partial.replace(args.dest)
    print("Saved", args.dest)


if __name__ == "__main__":
    main()
