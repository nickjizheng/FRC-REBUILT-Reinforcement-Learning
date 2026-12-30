"""Check the replay clock, image composition and published video provenance."""
import json

import numpy as np
from PIL import Image
import pytest

from scripts.rl import stage_e_vision as views
from scripts.rl import verify_stage_e as audit


def test_vision_clock_stops_during_the_transition():
    assert views.clock(199, 30) == (199, "AUTO", "0:19.9")
    assert views.clock(200, 30) == (200, "DISABLED", "0:20.0")
    assert views.clock(229, 30) == (200, "DISABLED", "0:20.0")
    assert views.clock(230, 30) == (200, "TRANSITION", "0:20.0")
    assert views.clock(282, 30) == (252, "TRANSITION", "0:25.2")
    assert views.clock(1629, 30) == (1599, "ENDGAME", "2:39.9")
    assert views.clock(200, 0) == (200, "TRANSITION", "0:20.0")
    with pytest.raises(ValueError):
        views.Dashboard(0, 1601)


def test_four_tiles_keep_their_order_and_the_map_is_robot_relative():
    rows = np.zeros(3, dtype=[("phase", "U12"), ("load", "i4"), ("goals", "i4")])
    rows["phase"][0] = "collect"
    rows["goals"] = (63, 65, 71)
    rows["load"][0] = 20
    rgb = np.zeros((4, 360, 640, 3), dtype=np.uint8)
    colors = [(120, 20, 40), (40, 120, 70), (30, 40, 180), (240, 70, 20)]
    for i, color in enumerate(colors):
        rgb[i] = color
    grid = np.zeros((160, 160, 3), dtype=np.uint8)
    grid[2, 4] = [214, 134, 20]
    dashboard = views.Dashboard(0, 1630)
    frame = dashboard.draw(282, rows, rgb, grid, 39095, 7627)
    assert frame.size == (1920, 1080)
    for (x, y), color in zip(views.TILES, colors, strict=True):
        assert frame.getpixel((x+280, y+200)) == color
    mx, my = views.MAP
    assert frame.getpixel((mx+17, my+9)) == (214, 134, 20)
    assert frame.getpixel((mx+17, my+630)) == (0, 0, 0)
    assert grid[80, 80].tolist() == [0, 0, 0]


def test_match_videos_are_embedded_as_standalone_github_players():
    alliance = json.loads((audit.DATA / "match_729.json").read_bytes())
    solo = json.loads((audit.DATA / "solo_282.json").read_bytes())
    team = alliance["web_player"]
    rerun = solo["physics_rerun"]["video"]["web_player"]
    telemetry = solo["assets"]["FRC-282-telemetry.mp4"]["web_player"]
    assert len({team, rerun, telemetry}) == 3
    for page, players in (
        ("README.md", [team, rerun]),
        ("docs/STAGE_E.md", [team, rerun, telemetry]),
    ):
        # GitHub renders an attachment as a video when its URL is a paragraph of its own.
        paragraphs = (audit.ROOT / page).read_text(encoding="utf-8").split("\n\n")
        embedded = [p for p in paragraphs if p.startswith("https://github.com/user-attachments/assets/")]
        assert embedded[:len(players)] == players


def test_vision_preview_loops_and_links_to_the_complete_camera_replay():
    vision = json.loads((audit.DATA / "match_729.json").read_bytes())["vision_replay"]
    for page in ("README.md", "docs/STAGE_E.md"):
        text = (audit.ROOT / page).read_text(encoding="utf-8")
        preview, = (line for line in text.splitlines() if "stage-e/vision.webp" in line)
        assert preview.startswith("[![") and preview.endswith("/" + vision["file"] + ")")
        assert vision["web_player"] not in text
    with Image.open(audit.VIDEO.parent / "vision.webp") as clip:
        assert clip.is_animated and clip.info["loop"] == 0
        assert clip.width >= 960 and clip.width * 9 == clip.height * 16
        elapsed_ms = 0
        for i in range(clip.n_frames):
            clip.seek(i)
            clip.load()
            elapsed_ms += clip.info["duration"]
        assert 0 < elapsed_ms < 10000


def test_telemetry_and_rerun_keep_separate_shot_counts():
    record = json.loads((audit.DATA / "solo_282.json").read_bytes())
    assert record["shots"] == 294 and record["physics_rerun"]["shots"] == 292
    assert record["physics_rerun"]["video"]["frames"] == 4800
    assert record["physics_rerun"]["video"]["source_samples"] == 1600
    assert record["physics_rerun"]["video"]["web_sha256"] != record["assets"]["FRC-282-telemetry.mp4"]["sha256"]
