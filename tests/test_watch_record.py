"""Exercise the 10 Hz replay player without a desktop or an Isaac process."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts.rl import watch_record as player


@pytest.fixture
def view(tmp_path, monkeypatch):
    window = MagicMock()
    window.winfo_screenwidth.return_value = 1920
    window.winfo_screenheight.return_value = 1080
    window.winfo_reqwidth.return_value = 1152
    window.winfo_reqheight.return_value = 878
    monkeypatch.setattr(player.tk, "Tk", lambda: window)
    for kind in ("Label", "Canvas", "Button", "Frame"):
        monkeypatch.setattr(player.tk, kind, lambda *a, **kw: MagicMock())
    monkeypatch.setattr(player.Image, "open", MagicMock())
    monkeypatch.setattr(player.ImageTk, "PhotoImage", MagicMock())
    clock = SimpleNamespace(now=1., time_ns=lambda: 1)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(player, "time", clock)
    frames = tmp_path/"frames"
    frames.mkdir()

    def publish(rows, *, complete=False):
        for index in range(len(rows)):
            (frames/f"{index:04d}.jpg").touch()
        draft = tmp_path/"path.tmp"
        draft.write_text(json.dumps(rows))
        draft.replace(tmp_path/"path.json")
        if complete:
            (tmp_path/"complete").touch()

    def start(*, physical=True):
        if physical:
            (tmp_path/"physical.json").write_text(json.dumps(dict(
                source="0131_train", original_goals=282, seed=137300, ticks=1599)))
        return player.Replay(tmp_path)

    def advance(ui, seconds=.5):
        clock.now += seconds
        ui.tick()

    return publish, start, advance


def row(i, mode="exit", goals=0):
    return [i, mode, 0., 0., 8, goals, goals]


def test_archive_counts_late_arrivals_on_the_volley_that_launched_them():
    rows=[row(0),row(1,"shoot"),row(2,"shoot",2),row(3,"exit",3),
          row(4,"return",4),row(5,"shoot",4),row(6,"shoot",5)]
    assert player.segments(rows,by_volley=True)[0]==[(0,3,4),(3,7,1)]
    assert [r[6] for r in rows]==[0,0,2,3,4,4,5]


def test_buffering_and_progress_do_not_invent_frames_or_replay_original_score(view, tmp_path):
    publish, start, advance = view
    ui = start()
    assert ui.frame == -1 and ui.buffering
    assert not ui.score.configure.called
    publish([row(0)])
    advance(ui)
    assert ui.frame == 0 and not ui.buffering
    assert "PhysX" in ui.w.title.call_args.args[0]
    assert "282" not in ui.score.configure.call_args.kwargs["text"]
    advance(ui, 10)
    assert ui.frame == 0 and ui.buffering
    assert "Buffering" in ui.message.configure.call_args.kwargs["text"]
    assert not (tmp_path/"seek.txt").exists()
    publish([row(0)]+[row(i, "shoot", i) for i in range(1, 11)])
    advance(ui, 10)
    assert ui.frame == 1 and not ui.buffering
    assert "1 " in ui.score.configure.call_args.kwargs["text"]
    assert len(ui.jumps) == 1
    ui.toggle()
    ui.seek(500)
    advance(ui)
    assert ui.frame == 10 and ui.paused
    ui.seek(0)
    advance(ui)
    assert ui.frame == 0


def test_pause_at_live_edge_does_not_move_when_measurements_arrive(view):
    publish, start, advance = view
    publish([row(0)])
    ui = start()
    advance(ui)
    ui.toggle()
    assert ui.paused
    publish([row(0), row(1, "home"), row(2, "ferry")], complete=True)
    advance(ui)
    assert ui.frame == 0 and ui.end == 2
    ui.toggle()
    advance(ui, .15)
    assert ui.frame == 1 and "Home" in ui.phase.configure.call_args.kwargs["text"]
    advance(ui, .1)
    assert ui.frame == 2 and "Ferry" in ui.phase.configure.call_args.kwargs["text"]
    advance(ui, 10)
    assert ui.frame == 2 and not ui.buffering
    ui.seek(0, True)
    advance(ui, .01)
    assert ui.frame == 0


def test_single_frame_complete_and_legacy_playback(view, tmp_path):
    publish, start, advance = view
    publish([row(0)], complete=True)
    ui = start()
    advance(ui)
    assert ui.frame == 0 and not ui.buffering
    (tmp_path/"physical.json").unlink()
    publish([row(0), row(1, "shoot", 1)])
    ui = start(physical=False)
    assert "Full match replay" in ui.w.title.call_args.args[0]
    assert "0   /   1" in ui.score.configure.call_args.kwargs["text"]
    (tmp_path/"frames"/"0001.jpg").unlink()
    advance(ui)
    assert ui.buffering and (tmp_path/"seek.txt").exists()


def test_original_tail_uses_source_clock_and_local_frame_indices(view, tmp_path):
    publish, start, advance = view
    (tmp_path/"original_tail.json").touch()
    rows = [row(1559+i, "shoot", 280+(i >= 10)+(i >= 20)) for i in range(40)]
    publish(rows, complete=True)
    (tmp_path/"frames"/"0000.jpg").unlink()
    ui = start(physical=False)
    assert ui.buffering and not (tmp_path/"seek.txt").exists()
    assert "155.9" in ui.message.configure.call_args.kwargs["text"]
    assert "Original final volley" in ui.w.title.call_args.args[0]
    (tmp_path/"frames"/"0000.jpg").touch()
    advance(ui)
    assert ui.frame == 0 and not ui.jumps
    assert ui.timer.configure.call_args.kwargs["text"] == "155.9 s"
    assert "280" in ui.score.configure.call_args.kwargs["text"]
    advance(ui, 5)
    assert ui.frame == 39 and ui.paused
    assert ui.timer.configure.call_args.kwargs["text"] == "159.8 s"
    assert "282" in ui.score.configure.call_args.kwargs["text"]
    assert player.Image.open.call_args.args[0].name == "0039.jpg"
