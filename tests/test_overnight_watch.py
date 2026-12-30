"""The local supervisor's injected runners never launch or signal a process."""
import json

import pytest

from scripts.rl import overnight_watch as watch


def test_arg_scope_and_identity(tmp_path):
    args = watch.parse(["--out", str(tmp_path), "--num-envs", "6", "--", "--seed", "11"])
    cmd = watch.command(args.out, args.num_envs, args.extra)
    assert cmd[-2:] == ["--seed", "11"]
    assert watch.owns(cmd, tmp_path)
    assert watch.owns(["python", str(watch.WORKER), f"--out={tmp_path}"], tmp_path)
    assert not watch.owns(cmd, tmp_path/"other")
    assert not watch.owns(["python", "watch_spatial.py", "--out", str(tmp_path)], tmp_path)
    assert not watch.owns(["python", "overnight.py"], tmp_path)
    assert not watch.owns(["python", "wrapper.py", *cmd], tmp_path)
    for bad in ("--num-envs=8", "--out=elsewhere", "--out", "--num-envs"):
        with pytest.raises(SystemExit):
            watch.parse(["--out", str(tmp_path), "--", bad])


def test_second_lock_rejected_and_release(tmp_path):
    with watch.exclusive(tmp_path):
        with pytest.raises(RuntimeError):
            with watch.exclusive(tmp_path):
                pytest.fail("duplicate lock")
    with watch.exclusive(tmp_path):
        pass


def test_noise_and_partial_logs_do_not_hide_freeze(tmp_path):
    log = tmp_path/"worker_001.log"
    log.touch()
    heart = watch.Heartbeat(log, 0)
    log.write_bytes(b"[Warning] display chatter\nOVERNIGHT_TI")
    heart.poll(100)
    assert heart.last == 0
    with log.open("ab") as f:
        f.write(b"CK 20\r\n")
    heart.poll(120)
    assert heart.last == 120
    with log.open("ab") as f:
        f.write(b"warning loop\n")
    heart.poll(500)
    assert heart.expired(500)
    with log.open("ab") as f:
        f.write(b"BATCH_DONE 4\nOVERNIGHT_COMPLETE 10\n")
    heart.poll(600)
    assert heart.complete and not heart.expired(600)


def test_pressure_budget_and_fallback():
    assert watch.fit(6, 23000) == 6
    assert watch.fit(6, 17000) == 4
    assert watch.fit(6, 10000) is None
    assert watch.fit(4, 23000) == 4


def test_explicit_two_field_recovery_keeps_one_of_each_layout(local, monkeypatch):
    args = watch.parse(["--out", str(local.out), "--num-envs", "2"])
    assert watch.fit(2, 13567) is None
    assert watch.fit(2, 13568) == 2
    assert watch.fit(4, 13568) is None
    counts = []
    def run(args, attempt, n):
        counts.append(n)
        return "stalled" if attempt == 1 else "complete"
    monkeypatch.setattr(watch, "run_attempt", run)
    assert watch.supervise(args) == 0
    assert counts == [2, 2]


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "available_commit_mib", lambda: 22000)
    monkeypatch.setattr(watch, "workers", lambda out: [])
    monkeypatch.setattr(watch.time, "sleep", lambda seconds: None)
    return watch.parse(["--out",str(tmp_path),"--num-envs","6"])


def test_shrink_preserve_history_and_stop_retrying_on_success(local, monkeypatch):
    attempts = []
    def run(args, attempt, n):
        attempts.append((attempt, n))
        return "stalled" if attempt == 1 else "complete"
    monkeypatch.setattr(watch, "run_attempt", run)
    (local.out/"worker_000.log").write_text("previous run")
    assert watch.supervise(local) == 0
    assert attempts == [(1, 6), (2, 4)]
    assert (local.out/"worker_000.log").read_text() == "previous run"
    assert json.loads((local.out/"watch.json").read_text())["status"] == "complete"


def test_crash_loop_budget_resets_only_on_checkpoint(local, monkeypatch):
    attempts = []
    def run(args, attempt, n):
        attempts.append(attempt)
        if attempt == 2:
            (args.out/"latest.pt").write_bytes(b"checkpoint")
        return "exit 1"
    monkeypatch.setattr(watch, "run_attempt", run)
    assert watch.supervise(local) != 0
    assert len(attempts) == watch.MAX_FAILURES + 2
    assert json.loads((local.out/"watch.json").read_text())["status"] == "attention"


def test_swap_only_repeatedly_stalled_training_seed(local):
    from scripts.rl.overnight import training_seed
    local.out.mkdir(exist_ok=True)
    for attempt, line in enumerate([
        "BATCH_START 0037_train match 37234 6\nBATCH_DONE {}",
        "BATCH_START 0037_candidate match 271330 4",
        "BATCH_START 0037_train match 37234 6",
        "BATCH_START 0037_train match 37234 4",
    ], 1):
        path = local.out / f"worker_{attempt:03d}.log"
        path.write_text("BATCH_START 0036_train match 37233 6\nBATCH_DONE {}\n"+line+"\n")
        watch.record_stalled_training(local.out, attempt)
        watch.record_stalled_training(local.out, attempt)
        seed = training_seed(local.out, "0037_train", 37234)
        assert seed == (37234 if attempt < 4 else 37234 + (1 << 24))
    assert training_seed(local.out, "0036_train", 37233) == 37233
    assert training_seed(local.out, "0038_train", 37235) == 37235
    assert training_seed(local.out, "0037_candidate", 271330) == 271330


@pytest.mark.parametrize("marker", ["STOP", "COMPLETE"])
def test_marker_is_terminal(local, marker, monkeypatch):
    (local.out/marker).touch()
    monkeypatch.setattr(watch, "run_attempt", lambda *args: pytest.fail("unwanted attempt"))
    assert watch.supervise(local) == 0


def test_orphan_or_own_wrapper_prevents_duplicate(local, monkeypatch):
    monkeypatch.setattr(watch, "workers", lambda out: [12345])
    monkeypatch.setattr(watch, "run_attempt", lambda *args: pytest.fail("duplicate"))
    assert watch.supervise(local) != 0
    assert "12345" in (local.out/"watch.json").read_text()


def test_stop_rechecked_before_retry(local, monkeypatch):
    calls = []
    def run(args, attempt, n):
        calls.append(attempt)
        (args.out/"STOP").touch()
        return "exit 1"
    monkeypatch.setattr(watch, "run_attempt", run)
    assert watch.supervise(local) == 0
    assert calls == [1]


def test_force_stop_scoped_to_matching_venv_and_actual_worker(local, monkeypatch):
    stopped = []

    class FakeProcess:
        def __init__(self, label, cmd, children=()):
            self.label, self.cmd, self.kids = label, cmd, children

        def cmdline(self):
            return self.cmd

        def children(self, recursive):
            return self.kids

        def is_running(self):
            return True

        def terminate(self):
            stopped.append(self.label)

    cmd = watch.command(local.out, 6, [])
    good = FakeProcess("worker", cmd)
    unrelated = FakeProcess("unrelated", watch.command(local.out/"different", 6, []))
    wrapper = FakeProcess("venv", cmd, [good, unrelated])
    monkeypatch.setattr(watch.psutil, "wait_procs", lambda processes, timeout: (processes, []))
    watch.stop_spawned(wrapper, local.out)
    assert stopped == ["worker", "venv"]
    with pytest.raises(RuntimeError):
        watch.stop_spawned(unrelated, local.out)
    assert len(stopped) == 2


def test_attempt_waits_for_marker_and_preserves_failure(local, monkeypatch):
    mark = False

    class FakePopen:
        pid = 452

        def __init__(self, command, **kwargs):
            assert watch.owns(command, local.out)
            if mark:
                kwargs["stdout"].write(b"OVERNIGHT_COMPLETE 12\n")
            else:
                kwargs["stderr"].write(b"truncated worker\n")

        def poll(self):
            return 0

    monkeypatch.setattr(watch.psutil, "Popen", FakePopen)
    assert watch.run_attempt(local, 1, 6) == "exit 0 without completion"
    mark = True
    assert watch.run_attempt(local, 2, 4) == "complete"
    assert (local.out/"worker_001.err").read_bytes() == b"truncated worker\n"


def test_raw_completion_marker_without_newline(tmp_path):
    log = tmp_path/"raw.log"
    log.write_bytes(b"OVERNIGHT_COMPLETE")
    heart = watch.Heartbeat(log, 0)
    heart.poll(12)
    assert heart.complete


PHYSICS_DUMP = (
    b'Timeout (0:00:35)!\r\nThread 0x101 (most recent call first):\r\n'
    b'  File "c:/physics_context.py", line 565 in _step\r\n'
    b'  File "c:/simulation_context.py", line 713 in step\r\n'
    b'  File "C:\\local\\rollers.py", line 284 in step_frame\r\n'
    b'  File "C:\\local\\vec_env.py", line 3044 in _action_frame\r\n'
    b'  File "C:\\local\\vec_env.py", line 3074 in step\r\n'
    b'  File "C:\\local\\overnight.py", line 525 in batch\r\n'
)
RENDER_DUMP = (PHYSICS_DUMP.replace(b'  File "c:/physics_context.py", line 565 in _step\r\n', b"")
               .replace(b"line 713", b"line 710").replace(b"line 284", b"line 281"))


def test_two_fresh_blocked_steps_shorten_mid_batch_wait_only(tmp_path):
    log, err = tmp_path/"worker_019.log", tmp_path/"worker_019.err"
    log.write_bytes(b"OVERNIGHT_TICK 720\n")
    err.write_bytes(PHYSICS_DUMP*2)
    beat = watch.Heartbeat(log, 0)
    beat.poll(7)
    assert not beat.expired(200)  # old evidence
    with err.open("ab") as f:
        f.write(PHYSICS_DUMP)
    assert not beat.expired(200)
    with err.open("ab") as f:
        f.write(PHYSICS_DUMP)
    assert not beat.expired(91)
    assert beat.expired(92)
    with log.open("ab") as f:
        f.write(b"OVERNIGHT_TICK 740\n")
    beat.poll(115)
    assert not beat.expired(240)
    with err.open("ab") as f:
        f.write(PHYSICS_DUMP*2)
    beat.saved(250)
    assert not beat.expired(400)
    assert beat.expired(610)


def test_rendered_frame_needs_three_identical_fresh_waits_and_longer_grace(tmp_path):
    log, err = tmp_path/"w.log", tmp_path/"w.err"
    log.write_bytes(b"OVERNIGHT_TICK 720\n")
    err.write_bytes(RENDER_DUMP)
    beat = watch.Heartbeat(log, 0)
    beat.poll(10)
    with err.open("ab") as stream:
        stream.write(RENDER_DUMP*2)
    assert not beat.expired(300)
    with err.open("ab") as stream:
        stream.write(RENDER_DUMP)
    assert not beat.expired(159)
    assert beat.expired(160)
    with log.open("ab") as stream:
        stream.write(b"OVERNIGHT_TICK 740\n")
    beat.poll(170)
    assert not beat.expired(360)


@pytest.mark.parametrize("line, evidence", [
    (b"BATCH_START 0043_train match 37240 2", PHYSICS_DUMP*2),
    (b"BATCH_DONE {}", PHYSICS_DUMP*2),
    (b"OVERNIGHT_TICK 20", PHYSICS_DUMP+PHYSICS_DUMP.replace(b"in batch",b"in reset")),
    (b"OVERNIGHT_TICK 20", PHYSICS_DUMP+PHYSICS_DUMP.replace(b"line 565",b"line 564")),
    (b"OVERNIGHT_TICK 20", PHYSICS_DUMP+PHYSICS_DUMP[:-15]),
    (b"OVERNIGHT_TICK 20", RENDER_DUMP*2+RENDER_DUMP.replace(b"in batch",b"in reset")),
    (b"OVERNIGHT_TICK 20", RENDER_DUMP*2+RENDER_DUMP.replace(b"line 710",b"line 711")),
    (b"OVERNIGHT_TICK 20", RENDER_DUMP*2+RENDER_DUMP.replace(b"0x101", b"0x202")),
    (b"OVERNIGHT_TICK 20", PHYSICS_DUMP+PHYSICS_DUMP.replace(b"0x101", b"0x202")),
    (b"OVERNIGHT_TICK 20", RENDER_DUMP.replace(
        b"first):\r\n", b'first):\r\n  File "camera.py", line 10 in read\r\n')*3),
    (b"OVERNIGHT_TICK 20", RENDER_DUMP*2+RENDER_DUMP[:-15]),
    (b"OVERNIGHT_TICK 20", RENDER_DUMP.replace(b"in step_frame",b"in render")*3),
    (b"OVERNIGHT_TICK 20", RENDER_DUMP*2+PHYSICS_DUMP),
    (b"BATCH_START 0043_train match 37240 2", RENDER_DUMP*3),
    (b"OVERNIGHT_TICK 20", PHYSICS_DUMP*2+b"Timeout (0:00:45)!\ncamera error\n"),
    (b"OVERNIGHT_TICK 20", b""),
])
def test_uncertain_stall_keeps_full_deadline(tmp_path, line, evidence):
    log, err = tmp_path/"w.log", tmp_path/"w.err"
    log.write_bytes(line+b"\n")
    err.touch()
    beat = watch.Heartbeat(log, 0)
    beat.poll(0)
    err.write_bytes(evidence)
    assert not beat.expired(359)
    assert beat.expired(360)


def test_confirmed_physics_wait_retries_same_seed_before_fallback(local, monkeypatch):
    clock = [0]
    stopped = []
    monkeypatch.setattr(watch.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(watch.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0]+seconds))

    class Worker:
        pid = 901

        def __init__(self, command, **kwargs):
            assert watch.owns(command, local.out)
            self.number = 1+len(stopped)
            stream = kwargs["stdout"]
            stream.write(b"BATCH_START 0043_train match 37240 2\n")
            if self.number == 1:
                stream.write(b"OVERNIGHT_TICK 720\n")
            else:
                stream.write(b"OVERNIGHT_COMPLETE\n")

        def poll(self):
            if self.number == 2:
                return 0
            if clock[0] in (35,70):
                with (local.out/"worker_001.err").open("ab") as f:
                    f.write(PHYSICS_DUMP)
            return None

    local.num_envs = 2
    monkeypatch.setattr(watch.psutil, "Popen", Worker)
    monkeypatch.setattr(watch, "stop_spawned", lambda child,out: stopped.append((clock[0],out)))
    assert watch.supervise(local) == 0
    assert stopped == [(85,local.out)]
    from scripts.rl.overnight import training_seed
    assert (local.out/"stalled_0043_train_37240_001.json").is_file()
    assert training_seed(local.out,"0043_train",37240) == 37240
