"""Does SharedFolderMap share the fits of one call among processes, once each, and survive what goes wrong in a night?

Real processes (subprocesses on one folder, as GPUs of several machines on a shared disk): every fit is computed exactly
once and every process returns the whole list in order; a second run computes nothing; a lock without heartbeat is taken
over and a live one is not; a fit that keeps failing makes every process raise instead of waiting; a folder of another
call, or of another GPU type, is refused; STOP stops."""
import json
import os
import subprocess
import sys
import textwrap
import time

import pytest
import torchmfbd
from torchmfbd import SharedFolderMap

FAST = dict(lease=2.0, heartbeat=0.2, poll=0.05, device="cpu")


def _square(x, y):
    return x * x + y


def test_one_process_is_map(tmp_path):
    m = SharedFolderMap(tmp_path / "f", **FAST)
    assert m(_square, range(7), range(7)) == list(map(_square, range(7), range(7)))
    assert [i["device"] for i in m.info] == ["cpu"] * 7


def test_resume_computes_nothing_again(tmp_path):
    calls = []

    def f(x):
        calls.append(x)
        return 10 * x

    assert SharedFolderMap(tmp_path / "f", **FAST)(f, range(5)) == [0, 10, 20, 30, 40]
    assert SharedFolderMap(tmp_path / "f", **FAST)(f, range(5)) == [0, 10, 20, 30, 40]
    assert calls == [0, 1, 2, 3, 4]


WORKER = textwrap.dedent("""
    import json, os, sys, time
    from torchmfbd import SharedFolderMap
    folder, mark, out = sys.argv[1], sys.argv[2], sys.argv[3]
    def fit(i):
        open(os.path.join(mark, f"{i}.{os.getpid()}"), "w").close()     # who computed what
        time.sleep(0.15)
        return [i, i * i]
    res = SharedFolderMap(folder, lease=2.0, heartbeat=0.2, poll=0.05, device="cpu")(fit, range(12))
    json.dump(res, open(out, "w"))
""")


def _workers(tmp_path, n):
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    mark = tmp_path / "mark"
    mark.mkdir(exist_ok=True)
    procs = [subprocess.Popen([sys.executable, str(script), str(tmp_path / "f"), str(mark), str(tmp_path / f"out{k}.json")],
                              env=os.environ.copy()) for k in range(n)]
    return procs, mark


def test_three_processes_share_the_fits_once_each(tmp_path):
    procs, mark = _workers(tmp_path, 3)
    assert [p.wait(timeout=120) for p in procs] == [0, 0, 0]
    done = sorted(os.listdir(mark))
    units = [int(f.split(".")[0]) for f in done]
    assert sorted(units) == list(range(12)), done                       # every fit once, none twice
    assert len({f.split(".")[1] for f in done}) > 1                     # and more than one process did some
    res = [json.load(open(tmp_path / f"out{k}.json")) for k in range(3)]
    assert res[0] == res[1] == res[2] == [[i, i * i] for i in range(12)]


def test_dead_lock_is_taken_over_and_live_one_is_not(tmp_path):
    folder = tmp_path / "f"
    m = SharedFolderMap(folder, **FAST)
    m._manifest(_square, [(0, 1), (1, 1)])
    dead = folder / "u00000.lock"
    dead.mkdir()
    (dead / "beat").touch()
    old = time.time() - 60
    os.utime(dead / "beat", (old, old))                                 # its process stopped beating a minute ago
    live = folder / "u00001.lock"
    live.mkdir()
    (live / "beat").touch()
    m2 = SharedFolderMap(folder, **dict(FAST, timeout=1.0))
    with pytest.raises(TimeoutError, match="1 of 2 fits missing"):
        m2(_square, [0, 1], [1, 1])                                     # takes over 0, waits for the live 1
    assert m2._load(0)[1] == 1 and m2._load(1) is None
    assert any(n.startswith("u00000.lock.stale.") for n in os.listdir(folder))


def test_hung_fit_is_taken_over_and_its_owner_leaves_the_new_lock(tmp_path):
    # A process that hangs keeps beating (its heartbeat is a thread): its fit is taken over once it has run for more
    # than stall times the median fit and 10 heartbeats; when it wakes up it must not remove its successor's lock
    folder = tmp_path / "f"
    m = SharedFolderMap(folder, **dict(FAST, timeout=20.0))
    m._manifest(_square, [(i, 0) for i in range(4)])
    hung = folder / "u00003.lock"
    hung.mkdir()
    (hung / "owner.json").write_text(json.dumps(dict(host="h", pid=1, token="old")))
    (hung / "beat").touch()                                             # beating now
    old = time.time() - 100
    os.utime(hung, (old, old))                                          # but running for 100 s
    assert m(_square, range(4), [0] * 4) == [0, 1, 4, 9]
    assert m.info[3]["pid"] == os.getpid()
    assert any(n.startswith("u00003.lock.stale.") for n in os.listdir(folder))
    lock = folder / "u00000.lock"
    lock.mkdir()
    (lock / "owner.json").write_text(json.dumps(dict(token="new")))
    m._token = "old"
    m._release(str(lock))                                              # the hung one finishing late
    assert lock.exists()


def test_a_failing_fit_makes_every_process_raise(tmp_path):
    calls = []

    def bad(x):
        calls.append(x)
        if x == 2:
            raise ValueError("no luck")
        return x

    with pytest.raises(RuntimeError, match="failed 2 times"):
        SharedFolderMap(tmp_path / "f", **FAST)(bad, range(4))
    assert calls.count(2) == 2                                          # retries=1: tried twice
    with pytest.raises(RuntimeError, match="no luck"):                  # a process joining later raises too
        SharedFolderMap(tmp_path / "f", **FAST)(bad, range(4))


def test_another_call_or_device_is_refused(tmp_path):
    SharedFolderMap(tmp_path / "f", **FAST)(_square, range(3), range(3))
    with pytest.raises(ValueError, match="another call"):
        SharedFolderMap(tmp_path / "f", **FAST)(_square, range(4), range(4))
    with pytest.raises(ValueError, match="Tesla V100S"):
        SharedFolderMap(tmp_path / "f", **dict(FAST, device="Tesla V100S"))(_square, range(3), range(3))
    assert SharedFolderMap(tmp_path / "f", **dict(FAST, device="Tesla V100S"), mixed_devices=True)(_square, range(3), range(3)) == [0, 2, 6]


def test_stop(tmp_path):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / "STOP").touch()
    with pytest.raises(RuntimeError, match="STOP"):
        SharedFolderMap(folder, **FAST)(_square, range(3), range(3))


def test_time_windows_through_the_shared_map(tmp_path):
    plan = torchmfbd.plan_time_windows([20.0] * 9)
    fit = lambda s0, n: [(s0, k) for k in range(n)]
    assert torchmfbd.assemble_time_windows(plan, fit, map=SharedFolderMap(tmp_path / "f", **FAST)) == \
        torchmfbd.assemble_time_windows(plan, fit)
