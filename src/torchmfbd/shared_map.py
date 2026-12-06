"""Share the fits of a long reduction among several GPUs and machines, through a folder they all see.

The windows of a time series (assemble_time_windows, restore_series) and the tiles of a large field are independent fits.
SharedFolderMap is a `map` for them that needs nothing but a disk shared by the machines (no server, no MPI, no ssh): the
same script is started once per GPU, on any machine that sees the folder,

    CUDA_VISIBLE_DEVICES=2 python my_series.py        # on one machine, and on each GPU of each machine
    CUDA_VISIBLE_DEVICES=0 python my_series.py        # on another one

and each process takes the next fit nobody has taken (os.mkdir of a lock, atomic on a shared disk), computes it, saves it
(written to a temporary name and renamed) and goes on; when none is left it waits for the others' and returns the whole
list, in order, as map does. Every process returns the same result. A fit already saved is not computed again, so a
reduction stopped half-way resumes where it was by starting the script again.

A process that dies leaves its lock: the lock carries a heartbeat, touched every `heartbeat` seconds while the fit runs,
and a lock whose heartbeat is older than `lease` seconds is taken over. A process that hangs without dying (a GPU or a
disk that stalls) keeps beating, since the heartbeat runs in its own thread: a fit running for more than `stall` times
the median of the fits already done is taken over as well. If the hung process wakes up and finishes, it writes the same
result again, which harms nothing. A fit that fails is tried again `retries` times; after that every process raises
instead of waiting. A file STOP in the folder stops every process after its current fit.

Resuming and assembling need nothing else: every fit is saved when it ends (written to a temporary name and renamed, so a
file is whole or absent), the same command started again computes only what is missing, and every process, also one
started after the last fit, reads all of them and returns the whole result.

The same fit differs by a few per cent between GPU types (up to 9 % for one step between a T4 and a V100S, 2026-11-21),
and a series or a mosaic made of fits from two types shows it. By default every fit of a folder is made on the GPU type
of the process that created it, and a process on another type refuses to join; mixed_devices=True lets it, and the
device of each fit is kept in `info`.

The CHROMIS 2026-05-09 series was restored with queues of this kind written in scripts before they went into the library:
the GPUs of two machines on one queue of tiles, and four T4 on the 25 tiles of the anchored series. There a process killed
by the GPU's memory left its lock for good; here the heartbeat frees it.
"""
import hashlib
import json
import logging
import os
import pickle
import shutil
import socket
import threading
import time
import traceback
import uuid

__all__ = ['SharedFolderMap']


def _logger():
    log = logging.getLogger("shared_map")
    if not log.handlers:
        log.setLevel(logging.INFO)
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(message)s'))
        log.addHandler(ch)
    return log


def _device_name():
    """The GPU type of this process (torch.cuda.get_device_name), or 'cpu'."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(torch.cuda.current_device())
    except Exception:
        pass
    return "cpu"


def _atomic_write(path, data):
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class SharedFolderMap:
    """
    A map whose calls are shared by every process that runs it on the same folder.

    Parameters
    ----------
    folder : str
        A folder on a disk every machine sees; one folder per map (per series, per set of tiles). Created if needed.
    lease : float
        Seconds without heartbeat after which the lock of a fit is taken over (its process is taken for dead). Longer
        than any stall of the disk; it costs at most that much time when a process dies.
    stall : float, optional
        A fit running for more than `stall` times the median time of the fits done (once 3 are done), and for more
        than 10 heartbeats, is taken over even though it beats: its process hangs. None leaves hung fits to the user
        (STOP, or kill the process).
    heartbeat : float
        Seconds between two touches of the heartbeat of a running fit.
    poll : float
        Seconds between two looks at the folder while waiting for the fits of other processes.
    retries : int
        How many times a fit that raised is tried again (by any process) before every process gives up.
    mixed_devices : bool
        Let processes on different GPU types share the folder (by default they must all be of the type of the first).
    timeout : float, optional
        Seconds after which the call raises TimeoutError if fits are still missing.
    device : str, optional
        Name of the device of this process; by default the CUDA device name, or 'cpu'.

    Attributes
    ----------
    info : list of dict
        After a call, for each fit: host, pid, device, seconds, attempt of the process that computed it.

    Examples
    --------
    >>> m = torchmfbd.SharedFolderMap('/shared/work/series_0509')
    >>> steps = torchmfbd.assemble_time_windows(plan, fit_window, map=m)
    """

    def __init__(self, folder, lease=600.0, heartbeat=30.0, poll=5.0, retries=1, mixed_devices=False, timeout=None,
                 device=None, stall=4.0):
        if heartbeat >= lease:
            raise ValueError(f"heartbeat ({heartbeat} s) must be shorter than lease ({lease} s)")
        self.folder = os.path.abspath(folder)
        self.lease, self.heartbeat, self.poll = float(lease), float(heartbeat), float(poll)
        self.retries, self.mixed_devices, self.timeout = int(retries), bool(mixed_devices), timeout
        self.stall = stall
        self.device = device if device is not None else _device_name()
        self.host, self.pid = socket.gethostname(), os.getpid()
        self.info = []
        self.log = _logger()

    # ---- paths
    def _p(self, *name):
        return os.path.join(self.folder, *name)

    def _unit(self, i):
        return f"u{i:05d}"

    # ---- the description of the map, written once by the first process
    def _manifest(self, fn, args):
        keys = [hashlib.sha1(pickle.dumps(a, protocol=4)).hexdigest() for a in args]
        name = getattr(fn, "__qualname__", repr(fn))
        mine = dict(function=name, n=len(args), keys=keys, device=self.device)
        os.makedirs(self.folder, exist_ok=True)
        path = self._p("manifest.json")
        try:
            os.mkdir(self._p("manifest.lock"))
            _atomic_write(path, json.dumps(dict(mine, created_by=f"{self.host}:{self.pid}", created=time.time())).encode())
        except FileExistsError:
            t0 = time.time()
            while not os.path.exists(path):                  # the creator is writing it
                if time.time() - t0 > max(self.lease, 60.0):
                    raise RuntimeError(f"{self.folder}: manifest.lock exists but no manifest.json; remove the lock if no process is starting")
                time.sleep(min(self.poll, 1.0))
        theirs = json.loads(open(path).read())
        if theirs["function"] != name or theirs["n"] != len(args) or theirs["keys"] != keys:
            raise ValueError(f"{self.folder} holds the fits of another call ({theirs['function']}, {theirs['n']} fits): use a new "
                             "folder for each series, or remove this one to start again")
        if theirs["device"] != self.device and not self.mixed_devices:
            raise ValueError(f"{self.folder} is computed on {theirs['device']}, this process runs on {self.device}: the same fit "
                             "differs by a few per cent between GPU types. Pass mixed_devices=True to mix them anyway")

    # ---- time as the shared disk sees it (the clocks of the machines may differ)
    def _disk_now(self):
        probe = self._p(f".clock.{self.host}.{self.pid}")
        with open(probe, "w"):
            pass
        return os.path.getmtime(probe)

    def _stale(self, lock, now):
        """Why the lock is to be taken over ('dead', 'hung'), or None."""
        try:
            beat = os.path.getmtime(os.path.join(lock, "beat"))
        except FileNotFoundError:
            beat = None                                    # just created: its owner has not written the heartbeat yet
        try:
            claimed = os.path.getmtime(lock)              # the directory's time: when its files were made, by the disk's clock
        except FileNotFoundError:
            return None
        if now - (beat if beat is not None else claimed) > self.lease:
            return "dead"
        done = [i["seconds"] for i in self.info if i is not None]
        if self.stall is not None and len(done) >= 3:
            limit = max(self.stall * sorted(done)[len(done) // 2], 10 * self.heartbeat)
            if now - claimed > limit:
                return "hung"
        return None

    def _owner(self, lock):
        try:
            return json.loads(open(os.path.join(lock, "owner.json")).read())
        except (FileNotFoundError, ValueError):
            return {}

    def _claim(self, i, now):
        lock = self._p(self._unit(i) + ".lock")
        try:
            os.mkdir(lock)
        except FileExistsError:
            why = self._stale(lock, now)
            if why is None:
                return None
            old = self._owner(lock)
            aside = f"{lock}.stale.{self.host}.{self.pid}.{int(time.time())}"
            try:
                os.rename(lock, aside)                       # only one of the processes that saw it stale succeeds
            except OSError:
                return None
            if why == "dead":
                self.log.info(f"{self._unit(i)}: lock of {old.get('host', '?')}:{old.get('pid', '?')} without heartbeat for over "
                              f"{self.lease:.0f} s, taken over")
            else:
                self.log.info(f"{self._unit(i)}: {old.get('host', '?')}:{old.get('pid', '?')} has run it for over {self.stall:g} "
                              f"times the median fit, taken over")
            try:
                os.mkdir(lock)
            except FileExistsError:
                return None
        if os.path.exists(self._p(self._unit(i) + ".pkl")):  # finished between our look and the mkdir
            shutil.rmtree(lock, ignore_errors=True)
            return None
        token = uuid.uuid4().hex
        _atomic_write(os.path.join(lock, "owner.json"), json.dumps(dict(host=self.host, pid=self.pid, device=self.device,
                                                                         start=time.time(), token=token)).encode())
        open(os.path.join(lock, "beat"), "w").close()
        self._token = token
        return lock

    def _release(self, lock):
        """Remove the lock if it is still ours (a hung process taken over must not remove its successor's)."""
        if self._owner(lock).get("token") == self._token:
            shutil.rmtree(lock, ignore_errors=True)

    def _beat(self, lock, stop):
        while not stop.wait(self.heartbeat):
            try:
                os.utime(os.path.join(lock, "beat"))
            except OSError:
                pass

    def _attempts(self, i):
        return len([f for f in os.listdir(self.folder) if f.startswith(self._unit(i) + ".err.")])

    def _run(self, i, fn, a, lock):
        attempt = self._attempts(i) + 1
        stop = threading.Event()
        th = threading.Thread(target=self._beat, args=(lock, stop), daemon=True)
        th.start()
        t0 = time.time()
        self.log.info(f"{self._unit(i)}: started on {self.host} ({self.device}), attempt {attempt}")
        try:
            r = fn(*a)
        except Exception:
            stop.set(); th.join()
            tb = traceback.format_exc()
            _atomic_write(self._p(f"{self._unit(i)}.err.{attempt}.{self.host}.{self.pid}"), tb.encode())
            if attempt > self.retries:
                _atomic_write(self._p(self._unit(i) + ".failed"), tb.encode())
            self._release(lock)
            self.log.info(f"{self._unit(i)}: failed on {self.host}, attempt {attempt}:\n{tb}")
            return
        stop.set(); th.join()
        meta = dict(host=self.host, pid=self.pid, device=self.device, seconds=time.time() - t0, attempt=attempt)
        _atomic_write(self._p(self._unit(i) + ".pkl"), pickle.dumps((meta, r), protocol=4))
        self._release(lock)
        self.log.info(f"{self._unit(i)}: done on {self.host} in {meta['seconds']:.0f} s")

    def _load(self, i):
        try:
            with open(self._p(self._unit(i) + ".pkl"), "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            return None

    def __call__(self, fn, *iterables):
        args = list(zip(*iterables))
        n = len(args)
        self._manifest(fn, args)
        out, have, self.info = [None] * n, [False] * n, [None] * n
        t0 = time.time()
        try:
            return self._loop(fn, args, out, have, t0)
        finally:
            try:
                os.remove(self._p(f".clock.{self.host}.{self.pid}"))
            except OSError:
                pass

    def _loop(self, fn, args, out, have, t0):
        n = len(args)
        while True:
            now = self._disk_now()
            busy = False
            for i in range(n):
                if have[i]:
                    continue
                r = self._load(i)
                if r is not None:
                    self.info[i], out[i] = r
                    have[i] = True
                    continue
                if os.path.exists(self._p(self._unit(i) + ".failed")):
                    raise RuntimeError(f"{self._unit(i)} of {self.folder} failed {self.retries + 1} times:\n"
                                       + open(self._p(self._unit(i) + ".failed")).read())
                if os.path.exists(self._p("STOP")):
                    raise RuntimeError(f"STOP in {self.folder}: {sum(have)} of {n} fits done here; remove STOP and start again to go on")
                lock = self._claim(i, now)
                if lock is not None:
                    self._run(i, fn, args[i], lock)
                    busy = True
                    break                                    # look at the folder again from the first fit
            if all(have):
                return out
            if not busy:
                if self.timeout is not None and time.time() - t0 > self.timeout:
                    raise TimeoutError(f"{self.folder}: {n - sum(have)} of {n} fits missing after {self.timeout} s")
                time.sleep(self.poll)
