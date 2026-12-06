.. include:: ../code_name
.. _parallel:


Several GPUs and machines
=========================

The windows of a time series and the tiles of a large field are independent fits. ``torchmfbd.assemble_time_windows``
and ``torchmfbd.restore_series`` take the ``map`` that runs them: the built-in ``map`` runs them one after another, a
process pool runs them on the GPUs of one machine, and ``torchmfbd.SharedFolderMap`` shares them among the GPUs of
several machines through a folder they all see. It needs nothing but that shared disk: no server, no MPI, no ssh.

::

    import torchmfbd
    m = torchmfbd.SharedFolderMap('/shared/work/series_0509')
    res = torchmfbd.restore_series(frames, config, anchors, weights, map=m)

The same script is started once per GPU, on any machine that sees the folder::

    CUDA_VISIBLE_DEVICES=2 python my_series.py      # machine A, GPU 2
    CUDA_VISIBLE_DEVICES=3 python my_series.py      # machine A, GPU 3
    CUDA_VISIBLE_DEVICES=0 python my_series.py      # machine B, GPU 0

Each process takes the next fit nobody has taken (a lock made with ``os.mkdir``, atomic on a shared disk), computes it,
saves it in the folder and goes on; when none is left it waits for the fits of the others, and every process returns
the whole result in order, as ``map`` does. What is in the folder is not computed again: starting the script again
resumes a reduction that stopped half-way, and a process can join at any time.

* **A process that dies** leaves its lock, with a heartbeat touched every ``heartbeat`` seconds (30) while the fit runs.
  A lock whose heartbeat is older than ``lease`` seconds (600) is taken over by another process.
* **A fit that hangs** keeps its heartbeat alive. Once three fits are done, a lock held for longer than ``stall`` (4)
  times their median, and longer than ten heartbeats, is taken over as well; if the hung process wakes up, it finds the
  lock no longer its own and leaves it.
* **A fit that fails** is tried again ``retries`` times (1), by any process; after that every process raises with its
  traceback instead of waiting.
* **A file** ``STOP`` in the folder stops every process after its current fit.
* **One folder per call.** The folder records the function and the arguments of the call; a call with others is refused.
* **One GPU type per folder.** The same fit differs by a few per cent between GPU types (up to 9 % for one step between
  a T4 and a V100S), and a series or a mosaic made of both shows it. A process on another type than the folder's is
  refused unless ``mixed_devices=True``; ``info`` keeps the host, device and time of each fit.
* **One working folder for every process.** The KL basis is computed once and cached in ``basis/`` of the folder the
  script runs from, and read from there afterwards. Processes started from different folders may read different files:
  a basis cached on 2026-11-24 has its last mode at zero, which later versions compute, and a window fitted with it
  differs from the same window fitted with the new one by up to 0.015 of the object's mean. Start every process from the
  same folder on the shared disk.

The fits of a folder are bit for bit those of the same fits run one after another on the same GPU type: each window
depends only on its own frames and on the seed set before it.

Measured on a tile of 512 px of the CHROMIS series of 2026-05-09 (50 steps, 19 windows of 5 steps, 55 frames, Tesla T4,
2026-12-06): one window takes 330-345 s. Four processes on four GPUs restored the series in 1330 s, against about
6400 s on one, and the 50 steps came out bit for bit those of the same series run on one GPU. A process killed in the
middle of a window had its lock taken over 9 minutes later (``lease`` 300 s, then the end of another process's own
window: a process looks for work only between fits); a lock left held for two hours by a live
heartbeat was taken over as hung, and the four windows started again were bit for bit the first ones.
