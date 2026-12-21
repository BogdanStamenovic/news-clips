"""Whisper worker session: GPU under the shared morning-brief lock, CPU fallback.

The GPU is shared with the daily brief (it needs it 06:45-07:30 CET), so CUDA is used only
while holding an exclusive flock on GPU_LOCK. If the lock stays busy for more than
`lock_wait` seconds, or there is no NVIDIA GPU, or the CUDA worker fails to start, the session
runs on CPU with a smaller model instead. NEWS_CLIPS_GPU_LOCK='' disables locking, for a
caller that already holds the lock (flock is per open file, so we would wait on ourselves).
"""
from __future__ import annotations

import fcntl
import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import IO

from . import _gpu_share
from .home import CPU_MODEL, CPU_MODEL_EN, GPU_LOCK, GPU_MODEL, nvidia_present, worker_env, worker_python

WORKER = Path(__file__).with_name("whisper_worker.py")


class TranscribeError(Exception):
    pass


class Session:
    def __init__(self, device: str = "auto", language: str | None = None, lock_wait: float = 60,
                 log: Callable[[str], None] = lambda m: None) -> None:
        self.want = device
        self.language = language
        self.lock_wait = lock_wait
        self.log = log
        self.proc: subprocess.Popen[str] | None = None
        self.lockf: IO[str] | None = None
        self.lease: _gpu_share.Lease | None = None
        self.device = ""
        self.model = ""

    def _take_lock(self) -> bool:
        if not GPU_LOCK:
            return True
        f = open(GPU_LOCK, "a")
        t0 = time.time()
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.lockf = f
                if time.time() - t0 > 1:
                    self.log(f"got the GPU lock after {time.time() - t0:.0f}s")
                return True
            except BlockingIOError:
                if time.time() - t0 > self.lock_wait:
                    f.close()
                    return False
                time.sleep(1)

    def _release_lock(self) -> None:
        if self.lockf:
            fcntl.flock(self.lockf, fcntl.LOCK_UN)
            self.lockf.close()
            self.lockf = None

    def _spawn(self, device: str, model: str) -> bool:
        py = worker_python()
        if not py.exists():
            raise TranscribeError(f"worker venv missing at {py}; run 'ownbox update news-clips'")
        self.proc = subprocess.Popen(
            [str(py), "-I", str(WORKER), "--model", model, "--device", device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=worker_env(), bufsize=1,
        )
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        try:
            ready = json.loads(line) if line else {}
        except json.JSONDecodeError:
            ready = {}
        if not ready.get("ready"):
            err = self.proc.stderr.read()[-400:] if self.proc.stderr else ""
            self.proc.kill()
            self.proc = None
            self.log(f"{device} worker failed to start: {err.strip().splitlines()[-1:] or line}")
            return False
        self.device, self.model = device, model
        self.log(f"whisper {model} on {device} (load {ready.get('load_s')}s)")
        return True

    def __enter__(self) -> Session:
        if self.want in ("auto", "cuda") and nvidia_present():
            if self._take_lock():
                # After the flock, so a session waiting on the lock reserves nothing.
                # The worker is our child, so its VRAM counts against this lease.
                # large-v3-turbo int8_float16 is ~1.6 GB of weights; gpu-share learns
                # the real peak. No room within lock_wait: CPU, like a busy lock.
                self.lease = _gpu_share.acquire("news-clips", mib=1800, cls="batch",
                                                wait_s=max(1, int(self.lock_wait)), cpu_ok=True)
                if self.lease.device == "cuda" and self._spawn("cuda", GPU_MODEL):
                    return self
                if self.lease.device == "cpu":
                    self.log(f"gpu-share: no GPU room ({self.lease.reason}); using CPU")
                self.lease.release()
                self.lease = None
                self._release_lock()
            else:
                self.log(f"GPU lock {GPU_LOCK} busy for over {self.lock_wait:.0f}s; using CPU")
        elif self.want == "auto":
            self.log("no NVIDIA GPU; using CPU")
        cpu_model = CPU_MODEL_EN if self.language == "en" else CPU_MODEL
        if not self._spawn("cpu", cpu_model):
            raise TranscribeError("whisper worker failed to start on CPU too")
        return self

    def transcribe(self, audio: Path) -> dict:
        if not self.proc or not self.proc.stdin or not self.proc.stdout:
            raise TranscribeError("session not started")
        self.proc.stdin.write(json.dumps({"audio": str(audio), "language": self.language}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise TranscribeError("whisper worker died")
        out = json.loads(line)
        if "error" in out:
            raise TranscribeError(out["error"])
        out["device"], out["model"] = self.device, self.model
        return out

    def __exit__(self, et: type[BaseException] | None, ev: BaseException | None,
                 tb: TracebackType | None) -> None:
        if self.proc:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None
        if self.lease:
            self.lease.release()
            self.lease = None
        self._release_lock()
