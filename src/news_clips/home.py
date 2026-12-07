"""Where things live: the data home (worker venv, model cache, scratch), config, tools."""
from __future__ import annotations

import os
import shutil
import subprocess
import tomllib
from importlib import resources
from pathlib import Path

CONF_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "news-clips"
GPU_LOCK = os.environ.get("NEWS_CLIPS_GPU_LOCK", "/tmp/morning-brief-gpu.lock")
GPU_MODEL = os.environ.get("NEWS_CLIPS_GPU_MODEL", "large-v3-turbo")
CPU_MODEL = os.environ.get("NEWS_CLIPS_CPU_MODEL", "small")
CPU_MODEL_EN = os.environ.get("NEWS_CLIPS_CPU_MODEL_EN", "small.en")


def home() -> Path:
    """NEWS_CLIPS_HOME, else what setup recorded, else /mnt/offload, else ~/.local/share.
    The worker venv (~2.5 GB) and model weights stay off the nearly full root disk."""
    if os.environ.get("NEWS_CLIPS_HOME"):
        return Path(os.environ["NEWS_CLIPS_HOME"])
    rec = CONF_DIR / "home"
    if rec.is_file() and rec.read_text().strip():
        return Path(rec.read_text().strip())
    if os.path.ismount("/mnt/offload"):
        return Path("/mnt/offload/news-clips")
    return Path.home() / ".local/share/news-clips"


def worker_python() -> Path:
    return home() / "venvs/whisper/bin/python"


def worker_env() -> dict[str, str]:
    env = dict(os.environ)
    h = home()
    env["HF_HOME"] = str(h / "hf")
    env["XDG_CACHE_HOME"] = str(h / "cache")
    # ctranslate2 dlopens libcublas.so.12 / libcudnn*.so.9 by soname; the pip wheels put them
    # here, and LD_LIBRARY_PATH must be set before the process starts for dlopen to see them.
    sp = list((h / "venvs/whisper/lib").glob("python3*/site-packages/nvidia"))
    if sp:
        libs = [str(sp[0] / d / "lib") for d in ("cublas", "cudnn")]
        env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    return env


def ytdlp() -> str | None:
    cand = os.environ.get("NEWS_CLIPS_YTDLP")
    if cand:
        return cand
    local = Path.home() / ".local/bin/yt-dlp"
    if local.exists():
        return str(local)
    return shutil.which("yt-dlp")


def ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def nvidia_present() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        return subprocess.run([smi, "-L"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def load_channels() -> list[dict]:
    """Default allowlist from the package, plus the user's additions, minus `disabled` ids."""
    data = tomllib.loads(resources.files("news_clips").joinpath("channels.toml").read_text())
    chans = list(data.get("channel", []))
    user = CONF_DIR / "channels.toml"
    if user.is_file():
        u = tomllib.loads(user.read_text())
        chans += u.get("channel", [])
        off = set(u.get("disabled", []))
        chans = [c for c in chans if c.get("id") not in off]
    return chans
