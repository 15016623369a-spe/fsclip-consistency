"""Logging, reproducibility, device and resource helpers."""
from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata as _metadata
import json
import logging
import os
import platform
import random
try:
    import resource
except ImportError:  # Windows has no resource module
    resource = None
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from typing import Any, Dict

import numpy as np


def now_str() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def setup_logger(log_path: str | None, name: str = "fsclip") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(pref: str = "auto"):
    import torch

    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def git_commit() -> str:
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                               capture_output=True, text=True, timeout=5)
        h = out.stdout.strip() or "unknown"
        return h + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def env_info(device) -> dict:
    import torch

    info = {
        "time": _dt.datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": str(device),
        "git_commit": git_commit(),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def peak_rss_mb() -> float | None:
    if resource is None:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes
    return r / 1024 / 1024 if sys.platform == "darwin" else r / 1024


def reset_peak_memory(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def device_memory_mb(device) -> float | None:
    """Peak allocated memory for CUDA; driver-allocated memory for MPS (best effort)."""
    import torch

    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1024 ** 2
    if device.type == "mps":
        try:
            return torch.mps.driver_allocated_memory() / 1024 ** 2
        except Exception:
            return None
    return None


@contextmanager
def timer():
    t = {"start": time.perf_counter()}
    yield t
    t["seconds"] = time.perf_counter() - t["start"]


def save_json(obj, path: str) -> None:
    atomic_write_json(obj, path)


def atomic_write_text(text: str, path: str) -> None:
    """Write UTF-8 text via a temporary file in the target directory and atomically replace."""
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def atomic_write_json(obj: Any, path: str) -> None:
    """Serialize JSON and atomically replace ``path``."""
    atomic_write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", path)


def atomic_torch_save(obj: Any, path: str) -> None:
    """Save a PyTorch object to a temp file in the target directory and atomically replace."""
    import torch

    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".pt", dir=parent)
    os.close(fd)
    try:
        torch.save(obj, tmp_path)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def config_fingerprint(config: Dict[str, Any]) -> str:
    """Deterministic SHA-256 hex digest of a JSON-serializable configuration mapping."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def clip_package_commit() -> str:
    """Return installed OpenAI CLIP VCS commit ID if available via PEP 610 metadata."""
    try:
        dist = _metadata.distribution("clip")
        direct_url = dist.read_text("direct_url.json")
        if direct_url:
            info = json.loads(direct_url)
            commit = info.get("vcs_info", {}).get("commit_id")
            if commit:
                return str(commit)
        return f"version:{dist.version}"
    except Exception:
        return "unknown"


def system_memory_gb() -> Dict[str, float | None]:
    """Best-effort total and available system memory in GiB."""
    total_gb: float | None = None
    avail_gb: float | None = None
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3)
            if out.returncode == 0 and out.stdout.strip().isdigit():
                total_gb = round(int(out.stdout.strip()) / (1024 ** 3), 2)
            vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=3)
            if vm.returncode == 0:
                page_size = 4096
                pages = {}
                for line in vm.stdout.splitlines():
                    if "page size of" in line:
                        parts = line.split("page size of")[1].split("bytes")[0].strip()
                        if parts.isdigit():
                            page_size = int(parts)
                    elif ":" in line:
                        k, v = line.split(":", 1)
                        val = v.strip().rstrip(".")
                        if val.isdigit():
                            pages[k.strip()] = int(val)
                free_pages = pages.get("Pages free", 0) + pages.get("Pages inactive", 0) + pages.get("Pages speculative", 0)
                if free_pages > 0:
                    avail_gb = round(free_pages * page_size / (1024 ** 3), 2)
        elif os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as f:
                mem = {}
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        parts = v.strip().split()
                        if parts and parts[0].isdigit():
                            mem[k] = int(parts[0])
            if "MemTotal" in mem:
                total_gb = round(mem["MemTotal"] / (1024 ** 2), 2)
            if "MemAvailable" in mem:
                avail_gb = round(mem["MemAvailable"] / (1024 ** 2), 2)
    except Exception:
        pass
    return {"total_gb": total_gb, "available_gb": avail_gb}


def backbone_identity(backbone: str, clip_model=None, download_root: str | None = None) -> Dict[str, Any]:
    """Identify backbone weight source, local file SHA-256 if available, and parameter digest."""
    info: Dict[str, Any] = {"backbone": backbone, "weight_source": "unknown", "weight_sha256": None}
    if os.path.isfile(backbone):
        info["weight_source"] = os.path.realpath(backbone)
        info["weight_sha256"] = sha256_file(backbone)
    else:
        cache_root = download_root or os.path.expanduser("~/.cache/clip")
        cand = os.path.join(cache_root, backbone.replace("/", "-") + ".pt")
        if os.path.isfile(cand):
            info["weight_source"] = os.path.realpath(cand)
            info["weight_sha256"] = sha256_file(cand)
        else:
            info["weight_source"] = f"in_memory_or_named:{backbone}"
    if clip_model is not None:
        h = hashlib.sha256()
        for name, param in list(clip_model.named_parameters())[:4]:
            h.update(name.encode("utf-8"))
            h.update(param.detach().cpu().float().numpy().tobytes()[:4096])
        info["param_digest"] = h.hexdigest()[:16]
    return info


def full_environment_info(device, backbone_info: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Collect full reproducible environment metadata for V2 experiments."""
    import scipy
    import torch
    import torchvision

    info = env_info(device)
    info.update({
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "clip_commit": clip_package_commit(),
        "memory": system_memory_gb(),
    })
    if backbone_info is not None:
        info["backbone_identity"] = backbone_info
    return info
