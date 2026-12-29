"""Lightweight metrics and performance utility for the project.

- Collects process CPU% and RAM (RSS) with psutil.
- Collects GPU memory (if torch.cuda is available; uses PyTorch peaks).
- Writes one JSONL line per event with timings and resource usage.

Basic usage:

    from utils.perf import perf_enabled, ResourceMonitor, PerfLogger

    if perf_enabled():
        mon = ResourceMonitor().start()
    t0 = time.perf_counter()
    # ... work ...
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if perf_enabled():
        metrics = {"elapsed_ms": elapsed_ms, "steps": {...}, "counts": {...}}
        PerfLogger.log_event("live_iteration", metrics, extra={"mode": "LIVE"})
        mon.stop()
"""

from __future__ import annotations

import os
import json
import time
import threading
from pathlib import Path
from typing import Any, Dict, Optional
from config import constants as C

try:
    import psutil  # type: ignore
except Exception:  # psutil may not be installed yet
    psutil = None  # type: ignore


def perf_enabled() -> bool:
    """Return True if performance logging is enabled.

    Enabled by:
    - Env var `DP_PERF=1`
    - or the `PERF_LOG` constant in config.constants (if present and truthy)
    """
    if os.getenv("DP_PERF", "").strip() in ("1", "true", "True", "yes", "on"):
        return True
    return bool(C.PERF_LOG)


def _to_mb(x: float) -> float:
    return round(float(x) / (1024.0 * 1024.0), 3)


class ResourceMonitor:
    """Monitors process CPU/RAM usage and GPU memory (if available).

    - Samples in a thread every `interval_sec`.
    - Stores averages and peaks. GPU uses PyTorch's internal peaks with CUDA.
    """

    def __init__(self, interval_sec: float = 0.2, device: Optional[str] = None) -> None:
        self.interval = float(max(0.05, interval_sec))
        self.device = device
        self._thr: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._samples: list[dict[str, float]] = []
        self._start_t: float = 0.0
        self._end_t: float = 0.0
        self._proc = None
        try:
            if psutil is not None:
                self._proc = psutil.Process(os.getpid())
        except Exception:
            self._proc = None

    def _gpu_available(self) -> bool:
        try:
            import torch  # type: ignore
            if self.device is not None:
                return (str(self.device).startswith("cuda") and torch.cuda.is_available())
            return torch.cuda.is_available()
        except Exception:
            return False

    def _gpu_allocated(self) -> float:
        try:
            import torch  # type: ignore
            dev = torch.device(self.device) if self.device else torch.device("cuda")
            return float(torch.cuda.memory_allocated(dev))  # bytes
        except Exception:
            return 0.0

    def start(self) -> "ResourceMonitor":
        self._stop.clear()
        self._samples.clear()
        self._start_t = time.perf_counter()
        # Prime psutil's cpu_percent
        try:
            if self._proc is not None:
                self._proc.cpu_percent(interval=None)
        except Exception:
            pass
        # Reset the GPU memory peak if applicable
        try:
            if self._gpu_available():
                import torch  # type: ignore
                dev = torch.device(self.device) if self.device else torch.device("cuda")
                torch.cuda.reset_peak_memory_stats(dev)
        except Exception:
            pass

        def _loop():
            while not self._stop.is_set():
                sample: dict[str, float] = {}
                try:
                    if self._proc is not None and psutil is not None:
                        mi = self._proc.memory_info()
                        sample["rss_bytes"] = float(getattr(mi, "rss", 0.0))
                        sample["cpu_percent"] = float(self._proc.cpu_percent(interval=None))
                    else:
                        sample["rss_bytes"] = 0.0
                        sample["cpu_percent"] = 0.0
                except Exception:
                    sample["rss_bytes"] = 0.0
                    sample["cpu_percent"] = 0.0
                # Allocated GPU memory (approx. current value)
                try:
                    if self._gpu_available():
                        sample["gpu_alloc_bytes"] = self._gpu_allocated()
                except Exception:
                    pass

                self._samples.append(sample)
                # Active wait with check
                self._stop.wait(self.interval)

        self._thr = threading.Thread(target=_loop, name="ResourceMonitor", daemon=True)
        self._thr.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._end_t = time.perf_counter()
        thr = self._thr
        self._thr = None
        if thr is not None and thr.is_alive():
            try:
                thr.join(timeout=2.0)
            except Exception:
                pass

    def summary(self) -> dict:
        """Aggregate basic statistics of the collected samples."""
        n = max(1, len(self._samples))
        rss = [s.get("rss_bytes", 0.0) for s in self._samples]
        cpu = [s.get("cpu_percent", 0.0) for s in self._samples]
        gpu = [s.get("gpu_alloc_bytes", 0.0) for s in self._samples if "gpu_alloc_bytes" in s]

        try:
            gpu_peak = 0.0
            if self._gpu_available():
                import torch  # type: ignore
                dev = torch.device(self.device) if self.device else torch.device("cuda")
                gpu_peak = float(torch.cuda.max_memory_allocated(dev))
        except Exception:
            gpu_peak = 0.0

        return {
            "elapsed_sec": round(max(0.0, (self._end_t or time.perf_counter()) - (self._start_t or time.perf_counter())), 6),
            "samples": int(len(self._samples)),
            "cpu_percent_avg": round(sum(cpu) / n, 3),
            "cpu_percent_max": round(max(cpu) if cpu else 0.0, 3),
            "rss_mb_avg": _to_mb(sum(rss) / n),
            "rss_mb_max": _to_mb(max(rss) if rss else 0.0),
            "gpu_mb_avg": _to_mb(sum(gpu) / max(1, len(gpu))) if gpu else 0.0,
            "gpu_mb_max": _to_mb(max(gpu) if gpu else 0.0),
            "gpu_mb_peak": _to_mb(gpu_peak),
        }


class PerfLogger:
    """Thread-safe JSONL logger for performance events.

    Each line is a dict with:
      { ts, name, data: { ... }, extra: { ... } }
    """

    _lock = threading.Lock()
    _log_path: Optional[Path] = None

    @classmethod
    def _ensure_path(cls) -> Path:
        if cls._log_path is not None:
            return cls._log_path
        # Configurable directory (centralised in constants)
        base_dir = Path(C.PERF_DIR)
        base_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        cls._log_path = base_dir / f"perf_{ts}.jsonl"
        return cls._log_path

    @classmethod
    def log_event(cls, name: str, data: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> None:
        if not perf_enabled():
            return
        path = cls._ensure_path()
        row = {
            "ts": time.time(),
            "name": str(name),
            "data": data,
        }
        if extra:
            row["extra"] = extra
        line = json.dumps(row, ensure_ascii=False)
        with cls._lock:
            try:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                # Never let logging break the main flow
                pass
