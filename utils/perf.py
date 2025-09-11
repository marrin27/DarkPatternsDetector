"""
Ligero utilitario de métricas y rendimiento para el proyecto.

- Recolecta CPU% y RAM (RSS) del proceso con psutil.
- Recolecta memoria GPU (si torch.cuda está disponible; usa picos de PyTorch).
- Facilita volcado JSONL por evento con medidas de tiempo y consumo.

Uso básico:

    from utils.perf import perf_enabled, ResourceMonitor, PerfLogger

    if perf_enabled():
        mon = ResourceMonitor().start()
    t0 = time.perf_counter()
    # ... trabajo ...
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

try:
    import psutil  # type: ignore
except Exception:  # psutil puede no estar instalado aún
    psutil = None  # type: ignore


def perf_enabled() -> bool:
    """Devuelve True si está activado el logging de rendimiento.

    Activación por:
    - Env var `DP_PERF=1`
    - o constante `PERF_LOG` en config.constants (si existe y es truthy)
    """
    if os.getenv("DP_PERF", "").strip() in ("1", "true", "True", "yes", "on"):
        return True
    try:
        from config import constants as C  # import local y perezoso
        return bool(getattr(C, "PERF_LOG", False))
    except Exception:
        return False


def _to_mb(x: float) -> float:
    return round(float(x) / (1024.0 * 1024.0), 3)


class ResourceMonitor:
    """Monitoriza consumo de CPU/RAM del proceso y memoria GPU (si disponible).

    - Muestrea en un hilo cada `interval_sec`.
    - Guarda medias y picos. Para GPU usa picos internos de PyTorch si hay CUDA.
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
        # Priming de cpu_percent para psutil
        try:
            if self._proc is not None:
                self._proc.cpu_percent(interval=None)
        except Exception:
            pass
        # Reiniciar pico de memoria GPU si procede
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
                # GPU memoria asignada (aprox actual)
                try:
                    if self._gpu_available():
                        sample["gpu_alloc_bytes"] = self._gpu_allocated()
                except Exception:
                    pass

                self._samples.append(sample)
                # Espera activa con chequeo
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
        """Agrega estadísticas básicas de las muestras recogidas."""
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
    """Logger JSONL thread-safe para eventos de rendimiento.

    Cada línea es un dict con:
      { ts, name, data: { ... }, extra: { ... } }
    """

    _lock = threading.Lock()
    _log_path: Optional[Path] = None

    @classmethod
    def _ensure_path(cls) -> Path:
        if cls._log_path is not None:
            return cls._log_path
        # Directorio configurable
        base = None
        try:
            from config import constants as C  # type: ignore
            base = getattr(C, "PERF_DIR", None)
        except Exception:
            base = None
        base_dir = Path(base) if base else Path("build") / "perf_logs"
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
                # Evitar que el logging rompa el flujo principal
                pass

