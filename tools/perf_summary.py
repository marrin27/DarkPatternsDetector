"""
Pequeño sumario de logs de rendimiento (JSONL) generados por utils.perf.

Uso:
    python -m tools.perf_summary [ruta_jsonl]

Si no se especifica ruta, toma el archivo más reciente en build/perf_logs/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean


def latest_log(base: Path) -> Path | None:
    if not base.exists():
        return None
    cand = sorted(base.glob("perf_*.jsonl"))
    return cand[-1] if cand else None


def load_events(path: Path) -> list[dict]:
    evs: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                evs.append(json.loads(line))
            except Exception:
                pass
    return evs


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        p = Path(argv[1])
    else:
        p = latest_log(Path("build") / "perf_logs") or Path()
    if not p.exists():
        print("No se encontró archivo de log. Ejecuta con DP_PERF=1 la app.")
        return 1

    evs = load_events(p)
    if not evs:
        print("Log vacío.")
        return 1

    names = {}
    for e in evs:
        names.setdefault(e.get("name", ""), []).append(e)

    print(f"Resumen de {p}")
    for name, lst in names.items():
        elapsed = [e.get("data", {}).get("elapsed_ms", 0.0) for e in lst]
        n = len(elapsed)
        avg = mean(elapsed) if elapsed else 0.0
        mx = max(elapsed) if elapsed else 0.0
        mn = min(elapsed) if elapsed else 0.0
        print(f"- {name}: n={n}  avg={avg:.2f} ms  min={mn:.2f} ms  max={mx:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

