"""Low-overhead 60-second resource monitor for the unified v2 run."""
from __future__ import annotations

import argparse, csv, json, subprocess, time
from datetime import datetime
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

ROOT = Path(__file__).resolve().parents[1]


def gpu() -> dict:
    try:
        text = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                                        "--format=csv,noheader,nounits"], text=True, timeout=10).splitlines()[0]
        util, used, total, temperature = [x.strip() for x in text.split(",")]
        return {"gpu_util_pct": util, "gpu_mem_used_mib": used, "gpu_mem_total_mib": total, "gpu_temp_c": temperature}
    except Exception as error:
        return {"gpu_error": repr(error)}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--interval-seconds", type=int, default=60); p.add_argument("--once", action="store_true")
    args = p.parse_args(); root = ROOT / "results" / "final_unified_40_160_v2"; output = root / "logs" / "resource_monitor.csv"; output.parent.mkdir(exist_ok=True)
    while True:
        state = {}
        for name in ("run_state.json", "heartbeat.json"):
            try: state[name[:-5]] = json.loads((root / name).read_text(encoding="utf-8"))
            except FileNotFoundError: pass
        memory = psutil.virtual_memory() if psutil else None
        row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "cpu_pct": psutil.cpu_percent() if psutil else "unavailable",
               "ram_used_gib": round(memory.used / 2**30, 2) if memory else "unavailable", "ram_pct": memory.percent if memory else "unavailable",
               "phase": state.get("heartbeat", {}).get("phase", state.get("run_state", {}).get("phase")),
               "model": state.get("heartbeat", {}).get("model", state.get("run_state", {}).get("model")),
               "epoch": state.get("heartbeat", {}).get("epoch")}
        row.update(gpu())
        exists = output.exists()
        with output.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys());
            if not exists: writer.writeheader()
            writer.writerow(row)
        if args.once or state.get("run_state", {}).get("status") == "main_physics_complete": return
        time.sleep(args.interval_seconds)


if __name__ == "__main__": main()
