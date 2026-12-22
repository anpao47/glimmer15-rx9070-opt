#!/usr/bin/env python3
"""BAKI RX 9070 (card1 / 0000:03:00.0) telemetry reader and safety guard."""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from typing import Optional

GPU_SYSFS = "/sys/class/drm/card1/device"
PCI_ADDR = "0000:03:00.0"
MIN_FREE_VRAM_MIB = 512.0
IDLE_MAX_USED_VRAM_MIB = 200.0
SOFT_ABORT_TEMP_C = 98.0
HARD_KILL_TEMP_C = 101.0


def _read_int(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except OSError:
        return None
    except ValueError:
        return None


def _read_str(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def _find_hwmon_inputs() -> tuple[Optional[str], Optional[str]]:
    junction_path = None
    power_path = None
    for label_path in glob.glob(os.path.join(GPU_SYSFS, "hwmon", "hwmon*", "temp*_label")):
        label = (_read_str(label_path) or "").lower()
        if label == "junction":
            junction_path = label_path[:-len("_label")] + "_input"
            break
    for p in glob.glob(os.path.join(GPU_SYSFS, "hwmon", "hwmon*", "power1_average")):
        power_path = p
        break
    return junction_path, power_path


_JUNCTION_PATH, _POWER_PATH = _find_hwmon_inputs()


def read_meminfo() -> dict[str, float]:
    vals: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                vals[parts[0][:-1]] = int(parts[1])
    mem_total = vals.get("MemTotal", 0) / 1024.0
    mem_avail = vals.get("MemAvailable", 0) / 1024.0
    swap_total = vals.get("SwapTotal", 0) / 1024.0
    swap_free = vals.get("SwapFree", 0) / 1024.0
    return {
        "ram_total_mib": round(mem_total, 2),
        "ram_avail_mib": round(mem_avail, 2),
        "ram_used_mib": round(mem_total - mem_avail, 2),
        "swap_used_mib": round(swap_total - swap_free, 2),
    }


def read_proc_rss_mib(pid: int) -> Optional[float]:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        return None
    return None


@dataclass
class Snapshot:
    ts: float
    runtime_status: str
    vram_total_mib: float
    vram_used_mib: float
    vram_free_mib: float
    gtt_used_mib: float
    junction_c: Optional[float]
    power_w: Optional[float]
    ram_avail_mib: float
    swap_used_mib: float
    proc_rss_mib: Optional[float] = None


def snapshot(pid: Optional[int] = None) -> Snapshot:
    global _JUNCTION_PATH, _POWER_PATH
    if _JUNCTION_PATH is None:
        _JUNCTION_PATH, _POWER_PATH = _find_hwmon_inputs()
    vram_total = (_read_int(os.path.join(GPU_SYSFS, "mem_info_vram_total")) or 0) / (1024 * 1024)
    vram_used = (_read_int(os.path.join(GPU_SYSFS, "mem_info_vram_used")) or 0) / (1024 * 1024)
    gtt_used = (_read_int(os.path.join(GPU_SYSFS, "mem_info_gtt_used")) or 0) / (1024 * 1024)
    rt = _read_str(os.path.join(GPU_SYSFS, "power", "runtime_status")) or "unknown"
    j_raw = _read_int(_JUNCTION_PATH) if _JUNCTION_PATH else None
    p_raw = _read_int(_POWER_PATH) if _POWER_PATH else None
    mem = read_meminfo()
    return Snapshot(
        ts=round(time.time(), 3),
        runtime_status=rt,
        vram_total_mib=round(vram_total, 2),
        vram_used_mib=round(vram_used, 2),
        vram_free_mib=round(vram_total - vram_used, 2),
        gtt_used_mib=round(gtt_used, 2),
        junction_c=round(j_raw / 1000.0, 2) if j_raw is not None else None,
        power_w=round(p_raw / 1e6, 2) if p_raw is not None else None,
        ram_avail_mib=mem["ram_avail_mib"],
        swap_used_mib=mem["swap_used_mib"],
        proc_rss_mib=read_proc_rss_mib(pid) if pid else None,
    )


def check_idle_preflight() -> Snapshot:
    out = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True)
    if out.returncode == 0 and out.stdout.strip():
        raise RuntimeError(f"STOP: existing llama-server process(es): {out.stdout.strip()}")
    s = snapshot()
    if s.vram_total_mib < 15000.0:
        raise RuntimeError(f"STOP: unexpected VRAM total {s.vram_total_mib} MiB on {GPU_SYSFS}")
    if s.vram_used_mib > IDLE_MAX_USED_VRAM_MIB:
        raise RuntimeError(f"STOP: GPU not idle (used {s.vram_used_mib} MiB > {IDLE_MAX_USED_VRAM_MIB} MiB)")
    return s


class GuardMonitor:
    """Background monitor enforcing thermal & VRAM reserve limits while sampling."""

    def __init__(self, pid: Optional[int] = None, interval_s: float = 0.5, on_abort=None):
        self.pid = pid
        self.interval_s = interval_s
        self.on_abort = on_abort
        self.samples: list[Snapshot] = []
        self.abort_reason: Optional[str] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "GuardMonitor":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            s = snapshot(self.pid)
            self.samples.append(s)
            if s.vram_free_mib < MIN_FREE_VRAM_MIB:
                self.abort_reason = f"VRAM reserve guard: free={s.vram_free_mib:.1f} MiB < {MIN_FREE_VRAM_MIB}"
            elif s.junction_c is not None and s.junction_c >= SOFT_ABORT_TEMP_C:
                self.abort_reason = f"Thermal guard: junction={s.junction_c:.1f} C >= {SOFT_ABORT_TEMP_C}"
            if self.abort_reason:
                if self.on_abort:
                    try:
                        self.on_abort(self.abort_reason)
                    except Exception:
                        pass
                break
            self._stop.wait(self.interval_s)

    def summary(self) -> dict:
        if not self.samples:
            return {"n_samples": 0, "abort_reason": self.abort_reason}
        temps = [s.junction_c for s in self.samples if s.junction_c is not None]
        powers = [s.power_w for s in self.samples if s.power_w is not None]
        rss = [s.proc_rss_mib for s in self.samples if s.proc_rss_mib is not None]
        swaps = [s.swap_used_mib for s in self.samples]
        return {
            "n_samples": len(self.samples),
            "abort_reason": self.abort_reason,
            "vram_used_max_mib": max(s.vram_used_mib for s in self.samples),
            "vram_free_min_mib": min(s.vram_free_mib for s in self.samples),
            "gtt_used_max_mib": max(s.gtt_used_mib for s in self.samples),
            "ram_avail_min_mib": min(s.ram_avail_mib for s in self.samples),
            "swap_used_min_mib": min(swaps),
            "swap_used_max_mib": max(swaps),
            "swap_delta_mib": round(max(swaps) - swaps[0], 2),
            "proc_rss_max_mib": max(rss) if rss else None,
            "junction_max_c": max(temps) if temps else None,
            "power_mean_w": round(sum(powers) / len(powers), 2) if powers else None,
            "power_max_w": max(powers) if powers else None,
            "last_runtime_status": self.samples[-1].runtime_status,
        }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "preflight":
        s = check_idle_preflight()
        print(json.dumps(asdict(s), indent=2))
    else:
        print(json.dumps(asdict(snapshot()), indent=2))
