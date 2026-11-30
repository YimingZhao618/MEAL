"""Host-side progress reports for the JIT-compiled BRDiv training loop."""

import json
import os
from pathlib import Path
import subprocess
import threading
import time


def gpu_memory_mib():
    """Return (GPU label, used MiB, total MiB), or None if unavailable."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    command = [
        "nvidia-smi", "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    if visible and visible != "-1":
        command.extend(["-i", visible])
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=3, check=False)
        if result.returncode:
            return None
        used, total = (int(part.strip()) for part in
                       result.stdout.splitlines()[0].split(",")[:2])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None
    return visible or "0", used, total


class ProgressReporter:
    """Estimate remaining hours from completed updates after JIT compilation."""

    def __init__(self, total_updates, interval_updates, output_path=None,
                 clock=None, memory_probe=None):
        if total_updates <= 0 or interval_updates <= 0:
            raise ValueError("Progress update counts must be positive")
        self.total_updates = total_updates
        self.interval_updates = interval_updates
        self.output_path = Path(output_path) if output_path else None
        self.clock = clock or time.monotonic
        self.memory_probe = memory_probe or gpu_memory_mib
        self.started_at = self.clock()
        self.last_step = 0
        self.last_report_step = None
        self.last_report_time = None
        self.updates_per_second = None
        self.lock = threading.Lock()

    def __call__(self, step):
        step = int(step)
        with self.lock:
            # With multiple vmapped seeds the callback can arrive once per seed.
            if step <= self.last_step:
                return
            self.last_step = step
            if step != 1 and step % self.interval_updates and step != self.total_updates:
                return
            now = self.clock()
            if self.last_report_step is not None:
                delta_steps = step - self.last_report_step
                delta_seconds = now - self.last_report_time
                if delta_steps > 0 and delta_seconds > 0:
                    recent_rate = delta_steps / delta_seconds
                    self.updates_per_second = (recent_rate if self.updates_per_second is None
                                               else 0.5 * recent_rate
                                               + 0.5 * self.updates_per_second)
            remaining_hours = (0.0 if step == self.total_updates else
                               (self.total_updates - step) / self.updates_per_second / 3600
                               if self.updates_per_second else None)
            memory = self.memory_probe()
            record = {
                "update": step,
                "total_updates": self.total_updates,
                "elapsed_hours": round((now - self.started_at) / 3600, 4),
                "remaining_hours_estimate": (round(remaining_hours, 4)
                                             if remaining_hours is not None else None),
                "gpu": memory[0] if memory else None,
                "gpu_memory_used_mib": memory[1] if memory else None,
                "gpu_memory_total_mib": memory[2] if memory else None,
            }
            eta = (f"{remaining_hours:.2f} h" if remaining_hours is not None
                   else "计算中（下次报告给出小时估计）")
            gpu = (f"GPU {memory[0]} 显存 {memory[1]}/{memory[2]} MiB"
                   if memory else "GPU 显存不可用")
            print(f"[BRDiv] {step}/{self.total_updates} 更新 "
                  f"({100 * step / self.total_updates:.1f}%) | "
                  f"已用 {record['elapsed_hours']:.2f} h | "
                  f"预计剩余 {eta} | {gpu}", flush=True)
            if self.output_path:
                with self.output_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.last_report_step = step
            self.last_report_time = now
