"""Host-side progress reports for the partner-selection experiment suite."""

import json
import os
from pathlib import Path
import subprocess
import threading
import time


def gpu_status():
    """Return (physical GPU, utilization %, used MiB, total MiB)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    command = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
               "--format=csv,noheader,nounits"]
    if visible and visible != "-1":
        command.extend(["-i", visible])
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=3, check=False)
        if result.returncode:
            return None
        utilization, used, total = (
            int(part.strip()) for part in result.stdout.splitlines()[0].split(",")[:3])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None
    return visible or "0", utilization, used, total


class SuiteProgress:
    def __init__(self, total_updates, num_envs, num_steps, interval_updates,
                 output_path=None, clock=None, memory_probe=None):
        if total_updates <= 0 or interval_updates <= 0:
            raise ValueError("Progress update counts must be positive")
        self.total_updates = total_updates
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.interval_updates = interval_updates
        self.output_path = Path(output_path) if output_path else None
        self.clock = clock or time.monotonic
        self.memory_probe = memory_probe or gpu_status
        self.started_at = self.clock()
        self.completed_updates = 0
        self.last_report_update = None
        self.last_report_time = None
        self.updates_per_second = None
        self.lock = threading.Lock()

    def stage_callback(self, label, stage_updates):
        """Return a JAX host callback for one train_stage invocation."""
        base = self.completed_updates

        def report(step):
            local_step = int(step)
            if not 1 <= local_step <= stage_updates:
                return
            global_step = base + local_step
            with self.lock:
                if global_step <= self.completed_updates:
                    return
                self.completed_updates = global_step
                if (local_step != 1 and local_step % self.interval_updates
                        and local_step != stage_updates):
                    return
                now = self.clock()
                if self.last_report_update is not None:
                    delta_updates = global_step - self.last_report_update
                    delta_seconds = now - self.last_report_time
                    if delta_updates > 0 and delta_seconds > 0:
                        recent_rate = delta_updates / delta_seconds
                        self.updates_per_second = (
                            recent_rate if self.updates_per_second is None else
                            0.5 * recent_rate + 0.5 * self.updates_per_second)
                remaining_hours = (
                    (self.total_updates - global_step) / self.updates_per_second / 3600
                    if self.updates_per_second else None)
                if global_step == self.total_updates:
                    remaining_hours = 0.0
                memory = self.memory_probe()
                record = {
                    "stage": label,
                    "stage_update": local_step,
                    "stage_total_updates": stage_updates,
                    "completed_updates": global_step,
                    "total_updates": self.total_updates,
                    "completed_environment_steps": global_step * self.num_envs * self.num_steps,
                    "elapsed_hours": round((now - self.started_at) / 3600, 4),
                    "remaining_hours_estimate": (
                        round(remaining_hours, 4) if remaining_hours is not None else None),
                    "gpu": memory[0] if memory else None,
                    "gpu_utilization_percent": memory[1] if memory else None,
                    "gpu_memory_used_mib": memory[2] if memory else None,
                    "gpu_memory_total_mib": memory[3] if memory else None,
                }
                eta = (f"{remaining_hours:.2f} h" if remaining_hours is not None
                       else "计算中")
                gpu = (f"GPU {memory[0]} 利用率 {memory[1]}% "
                       f"显存 {memory[2]}/{memory[3]} MiB"
                       if memory else "GPU 状态不可用")
                print(
                    f"[Suite] {label} {local_step}/{stage_updates} 更新 | "
                    f"总进度 {global_step}/{self.total_updates} 更新 "
                    f"({record['completed_environment_steps']} 环境步) | "
                    f"已用 {record['elapsed_hours']:.2f} h | "
                    f"预计剩余 {eta} | {gpu}", flush=True)
                if self.output_path:
                    with self.output_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                self.last_report_update = global_step
                self.last_report_time = now

        return report
