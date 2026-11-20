"""GPU memory sampling of a group of rendering processes through `nvidia-smi`, with a budget stop.

`GpuSampler(csv_path, min_free_mib, run_max_mib, period_s)` samples in a thread every `period_s`: the device memory
used and total, and the memory of each watched process in the `nvidia-smi` process table, which lists EGL contexts
(type "G"). Each sample is one CSV row (`unix_s`, `device_used_mib`, `device_total_mib`, `run_used_mib`,
`run_processes`, `per_pid_mib`). The watched processes are the given ones and the sampling process itself. When free
device memory falls below `min_free_mib` or the watched processes together exceed `run_max_mib`, the sampler records
`violation`, terminates the given processes and stops sampling.

`GpuSampler.sample(pids)` is one sample without the thread.
"""

import csv
import json
import multiprocessing
import os
import subprocess
import threading
import time
from pathlib import Path


class GpuSampler:
    def __init__(self, csv_path: Path, min_free_mib: int, run_max_mib: int, period_s: float) -> None:
        self._csv_path = csv_path
        self._min_free_mib = min_free_mib
        self._run_max_mib = run_max_mib
        self._period_s = period_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._processes: list[multiprocessing.Process] = []
        self.violation = ""
        self.peak_run_mib = 0
        self.peak_device_mib = 0
        self.min_free_mib = 1 << 30
        self.peak_per_pid: dict[int, int] = {}

    def start(self, processes: list[multiprocessing.Process]) -> None:
        """Watches `processes` and this process."""
        self._processes = processes
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _loop(self) -> None:
        with open(self._csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["unix_s", "device_used_mib", "device_total_mib", "run_used_mib", "run_processes",
                             "per_pid_mib"])
            while not self._stop.is_set():
                pids = {os.getpid(), *(p.pid for p in self._processes if p.pid is not None)}
                used, total, per_pid = GpuSampler.sample(pids)
                run = sum(per_pid.values())
                writer.writerow([f"{time.time():.3f}", used, total, run, len(per_pid), json.dumps(per_pid)])
                f.flush()
                self.peak_run_mib = max(self.peak_run_mib, run)
                self.peak_device_mib = max(self.peak_device_mib, used)
                self.min_free_mib = min(self.min_free_mib, total - used)
                for pid, mib in per_pid.items():
                    self.peak_per_pid[pid] = max(self.peak_per_pid.get(pid, 0), mib)
                if total - used < self._min_free_mib or run > self._run_max_mib:
                    self.violation = (f"free {total - used} MiB (minimum {self._min_free_mib}), "
                                      f"run {run} MiB (maximum {self._run_max_mib})")
                    for p in self._processes:
                        if p.is_alive():
                            p.terminate()
                    return
                self._stop.wait(self._period_s)

    @staticmethod
    def sample(pids: set[int]) -> tuple[int, int, dict[int, int]]:
        """Device used and total MiB, and MiB per listed process of the `nvidia-smi` process table."""
        query = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True).stdout.split(",")
        table = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout.splitlines()
        per_pid: dict[int, int] = {}
        in_table = False
        for line in table:
            in_table = in_table or "Processes:" in line
            parts = line.split()
            if in_table and len(parts) > 6 and parts[-1] == "|" and parts[-2].endswith("MiB") and parts[4].isdigit():
                pid = int(parts[4])
                if pid in pids:
                    per_pid[pid] = per_pid.get(pid, 0) + int(parts[-2][:-3])
        return int(query[0]), int(query[1]), per_pid
