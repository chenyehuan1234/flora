from __future__ import annotations

import threading
import time

import psutil

from engine.store import home, read_json, run_dir

from ..contracts import GPU, Host, Worker
from .queue import Attached, checked_pid


def safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


def gpu_rows():
    try:
        import pynvml as nv

        nv.nvmlInit()
    except Exception:
        return []
    result = []
    try:
        for i in range(nv.nvmlDeviceGetCount()):
            h = safe(nv.nvmlDeviceGetHandleByIndex, i)
            if h is None:
                continue

            def call(name, *extra, device=h):
                f = getattr(nv, "nvmlDeviceGet" + name, None)
                return safe(f, device, *extra) if f else None

            mem = call("MemoryInfo")
            load = call("UtilizationRates")
            power = call("PowerUsage")
            limit = call("EnforcedPowerLimit")
            procs = {}
            for name in ("ComputeRunningProcesses", "GraphicsRunningProcesses"):
                for p in call(name) or []:
                    cmd = safe(lambda pid: psutil.Process(pid).name(), p.pid)
                    used = p.usedGpuMemory
                    procs[p.pid] = {
                        "pid": p.pid,
                        "command": cmd or "Unavailable",
                        "memory": used if used is not None and used < 2**60 else None,
                    }
            result.append(
                GPU(
                    index=i,
                    name=call("Name") or "NVIDIA",
                    capacity=mem.total if mem else None,
                    memory=mem.used if mem else None,
                    load=load.gpu if load else None,
                    temperature=call("Temperature", nv.NVML_TEMPERATURE_GPU),
                    watts=power / 1000 if power is not None else None,
                    limit=limit / 1000 if limit else None,
                    fan=call("FanSpeed"),
                    rx=call("PcieThroughput", nv.NVML_PCIE_UTIL_RX_BYTES),
                    tx=call("PcieThroughput", nv.NVML_PCIE_UTIL_TX_BYTES),
                    processes=list(procs.values()),
                )
            )
    except Exception:
        pass
    finally:
        safe(nv.nvmlShutdown)
    return result


def owned(control):
    with control.lock:
        rows = []
        for rid, meta in control.db.all("queue").items():
            if rid not in control.active or not meta.get("pid"):
                continue
            process = checked_pid(meta["pid"], meta["created"], rid)
            if process is None:
                continue
            status = read_json(run_dir(rid) / "state.json", {}).get("status", "queued")
            if status in ("completed", "failed", "stopped"):
                continue
            recovered = isinstance(control.active[rid][1], Attached)
            rows.append(
                Worker(
                    pid=process.pid,
                    created=meta["created"],
                    run=rid,
                    command=safe(process.name) or "Python",
                    recovered=recovered,
                    status=status,
                )
            )
        return rows


def stop_owned(control, rid, target):
    with control.lock:
        match = next(
            (
                r
                for r in owned(control)
                if r.run == rid and r.pid == target.pid and r.created == target.created
            ),
            None,
        )
        if not match:
            raise ValueError("No live training worker with this identity. Refresh System.")
        control.control(rid, "kill")


class Monitor:
    def __init__(self, controller):
        self.control = controller
        self.last = None
        self.result = None
        self.lock = threading.Lock()

    def read(self):
        with self.lock:
            t = time.monotonic()
            if self.last and t - self.last[0] < 0.75:
                return self.result
            net = psutil.net_io_counters()
            disk = psutil.disk_io_counters()
            counters = (
                t,
                net.bytes_recv if net else 0,
                net.bytes_sent if net else 0,
                disk.read_count + disk.write_count if disk else 0,
            )

            def rate(i):
                return max(0, (counters[i] - self.last[i]) / (t - self.last[0])) if self.last else 0.0

            cpu = psutil.cpu_percent(percpu=True) or [0.0]
            v = psutil.virtual_memory()
            s = psutil.swap_memory()
            space = []
            for name in ["datasets", "runs"]:
                d = home() / name
                use = psutil.disk_usage(str(d if d.exists() else home()))
                space.append(
                    {
                        "name": name,
                        "free": use.free,
                        "total": use.total,
                        "warning": use.free < max(2**30, use.total * 0.05),
                    }
                )
            gs = gpu_rows()
            workers = owned(self.control)
            running = len(workers)
            tip = (
                "Resources within normal range."
                if gs
                else "No NVIDIA telemetry. CPU or Apple MPS remains available if supported."
            )
            if any(p["warning"] for p in space):
                tip = "Low free space. Archive old runs before starting another experiment."
            elif v.percent > 90:
                tip = "Host memory over 90%. Reduce workers or batch size."
            elif (
                running
                and gs
                and max((g.load for g in gs if g.load is not None), default=100) < 30
                and (sum(cpu) / len(cpu) > 80 or rate(3) > 1000)
            ):
                tip = "GPU below 30% while CPU/disk is busy. Try increasing Data workers. CUDA inputs are pinned automatically."
            self.result = Host(
                timestamp=time.time(),
                cpu=cpu,
                memory=v.percent,
                memory_used=v.used,
                memory_total=v.total,
                swap=s.percent,
                swap_used=s.used,
                swap_total=s.total,
                down=rate(1),
                up=rate(2),
                iops=rate(3),
                disk=space,
                workers=workers,
                gpus=gs,
                running=running,
                queued=max(0, len(self.control.db.all("queue")) - running),
                diagnosis=tip,
            )
            self.last = counters
            return self.result
