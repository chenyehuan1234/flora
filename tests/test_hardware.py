"""Test unsupported calls and units using a driver double, not real hardware."""

import os
import sys
from types import SimpleNamespace as NS

from backend.services import hardware


def test_gpu_units_and_unavailable_device(monkeypatch):
    class Driver:
        NVML_TEMPERATURE_GPU = 0
        NVML_PCIE_UTIL_RX_BYTES = 1
        NVML_PCIE_UTIL_TX_BYTES = 2
        closed = False

        def nvmlInit(self):
            pass

        def nvmlShutdown(self):
            self.closed = True

        def nvmlDeviceGetCount(self):
            return 2

        def nvmlDeviceGetHandleByIndex(self, i):
            if i == 0:
                raise OSError("device unavailable")
            return i

        def nvmlDeviceGetUtilizationRates(self, h):
            return NS(gpu=15)

        def nvmlDeviceGetMemoryInfo(self, h):
            return NS(used=2345, total=4567)

        def nvmlDeviceGetName(self, h):
            return "Test fixture"

        def nvmlDeviceGetPowerUsage(self, h):
            return 40500

        def nvmlDeviceGetEnforcedPowerLimit(self, h):
            return 90000

        def nvmlDeviceGetTemperature(self, h, kind):
            return 44

        def nvmlDeviceGetFanSpeed(self, h):
            raise OSError("unsupported")

        def nvmlDeviceGetPcieThroughput(self, h, kind):
            return 1024 * kind

        def nvmlDeviceGetComputeRunningProcesses(self, h):
            return [NS(pid=os.getpid(), usedGpuMemory=120)]

        def nvmlDeviceGetGraphicsRunningProcesses(self, h):
            return [NS(pid=os.getpid(), usedGpuMemory=120)]

    driver = Driver()
    monkeypatch.setitem(sys.modules, "pynvml", driver)
    [row] = hardware.gpu_rows()
    assert row.index == 1 and row.load == 15 and row.memory == 2345 and row.capacity == 4567
    assert row.watts == 40.5 and row.limit == 90 and row.temperature == 44 and row.fan is None
    assert (
        row.rx == 1024 and row.tx == 2048 and len(row.processes) == 1 and row.processes[0].memory == 120
    )
    assert driver.closed
