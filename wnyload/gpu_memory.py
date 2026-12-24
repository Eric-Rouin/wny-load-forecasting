"""Stop a training program, not the computer, if memory runs low."""
from __future__ import annotations

import ctypes
import os
import subprocess
import threading
import time

CARD_GB, SPARE_CARD_GB, SPARE_GB = 5, 2, 6


def guard(spare_gb: float = SPARE_GB) -> None:
    """Limit this program's memory (on Windows; elsewhere this does nothing).

    When the graphics card is full, Windows moves its data to ordinary memory, and once that is
    full too, everything on the computer fails. So this takes no more of the card than is free, and
    a watcher ends the program if Windows gets down to `spare_gb` of memory (page file included).
    """
    import torch

    if os.name != "nt":
        return

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *(
            (n, ctypes.c_ulonglong) for n in ("ram", "free_ram", "total", "free", "virtual", "free_virtual", "extended"))]

    def free_gb() -> float:
        status = Status(length=ctypes.sizeof(Status))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status.free / 2**30

    def stop_if_low() -> None:
        if (free := free_gb()) < spare_gb:
            print(f"Stopped: only {free:.1f} GB of memory left on this computer.", flush=True)
            os._exit(3)

    def watch() -> None:
        while True:
            stop_if_low()
            time.sleep(0.25)

    stop_if_low()
    threading.Thread(target=watch, daemon=True).start()
    if torch.cuda.is_available():
        # PyTorch's own count of free memory leaves out what other programs use, so ask Windows
        used = subprocess.run(["powershell", "-NoProfile", "-Command", "((Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
                               ".CounterSamples.CookedValue | Measure-Object -Maximum).Maximum"], capture_output=True, text=True, check=True)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        free = total - float(used.stdout) / 2**30
        allowed = min(CARD_GB, free - SPARE_CARD_GB)
        print(f"{free:.1f} of {total:.0f} GB is free on the graphics card. Using at most {allowed:.1f} GB.", flush=True)
        if allowed < 4:
            raise SystemExit(f"Only {free:.1f} GB is free on the graphics card. Close something that uses it first.")
        torch.cuda.set_per_process_memory_fraction(allowed / total)  # beyond this, an error instead of spilling over
