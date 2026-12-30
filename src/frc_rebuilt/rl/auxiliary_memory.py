"""Keep optional local Isaac processes within available Windows commit."""
import ctypes
import sys


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
        ("total_physical", ctypes.c_uint64), ("available_physical", ctypes.c_uint64),
        ("total_page_file", ctypes.c_uint64), ("available_page_file", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64), ("available_virtual", ctypes.c_uint64),
        ("available_extended_virtual", ctypes.c_uint64),
    ]


def available_commit_mib():
    """Current process commit headroom, which can run out before physical RAM."""
    if sys.platform != "win32":
        return None

    status = _MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.available_page_file // (1024 * 1024)


def check_commit(*, starting=False, viewer_torch=None, assessment_fields=None):
    # Measured peak with a CUDA-enabled viewer was about 10.5 GiB. A CPU
    # wheel avoids loading the CUDA DLLs even though inference is always CPU.
    needed = 1536
    if starting:
        if assessment_fields is not None:
            # On the local rig six fields peaked around 15 GiB and eight
            # around 17 GiB. Leave room for other applications and startup.
            needed = 11264 + 1152 * assessment_fields
        elif viewer_torch is None:
            needed = 11264
        else:
            needed = 10752 if viewer_torch.endswith("+cpu") else 12288
    free = available_commit_mib()
    if free is not None and free < needed:
        raise RuntimeError(f"Stopping optional simulator to protect training. "
                           f"Windows commit available {free} MiB, need {needed} MiB.")
