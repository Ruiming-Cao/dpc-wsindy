"""Python ctypes wrapper for libdpc_cuda.so (RTX 3050 FP64 acceleration)."""

from __future__ import annotations

import ctypes
import os
import numpy as np

# Preload WSL2 CUDA driver & CUDA 12.4 runtime cleanly
_LIB_DIR = os.path.dirname(os.path.abspath(__file__))
_SO_PATH = os.path.join(_LIB_DIR, "libdpc_cuda.so")

_libcuda = ctypes.CDLL("/usr/lib/wsl/lib/libcuda.so", mode=ctypes.RTLD_GLOBAL)
_libcudart = ctypes.CDLL("/usr/local/cuda-12.4/lib64/libcudart.so", mode=ctypes.RTLD_GLOBAL)
_lib = ctypes.CDLL(_SO_PATH)

_DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)
_INT_PTR = ctypes.POINTER(ctypes.c_int)

_lib.cuda_device_info.argtypes = [ctypes.c_char_p, ctypes.c_int, _INT_PTR, _INT_PTR]
_lib.cuda_device_info.restype = ctypes.c_int

_lib.cuda_lienard_rbr.argtypes = [
    _DOUBLE_PTR, _DOUBLE_PTR,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double,
    _INT_PTR, _DOUBLE_PTR,
]
_lib.cuda_lienard_rbr.restype = ctypes.c_int

_lib.cuda_nes_basin_2d.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    _DOUBLE_PTR, _DOUBLE_PTR,
]
_lib.cuda_nes_basin_2d.restype = ctypes.c_int

_lib.cuda_poly3_rbr.argtypes = [
    _DOUBLE_PTR, _DOUBLE_PTR,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double,
    _INT_PTR, _DOUBLE_PTR,
]
_lib.cuda_poly3_rbr.restype = ctypes.c_int

_lib.cuda_poly3_bifurcation.argtypes = [
    _DOUBLE_PTR, _DOUBLE_PTR,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _DOUBLE_PTR, _INT_PTR, _DOUBLE_PTR,
]
_lib.cuda_poly3_bifurcation.restype = ctypes.c_int


def device_info() -> dict:
    buf = ctypes.create_string_buffer(256)
    sm = ctypes.c_int(0)
    mem = ctypes.c_int(0)
    rc = _lib.cuda_device_info(buf, 256, ctypes.byref(sm), ctypes.byref(mem))
    if rc != 0:
        raise RuntimeError(f"cuda_device_info failed with rc={rc}")
    return {"name": buf.value.decode("utf-8"), "sm_count": sm.value, "mem_mb": mem.value}


def lienard_rbr(
    thetas_10: np.ndarray, ics_2: np.ndarray, t_end: float = 80.0, dt: float = 0.01, blow_thresh: float = 40.0
) -> tuple[np.ndarray, float]:
    th = np.ascontiguousarray(thetas_10, dtype=np.float64)
    ic = np.ascontiguousarray(ics_2, dtype=np.float64)
    M = int(th.shape[0])
    N_ic = int(ic.shape[0])
    n_steps = int(round(t_end / dt))
    out = np.zeros((M, N_ic), dtype=np.int32)
    ms = ctypes.c_double(0.0)
    rc = _lib.cuda_lienard_rbr(
        th.ctypes.data_as(_DOUBLE_PTR),
        ic.ctypes.data_as(_DOUBLE_PTR),
        M, N_ic, n_steps, float(dt), float(blow_thresh),
        out.ctypes.data_as(_INT_PTR), ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_lienard_rbr failed rc={rc}")
    return out, float(ms.value)


def nes_basin_2d(
    theta8: np.ndarray, eps: float, Om: float = 0.93,
    nx: int = 220, ny: int = 220,
    w_range: tuple[float, float] = (-2.4, 2.4),
    dw_range: tuple[float, float] = (-2.4, 2.4),
    t_end: float = 500.0, t_trans: float = 380.0, dt: float = 0.025,
    blow_thresh: float = 40.0,
) -> tuple[np.ndarray, float]:
    c1, k1, f0, cn, kn1, kn2, kn3, kn5 = [float(v) for v in theta8]
    n_steps = int(round(t_end / dt))
    trans_step = int(round(t_trans / dt))
    out = np.zeros((ny, nx), dtype=np.float64)
    ms = ctypes.c_double(0.0)
    rc = _lib.cuda_nes_basin_2d(
        nx, ny, float(w_range[0]), float(w_range[1]), float(dw_range[0]), float(dw_range[1]),
        c1, k1, f0, float(Om), float(eps), cn, kn1, kn2, kn3, kn5,
        n_steps, trans_step, float(dt), float(blow_thresh),
        out.ctypes.data_as(_DOUBLE_PTR), ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_nes_basin_2d failed rc={rc}")
    return out, float(ms.value)


def poly3_rbr(
    xis_20x3: np.ndarray, ics_3: np.ndarray, t_end: float = 100.0, dt: float = 0.01, blow_thresh: float = 40.0
) -> tuple[np.ndarray, float]:
    xis = np.ascontiguousarray(xis_20x3, dtype=np.float64)
    ic = np.ascontiguousarray(ics_3, dtype=np.float64)
    M = int(xis.shape[0])
    N_ic = int(ic.shape[0])
    n_steps = int(round(t_end / dt))
    out = np.zeros((M, N_ic), dtype=np.int32)
    ms = ctypes.c_double(0.0)
    rc = _lib.cuda_poly3_rbr(
        xis.ctypes.data_as(_DOUBLE_PTR),
        ic.ctypes.data_as(_DOUBLE_PTR),
        M, N_ic, n_steps, float(dt), float(blow_thresh),
        out.ctypes.data_as(_INT_PTR), ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_poly3_rbr failed rc={rc}")
    return out, float(ms.value)


def poly3_bifurcation(
    xi_base: np.ndarray, alpha_scales: np.ndarray,
    max_peaks: int = 48, t_end: float = 260.0, t_trans: float = 160.0, dt: float = 0.005,
    x0: float = 0.4, y0: float = 0.0, z0: float = 0.0, blow_thresh: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    xb = np.ascontiguousarray(xi_base, dtype=np.float64)
    sc = np.ascontiguousarray(alpha_scales, dtype=np.float64)
    n_alpha = int(sc.shape[0])
    n_steps = int(round(t_end / dt))
    trans_step = int(round(t_trans / dt))
    peaks = np.full((n_alpha, max_peaks), np.nan, dtype=np.float64)
    counts = np.zeros(n_alpha, dtype=np.int32)
    ms = ctypes.c_double(0.0)
    rc = _lib.cuda_poly3_bifurcation(
        xb.ctypes.data_as(_DOUBLE_PTR),
        sc.ctypes.data_as(_DOUBLE_PTR),
        n_alpha, int(max_peaks), n_steps, trans_step, float(dt),
        float(x0), float(y0), float(z0), float(blow_thresh),
        peaks.ctypes.data_as(_DOUBLE_PTR),
        counts.ctypes.data_as(_INT_PTR),
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_poly3_bifurcation failed rc={rc}")
    return peaks, counts, float(ms.value)
