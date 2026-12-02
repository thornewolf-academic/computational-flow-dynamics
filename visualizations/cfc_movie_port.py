"""Blazing-fast, pixel-matched Python port of Octave's CFC movie generator.

Ports ``MovieGenerator_LargeFile_10_12_2019_Octave.m`` (and
``MovieGenerator_LargeFile_10_6_2019.m``) with two rendering backends:

1. ``--engine fast``: Single-pass Numba parallel pixel shader over the exact
   analytical inverse parabolic coordinate map with exact 100-level ``contourf``
   quantization (Octave 64-entry ``viridis`` LUT), gradient-normalized
   sub-pixel anti-aliased 400-level ``contour`` streamlines, parabola surface,
   optional red synthetic-jet arc, and pre-rendered static axes chrome.
2. ``--engine matplotlib``: Tightly cropped curvilinear vector ``contourf`` +
   ``contour`` in Matplotlib matching the exact ``1191x881`` Octave viewport
   and compositing the exact pixel-matched static axes chrome.

Also exposes :func:`render_state` for zero-disk-I/O rendering directly from
in-memory :class:`PythonCFC.pfi_solver.FlowState` objects.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from PythonCFC.pfi_solver import FlowState, SimulationConfig

Engine = Literal["fast", "matplotlib"]

# Exact Octave 1191x881 viewport geometry verified forensically against
# PfR14A1p00X8Y16n01_{1,2,3}.jpg (axis equal: 1190.354/18 == 661.407/10).
CANVAS_WIDTH = 1191
CANVAS_HEIGHT = 881
AXES_C_LEFT = 0.0
AXES_C_RIGHT = 1190.354
AXES_R_TOP = 112.575
AXES_R_BOT = 773.982
AXES_R_START = 112
AXES_R_END = 775  # exclusive -> 663 rows covering borders [112..774]

X_MIN_VIEW = -2.0
X_MAX_VIEW = 16.0
Y_MIN_VIEW = -2.0
Y_MAX_VIEW = 8.0

N_CONTOURF_LEVELS = 100
N_STREAMLINE_LEVELS_SCALE = 0.5  # (Nx - 1) // 2 = 400 for Nx = 801
DEFAULT_JPEG_QUALITY = 75  # Octave imwrite default (IJG Q=75, 4:2:0)


@lru_cache(maxsize=1)
def get_octave_viridis_64() -> tuple[np.ndarray, np.ndarray]:
    """Return Octave's exact ``viridis(64)`` LUT in both [0, 255] and [0, 1].

    Octave's ``viridis(n)`` linearly interpolates the 256-entry matplotlib
    viridis table at ``linspace(0, 1, n)`` via ``interp1``.
    """
    vir256 = np.asarray(matplotlib.colormaps["viridis"].colors, dtype=np.float64)
    sample_x = np.linspace(0.0, 255.0, 64)
    grid_x = np.arange(256, dtype=np.float64)
    lut01 = np.ascontiguousarray(
        np.column_stack([np.interp(sample_x, grid_x, vir256[:, ch]) for ch in range(3)]),
        dtype=np.float64,
    )
    lut255 = np.ascontiguousarray(lut01 * 255.0, dtype=np.float64)
    return lut255, lut01


# ---------------------------------------------------------------------------
# Fast Fortran ASCII parser (fixed-width 30-byte Numba + general fallback)
# ---------------------------------------------------------------------------


@dataclass
class CFCFrameData:
    """Parsed Fortran CFC snapshot ready for visualization or solver resume."""

    psi: np.ndarray  # shape (n_eta, Nx), float64 (row=eta, col=mu)
    u: np.ndarray  # shape (n_eta, Nx), float64
    v: np.ndarray  # shape (n_eta, Nx), float64
    omega: np.ndarray | None  # shape (My, Nx) when viz_only=False else None
    nx: int
    my: int
    out_in: list[int]
    out_dp: list[float]
    jet_start: int | None
    jet_end: int | None
    io_seconds: float = 0.0
    parse_seconds: float = 0.0
    source_name: str = ""

    def to_flow_state(self) -> FlowState:
        """Convert a full (viz_only=False) snapshot into a PythonCFC FlowState."""
        if self.omega is None or self.psi.shape != (self.my, self.nx):
            raise ValueError("to_flow_state() requires loading with viz_only=False")
        return FlowState(
            omega=np.ascontiguousarray(self.omega.T),
            psi=np.ascontiguousarray(self.psi.T),
            u=np.ascontiguousarray(self.u.T),
            v=np.ascontiguousarray(self.v.T),
        )


@nb.njit(parallel=True, fastmath=False)
def _parse_fixed_e_rows(
    buf: np.ndarray,
    row_start: int,
    n_rows: int,
    nx: int,
    line_stride: int,
    field_w: int,
) -> np.ndarray:
    """Parse fixed-width Fortran scientific floats directly from a uint8 buffer."""
    out = np.empty((n_rows, nx), dtype=np.float64)
    for r in nb.prange(n_rows):
        row_off = (row_start + r) * line_stride
        for c in range(nx):
            p = row_off + c * field_w
            end = p + field_w
            while p < end and buf[p] == 32:  # ' '
                p += 1
            neg = False
            if p < end:
                b = buf[p]
                if b == 45:  # '-'
                    neg = True
                    p += 1
                elif b == 43:  # '+'
                    p += 1
            mant = np.int64(0)
            sig = 0
            while p < end:
                d = buf[p] - 48
                if 0 <= d <= 9:
                    if mant != 0 or d != 0:
                        if sig < 17:
                            mant = mant * 10 + d
                            sig += 1
                    p += 1
                else:
                    break
            frac_digits = 0
            if p < end and buf[p] == 46:  # '.'
                p += 1
                while p < end:
                    d = buf[p] - 48
                    if 0 <= d <= 9:
                        if sig < 17:
                            mant = mant * 10 + d
                            if mant != 0:
                                sig += 1
                            frac_digits += 1
                        p += 1
                    else:
                        break
            exp = 0
            if p < end and (buf[p] == 69 or buf[p] == 101 or buf[p] == 68 or buf[p] == 100):
                p += 1
                eneg = False
                if p < end:
                    if buf[p] == 45:
                        eneg = True
                        p += 1
                    elif buf[p] == 43:
                        p += 1
                while p < end:
                    d = buf[p] - 48
                    if 0 <= d <= 9:
                        exp = exp * 10 + d
                        p += 1
                    else:
                        break
                if eneg:
                    exp = -exp
            elif p < end and (buf[p] == 45 or buf[p] == 43):
                # Fortran omits 'E' when exponent has 3 digits in E-format
                eneg = buf[p] == 45
                p += 1
                while p < end:
                    d = buf[p] - 48
                    if 0 <= d <= 9:
                        exp = exp * 10 + d
                        p += 1
                    else:
                        break
                if eneg:
                    exp = -exp
            if mant == 0:
                out[r, c] = 0.0
            else:
                te = exp - frac_digits
                if te < -308:
                    val = float(mant) * 1.0e-300 * (10.0 ** (te + 300))
                else:
                    val = float(mant) * (10.0**te)
                out[r, c] = -val if neg else val
    return out


def _detect_fixed_format(buf: np.ndarray) -> tuple[bool, int, int, int, int, list[int], list[float]]:
    """Inspect buffer header/footer to detect fixed-width Fortran layout."""
    nbytes = len(buf)
    # Find first newline
    nl_idx = int(np.argmax(buf[: min(nbytes, 100_000)] == 10))
    if nl_idx == 0 and buf[0] != 10:
        return False, 0, 0, 0, 0, [], []
    line_stride = nl_idx + 1
    eol_len = 2 if (nl_idx > 0 and buf[nl_idx - 1] == 13) else 1
    line_payload = line_stride - eol_len

    # Read last 2 lines (OutIN and OutDP) from the tail
    tail_start = max(0, nbytes - max(line_stride * 3, 128_000))
    tail_lines = bytes(buf[tail_start:]).splitlines()
    if len(tail_lines) < 2:
        return False, 0, 0, 0, 0, [], []
    out_in = [int(x) for x in tail_lines[-2].split()[:10]]
    out_dp = [float(x) for x in tail_lines[-1].split()[:18]]
    nx, my = out_in[0], out_in[1]

    if nx <= 0 or my <= 0 or line_payload % nx != 0:
        return False, nx, my, 0, 0, out_in, out_dp
    field_w = line_payload // nx
    expected_rows = 4 * my + 2
    if nbytes == expected_rows * line_stride:
        # Verify newline at end of float block (row 4*my - 1)
        end_float_nl = (4 * my) * line_stride - 1
        if buf[end_float_nl] == 10:
            return True, nx, my, line_stride, field_w, out_in, out_dp
    return False, nx, my, 0, 0, out_in, out_dp


def parse_cfc_buffer(
    buf: np.ndarray,
    *,
    viz_only: bool = True,
    source_name: str = "",
    io_seconds: float = 0.0,
) -> CFCFrameData:
    """Parse a raw Fortran CFC ASCII file from a uint8 array/memmap."""
    t0 = time.perf_counter()
    is_fixed, nx, my, line_stride, field_w, out_in, out_dp = _detect_fixed_format(buf)
    n_eta = min((nx - 1) // 2 + 1, my) if viz_only else my

    if is_fixed:
        omega = _parse_fixed_e_rows(buf, 0, my, nx, line_stride, field_w) if not viz_only else None
        psi = _parse_fixed_e_rows(buf, my, n_eta, nx, line_stride, field_w)
        u = _parse_fixed_e_rows(buf, 2 * my, n_eta, nx, line_stride, field_w)
        v = _parse_fixed_e_rows(buf, 3 * my, n_eta, nx, line_stride, field_w)
    else:
        # General whitespace fallback for arbitrary Fortran ASCII outputs
        lines = bytes(buf).splitlines()
        out_in = [int(x) for x in lines[-2].split()[:10]]
        out_dp = [float(x) for x in lines[-1].split()[:18]]
        nx, my = out_in[0], out_in[1]
        n_eta = min((nx - 1) // 2 + 1, my) if viz_only else my
        omega = (
            np.fromstring(b"\n".join(lines[:my]).decode("ascii"), sep=" ", count=my * nx).reshape(my, nx)
            if not viz_only
            else None
        )
        psi = np.fromstring(
            b"\n".join(lines[my : my + n_eta]).decode("ascii"), sep=" ", count=n_eta * nx
        ).reshape(n_eta, nx)
        u = np.fromstring(
            b"\n".join(lines[2 * my : 2 * my + n_eta]).decode("ascii"), sep=" ", count=n_eta * nx
        ).reshape(n_eta, nx)
        v = np.fromstring(
            b"\n".join(lines[3 * my : 3 * my + n_eta]).decode("ascii"), sep=" ", count=n_eta * nx
        ).reshape(n_eta, nx)

    jet_start = out_in[5] if len(out_in) > 6 and out_in[5] < nx else None
    jet_end = out_in[6] if jet_start is not None else None
    t1 = time.perf_counter()
    return CFCFrameData(
        psi=psi,
        u=u,
        v=v,
        omega=omega,
        nx=nx,
        my=my,
        out_in=out_in,
        out_dp=out_dp,
        jet_start=jet_start,
        jet_end=jet_end,
        io_seconds=io_seconds,
        parse_seconds=t1 - t0,
        source_name=source_name,
    )


def load_cfc_file(path: Path | str, *, viz_only: bool = True) -> CFCFrameData:
    """Load a raw Fortran CFC ASCII file from disk using zero-copy memmap."""
    p = Path(path)
    t0 = time.perf_counter()
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    t1 = time.perf_counter()
    try:
        return parse_cfc_buffer(mm, viz_only=viz_only, source_name=p.name, io_seconds=t1 - t0)
    finally:
        del mm


def load_cfc_from_zip(
    zip_source: zipfile.ZipFile | Path | str,
    member: str,
    *,
    viz_only: bool = True,
) -> CFCFrameData:
    """Load a raw Fortran CFC ASCII snapshot directly from a zip archive."""
    if isinstance(zip_source, zipfile.ZipFile):
        t0 = time.perf_counter()
        raw = zip_source.read(member)
        t1 = time.perf_counter()
    else:
        t0 = time.perf_counter()
        with zipfile.ZipFile(zip_source, "r") as zf:
            raw = zf.read(member)
        t1 = time.perf_counter()
    buf = np.frombuffer(raw, dtype=np.uint8)
    return parse_cfc_buffer(
        buf,
        viz_only=viz_only,
        source_name=Path(member).name,
        io_seconds=t1 - t0,
    )


def list_cfc_sequence(input_path: Path | str) -> tuple[str, list[str], str]:
    """Discover ordered CFC snapshots (P001..P00N + final) from zip, dir, or file.

    Returns ``(kind, members, base_name)`` where ``kind`` is ``"zip"``, ``"dir"``,
    or ``"file"``.
    """
    p = Path(input_path)
    p_re = re.compile(r"^(.*?)P(\d{3})$")

    def _sort_entries(entries: list[str]) -> tuple[list[str], str]:
        numbered: list[tuple[int, str, str]] = []
        bases: dict[str, str] = {}
        for item in entries:
            name = Path(item).name
            m = p_re.match(name)
            if m:
                numbered.append((int(m.group(2)), m.group(1), item))
            else:
                bases[name] = item
        if numbered:
            numbered.sort(key=lambda t: t[0])
            base_name = numbered[0][1]
            ordered = [t[2] for t in numbered if t[1] == base_name]
            if base_name in bases:
                ordered.append(bases[base_name])
            return ordered, base_name
        entries_sorted = sorted(entries)
        base_name = Path(entries_sorted[0]).stem if entries_sorted else "cfc"
        return entries_sorted, base_name

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            cands = [
                info.filename
                for info in zf.infolist()
                if not info.is_dir()
                and info.file_size > 1_000_000
                and not info.filename.lower().endswith((".jpg", ".jpeg", ".png", ".m", ".mp4"))
            ]
        ordered, base_name = _sort_entries(cands)
        return "zip", ordered, base_name
    if p.is_dir():
        cands = [
            str(child)
            for child in p.iterdir()
            if child.is_file()
            and child.stat().st_size > 1_000_000
            and child.suffix.lower() not in {".jpg", ".jpeg", ".png", ".m", ".mp4", ".zip"}
        ]
        ordered, base_name = _sort_entries(cands)
        return "dir", ordered, base_name
    if p.is_file():
        m = p_re.match(p.name)
        base_name = m.group(1) if m else p.stem
        return "file", [str(p)], base_name
    raise FileNotFoundError(f"Input path not found: {p}")


# ---------------------------------------------------------------------------
# Cached Octave coordinate & velocity transform
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridTransformCache:
    """Precomputed parabolic grid and Octave velocity-transform coefficients."""

    nx: int
    my: int
    n_eta: int
    mid: int
    mu_1d: np.ndarray
    eta_1d: np.ndarray
    dmu: float
    deta: float
    x: np.ndarray
    y: np.ndarray
    bx: np.ndarray
    by: np.ndarray
    dmux_h: np.ndarray
    dmuy_h: np.ndarray
    detx_h: np.ndarray
    dety_h: np.ndarray
    # Tight Matplotlib crop window covering [-2.5, 16.5] x [-2.5, 8.5]
    crop_r0: int
    crop_r1: int
    crop_c0: int
    crop_c1: int
    x_crop: np.ndarray
    y_crop: np.ndarray
    parab_vis_mask: np.ndarray


@lru_cache(maxsize=8)
def get_transform_cache(
    nx: int,
    my: int,
    n_eta: int,
    xmin: float = -20.0,
    xmax: float = 20.0,
    ymin: float = 1.0,
    ymax: float = 11.0,
) -> GridTransformCache:
    """Compute and cache the exact Octave parabolic transform matrices."""
    mu_1d = np.linspace(xmin, xmax, nx)
    eta_1d = np.linspace(ymin, ymax, my)[:n_eta]
    mu, eta = np.meshgrid(mu_1d, eta_1d)
    x = 0.5 * (mu * mu - eta * eta)
    y = mu * eta
    r = np.sqrt(x * x + y * y)
    bx = 0.5 * (mu_1d * mu_1d - 1.0)
    by = mu_1d.copy()

    mid = (nx - 1) // 2
    dmux = np.zeros_like(x)
    dmuy = np.zeros_like(x)
    detx = np.zeros_like(x)
    dety = np.zeros_like(x)
    cols = np.r_[0:mid, mid + 1 : nx]
    dmux[1:, cols] = 0.5 * (x[1:, cols] / r[1:, cols] + 1.0) / mu[1:, cols]
    dmuy[1:, cols] = 0.5 * (y[1:, cols] / r[1:, cols]) / mu[1:, cols]
    detx[1:, cols] = 0.5 * (x[1:, cols] / r[1:, cols] - 1.0) / eta[1:, cols]
    dety[1:, cols] = 0.5 * (y[1:, cols] / r[1:, cols]) / eta[1:, cols]

    # Exact Octave mu=0 averaging (lines 190-195)
    dmux[:, mid] = 0.5 * (dmux[:, mid - 1] + dmux[:, mid + 1])
    dmuy[:, mid] = 0.5 * (dmuy[:, mid - 1] + dmuy[:, mid + 1])
    detx[:, mid] = 0.5 * (detx[:, mid - 1] + detx[:, mid + 1])
    dety[:, mid] = 0.5 * (dety[:, mid - 1] + dety[:, mid + 1])

    h = np.sqrt(mu * mu + eta * eta)
    dmux_h = np.ascontiguousarray(dmux * h)
    dmuy_h = np.ascontiguousarray(dmuy * h)
    detx_h = np.ascontiguousarray(detx * h)
    dety_h = np.ascontiguousarray(dety * h)

    # Tight index crop window covering [-2.5, 16.5] x [-2.5, 8.5]
    vis = (x >= X_MIN_VIEW - 0.5) & (x <= X_MAX_VIEW + 0.5) & (y >= Y_MIN_VIEW - 0.5) & (y <= Y_MAX_VIEW + 0.5)
    ri = np.where(vis.any(axis=1))[0]
    ci = np.where(vis.any(axis=0))[0]
    r0 = max(0, int(ri[0]) - 2) if len(ri) else 0
    r1 = min(n_eta, int(ri[-1]) + 3) if len(ri) else n_eta
    c0 = max(0, int(ci[0]) - 2) if len(ci) else 0
    c1 = min(nx, int(ci[-1]) + 3) if len(ci) else nx

    parab_vis_mask = (
        (bx >= X_MIN_VIEW - 0.5)
        & (bx <= X_MAX_VIEW + 0.5)
        & (by >= Y_MIN_VIEW - 0.5)
        & (by <= Y_MAX_VIEW + 0.5)
    )

    return GridTransformCache(
        nx=nx,
        my=my,
        n_eta=n_eta,
        mid=mid,
        mu_1d=mu_1d,
        eta_1d=eta_1d,
        dmu=float(mu_1d[1] - mu_1d[0]),
        deta=float(eta_1d[1] - eta_1d[0]),
        x=np.ascontiguousarray(x),
        y=np.ascontiguousarray(y),
        bx=bx,
        by=by,
        dmux_h=dmux_h,
        dmuy_h=dmuy_h,
        detx_h=detx_h,
        dety_h=dety_h,
        crop_r0=r0,
        crop_r1=r1,
        crop_c0=c0,
        crop_c1=c1,
        x_crop=np.ascontiguousarray(x[r0:r1, c0:c1]),
        y_crop=np.ascontiguousarray(y[r0:r1, c0:c1]),
        parab_vis_mask=parab_vis_mask,
    )


@nb.njit(parallel=True, fastmath=False)
def _compute_octave_speed_and_psi(
    psi: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    dmux_h: np.ndarray,
    dmuy_h: np.ndarray,
    detx_h: np.ndarray,
    dety_h: np.ndarray,
    mid: int,
    nx_minus_1: float,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Compute exact Octave signed speed & scaled streamfunction + min/max."""
    n_eta, nx = psi.shape
    speed = np.empty((n_eta, nx), dtype=np.float64)
    psi_scaled = np.empty((n_eta, nx), dtype=np.float64)
    inv_nxm1 = 1.0 / nx_minus_1

    row_smin = np.empty(n_eta, dtype=np.float64)
    row_smax = np.empty(n_eta, dtype=np.float64)
    row_pmin = np.empty(n_eta, dtype=np.float64)
    row_pmax = np.empty(n_eta, dtype=np.float64)

    for j in nb.prange(n_eta):
        lsmin = 1.0e300
        lsmax = -1.0e300
        lpmin = 1.0e300
        lpmax = -1.0e300
        for i in range(nx):
            ps = psi[j, i] * inv_nxm1 - 1.5
            psi_scaled[j, i] = ps
            if ps < lpmin:
                lpmin = ps
            if ps > lpmax:
                lpmax = ps

            if j == 0:
                # Octave loop starts at j=2 (1-based), leaving wall row untransformed
                vx = u[0, i]
                vy = v[0, i]
            else:
                vx = u[j, i] * dety_h[j, i] - v[j, i] * dmuy_h[j, i]
                vy = -(u[j, i] * detx_h[j, i] - v[j, i] * dmux_h[j, i])

            sp = np.sqrt(vx * vx + vy * vy)
            if i >= mid:
                if vx < 0.0:
                    sp = -sp
                elif vx == 0.0:
                    sp = 0.0
            speed[j, i] = sp
            if sp < lsmin:
                lsmin = sp
            if sp > lsmax:
                lsmax = sp

        row_smin[j] = lsmin
        row_smax[j] = lsmax
        row_pmin[j] = lpmin
        row_pmax[j] = lpmax

    smin = row_smin[0]
    smax = row_smax[0]
    pmin = row_pmin[0]
    pmax = row_pmax[0]
    for j in range(1, n_eta):
        if row_smin[j] < smin:
            smin = row_smin[j]
        if row_smax[j] > smax:
            smax = row_smax[j]
        if row_pmin[j] < pmin:
            pmin = row_pmin[j]
        if row_pmax[j] > pmax:
            pmax = row_pmax[j]
    return speed, psi_scaled, smin, smax, pmin, pmax


def compute_octave_fields(
    psi: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    cache: GridTransformCache,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float, float]:
    """Compute signed speed, scaled psi, and exact Octave CLim (cmin, cmax)."""
    speed, psi_scaled, smin, smax, pmin, pmax = _compute_octave_speed_and_psi(
        np.ascontiguousarray(psi, dtype=np.float64),
        np.ascontiguousarray(u, dtype=np.float64),
        np.ascontiguousarray(v, dtype=np.float64),
        cache.dmux_h,
        cache.dmuy_h,
        cache.detx_h,
        cache.dety_h,
        cache.mid,
        float(cache.nx - 1),
    )
    n_psi_levels = max(1, (cache.nx - 1) // 2)
    lev_p0 = pmin + (pmax - pmin) / (n_psi_levels + 1.0)
    lev_p_end = pmax - (pmax - pmin) / (n_psi_levels + 1.0)
    lev_s_end = smin + (smax - smin) * (N_CONTOURF_LEVELS / (N_CONTOURF_LEVELS + 1.0))

    # Octave expands CLim across both contourf patch CData ([smin..lev_s_end])
    # and contour line CData ([lev_p0..lev_p_end]).
    cmin = min(lev_p0, smin)
    cmax = max(lev_s_end, lev_p_end)
    if cmax <= cmin:
        cmax = cmin + 1.0
    return speed, psi_scaled, smin, smax, pmin, pmax, cmin, cmax


# ---------------------------------------------------------------------------
# Pre-rendered static chrome overlay (axes borders, inward ticks, tick labels)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticChromeCache:
    """Pre-rendered static 1191x881 axes chrome overlay."""

    base_canvas: np.ndarray  # (881, 1191, 3) uint8 white canvas with labels pre-drawn
    axes_rgb: np.ndarray  # (663, 1191, 3) float64 chrome RGB inside axes rows [112:775]
    axes_alpha: np.ndarray  # (663, 1191) float64 chrome alpha inside axes rows [112:775]
    full_rgb: np.ndarray  # (881, 1191, 3) float64 full chrome RGB
    full_alpha: np.ndarray  # (881, 1191) float64 full chrome alpha


@lru_cache(maxsize=1)
def get_static_chrome() -> StaticChromeCache:
    """Build and cache the exact Octave static axes border, ticks, and labels."""
    H, W = CANVAS_HEIGHT, CANVAS_WIDTH
    rgba = np.zeros((H, W, 4), dtype=np.float64)
    ax_rgb = np.array([38.0, 38.0, 38.0], dtype=np.float64)  # Octave [0.15, 0.15, 0.15]

    def set_px(r: int, c: int, alpha: float) -> None:
        if 0 <= r < H and 0 <= c < W and alpha > rgba[r, c, 3]:
            rgba[r, c, :3] = ax_rgb
            rgba[r, c, 3] = alpha

    # Box frame borders matched pixel-for-pixel to Octave OpenGL viewport
    for c in range(W):
        set_px(112, c, 0.45)
        set_px(113, c, 0.55)
        set_px(773, c, 0.12)
        set_px(774, c, 0.88)
    for r in range(113, 775):
        set_px(r, 0, 0.88)
        set_px(r, W - 1, 0.50)

    # Inward tick marks (Octave default TickLength=0.01 * 1190 = 12 px)
    x_ticks = (0, 5, 10, 15)
    y_ticks = (6, 4, 2, 0)
    for xt in x_ticks:
        col = int(round(AXES_C_LEFT + (xt - X_MIN_VIEW) / (X_MAX_VIEW - X_MIN_VIEW) * (AXES_C_RIGHT - AXES_C_LEFT)))
        for r in range(113, 125):
            set_px(r, col, 1.0)
        for r in range(763, 775):
            set_px(r, col, 1.0)
    for yt in y_ticks:
        row = int(round(AXES_R_TOP + (Y_MAX_VIEW - yt) / (Y_MAX_VIEW - Y_MIN_VIEW) * (AXES_R_BOT - AXES_R_TOP)))
        for c in range(0, 12):
            set_px(row, c, 1.0)
        for c in range(W - 12, W):
            set_px(row, c, 1.0)

    # Bottom x-tick labels ('0', '5', '10', '15')
    font_paths = (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf"),
    )
    font = None
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, 9)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()

    lbl_strip = Image.new("L", (W, 30), 255)
    draw = ImageDraw.Draw(lbl_strip)
    for xt in x_ticks:
        txt = str(xt)
        col_c = AXES_C_LEFT + (xt - X_MIN_VIEW) / (X_MAX_VIEW - X_MIN_VIEW) * (AXES_C_RIGHT - AXES_C_LEFT)
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw = bbox[2] - bbox[0]
        x_pos = round(col_c - tw / 2.0 - bbox[0])
        y_pos = 4 - bbox[1]  # aligns cap top to row 783
        draw.text((x_pos, y_pos), txt, fill=38, font=font)
    lbl_arr = np.asarray(lbl_strip, dtype=np.float64)
    lbl_alpha = np.clip((255.0 - lbl_arr) / (255.0 - 38.0), 0.0, 1.0)
    for dr in range(30):
        rr = 779 + dr
        if rr < H:
            mask = lbl_alpha[dr] > rgba[rr, :, 3]
            rgba[rr, mask, 0] = 38.0
            rgba[rr, mask, 1] = 38.0
            rgba[rr, mask, 2] = 38.0
            rgba[rr, mask, 3] = lbl_alpha[dr, mask]

    full_rgb = np.ascontiguousarray(rgba[:, :, :3])
    full_alpha = np.ascontiguousarray(rgba[:, :, 3])

    # Pre-composite base canvas (white background + tick labels outside axes box)
    base_canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    label_rows = slice(AXES_R_END, H)
    la = full_alpha[label_rows, :, None]
    comp = 255.0 * (1.0 - la) + full_rgb[label_rows] * la
    base_canvas[label_rows] = np.clip(comp + 0.5, 0.0, 255.0).astype(np.uint8)

    return StaticChromeCache(
        base_canvas=np.ascontiguousarray(base_canvas),
        axes_rgb=np.ascontiguousarray(full_rgb[AXES_R_START:AXES_R_END]),
        axes_alpha=np.ascontiguousarray(full_alpha[AXES_R_START:AXES_R_END]),
        full_rgb=full_rgb,
        full_alpha=full_alpha,
    )


# ---------------------------------------------------------------------------
# Engine 1: Fast Numba JIT Pixel Shader + Sub-pixel Iso-Contours
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FastShaderCache:
    """Precomputed exact analytical inverse parabolic pixel map for the axes box."""

    i0_map: np.ndarray
    j0_map: np.ndarray
    wi_map: np.ndarray
    wj_map: np.ndarray
    valid_map: np.ndarray
    dmu_dc: np.ndarray
    dmu_dr: np.ndarray
    deta_dc: np.ndarray
    deta_dr: np.ndarray
    parab_dist_px: np.ndarray
    mu_map: np.ndarray
    inv_dmu: float
    inv_deta: float


@lru_cache(maxsize=8)
def get_fast_shader_cache(
    nx: int,
    my: int,
    n_eta: int,
    xmin: float = -20.0,
    xmax: float = 20.0,
    ymin: float = 1.0,
    ymax: float = 11.0,
) -> FastShaderCache:
    """Precompute exact inverse parabolic map & Jacobian for the 663x1191 axes box."""
    tcache = get_transform_cache(nx, my, n_eta, xmin, xmax, ymin, ymax)
    rows_g, cols_g = np.mgrid[AXES_R_START:AXES_R_END, 0:CANVAS_WIDTH].astype(np.float64)

    dx_dc = (X_MAX_VIEW - X_MIN_VIEW) / (AXES_C_RIGHT - AXES_C_LEFT)
    dy_dr = -(Y_MAX_VIEW - Y_MIN_VIEW) / (AXES_R_BOT - AXES_R_TOP)
    x_g = X_MIN_VIEW + (cols_g - AXES_C_LEFT) * dx_dc
    y_g = Y_MAX_VIEW + (rows_g - AXES_R_TOP) * dy_dr

    r_g = np.hypot(x_g, y_g)
    eta_g = np.sqrt(np.maximum(0.0, r_g - x_g))
    mu_g = np.where(eta_g > 1.0e-12, y_g / eta_g, np.sign(y_g) * np.sqrt(np.maximum(0.0, r_g + x_g)))

    # Analytical Jacobian of inverse parabolic map:
    # dmu/dx = mu / (2r), dmu/dy = eta / (2r), deta/dx = -eta / (2r), deta/dy = mu / (2r)
    inv_2r = 0.5 / np.maximum(r_g, 1.0e-12)
    dmu_dc = np.ascontiguousarray((mu_g * inv_2r) * dx_dc)
    dmu_dr = np.ascontiguousarray((eta_g * inv_2r) * dy_dr)
    deta_dc = np.ascontiguousarray((-eta_g * inv_2r) * dx_dc)
    deta_dr = np.ascontiguousarray((mu_g * inv_2r) * dy_dr)

    grad_eta_px = np.hypot(deta_dc, deta_dr) + 1.0e-18
    parab_dist_px = np.abs(eta_g - 1.0) / grad_eta_px
    in_box = (rows_g >= AXES_R_TOP) & (rows_g <= AXES_R_BOT + 0.25)
    parab_dist_px = np.ascontiguousarray(np.where(in_box, parab_dist_px, 999.0))

    fi = (eta_g - tcache.eta_1d[0]) / tcache.deta
    fj = (mu_g - tcache.mu_1d[0]) / tcache.dmu
    valid_map = np.ascontiguousarray(
        (
            in_box
            & (fi >= 0.0)
            & (fi <= n_eta - 1.0)
            & (fj >= 0.0)
            & (fj <= nx - 1.0)
        ).astype(np.uint8)
    )
    i0_map = np.ascontiguousarray(np.clip(np.floor(fi).astype(np.int32), 0, n_eta - 2))
    j0_map = np.ascontiguousarray(np.clip(np.floor(fj).astype(np.int32), 0, nx - 2))
    wi_map = np.ascontiguousarray(np.clip(fi - i0_map, 0.0, 1.0))
    wj_map = np.ascontiguousarray(np.clip(fj - j0_map, 0.0, 1.0))

    return FastShaderCache(
        i0_map=i0_map,
        j0_map=j0_map,
        wi_map=wi_map,
        wj_map=wj_map,
        valid_map=valid_map,
        dmu_dc=dmu_dc,
        dmu_dr=dmu_dr,
        deta_dc=deta_dc,
        deta_dr=deta_dr,
        parab_dist_px=parab_dist_px,
        mu_map=np.ascontiguousarray(mu_g),
        inv_dmu=1.0 / tcache.dmu,
        inv_deta=1.0 / tcache.deta,
    )


@nb.njit(parallel=True, fastmath=True)
def _shade_fast_axes(
    speed: np.ndarray,
    psi: np.ndarray,
    i0_map: np.ndarray,
    j0_map: np.ndarray,
    wi_map: np.ndarray,
    wj_map: np.ndarray,
    valid_map: np.ndarray,
    dmu_dc: np.ndarray,
    dmu_dr: np.ndarray,
    deta_dc: np.ndarray,
    deta_dr: np.ndarray,
    parab_dist_px: np.ndarray,
    mu_map: np.ndarray,
    chrome_rgb: np.ndarray,
    chrome_alpha: np.ndarray,
    inv_dmu: float,
    inv_deta: float,
    smin: float,
    smax: float,
    pmin: float,
    pmax: float,
    n_psi_levels: int,
    cmin: float,
    cmax: float,
    vir64: np.ndarray,
    has_jet: bool,
    jet_mu_lo: float,
    jet_mu_hi: float,
    out_img: np.ndarray,
    r_off: int,
) -> None:
    """Single-pass Numba parallel pixel shader for the 663x1191 axes box."""
    h_ax, w_ax = i0_map.shape
    srange = smax - smin
    inv_srange = (N_CONTOURF_LEVELS + 1.0) / srange if srange > 1.0e-15 else 0.0
    s_step = srange / (N_CONTOURF_LEVELS + 1.0)

    prange = pmax - pmin
    p_step = prange / (n_psi_levels + 1.0) if prange > 1.0e-15 else 1.0
    inv_pstep = 1.0 / p_step
    lev_p0 = pmin + p_step
    max_m = n_psi_levels - 1

    inv_crange = 64.0 / (cmax - cmin)

    # Exact calibrated Octave OpenGL AA line parameters
    line_aa = 1.005
    parab_hw = 0.348
    parab_aa = 0.666
    jet_hw = 0.85
    jet_aa = 0.70

    for r in nb.prange(h_ax):
        rr = r + r_off
        for c in range(w_ax):
            if valid_map[r, c] == 0:
                cr = 255.0
                cg = 255.0
                cb = 255.0
            else:
                i0 = i0_map[r, c]
                j0 = j0_map[r, c]
                wi = wi_map[r, c]
                wj = wj_map[r, c]
                w00 = (1.0 - wi) * (1.0 - wj)
                w01 = (1.0 - wi) * wj
                w10 = wi * (1.0 - wj)
                w11 = wi * wj

                # 1. Filled speed contourf (100 bands -> Octave viridis(64))
                sp = (
                    w00 * speed[i0, j0]
                    + w01 * speed[i0, j0 + 1]
                    + w10 * speed[i0 + 1, j0]
                    + w11 * speed[i0 + 1, j0 + 1]
                )
                bi = int(np.floor((sp - smin) * inv_srange)) - 1
                if bi < 0:
                    bval = smin
                else:
                    if bi > N_CONTOURF_LEVELS - 1:
                        bi = N_CONTOURF_LEVELS - 1
                    bval = smin + (bi + 1) * s_step
                k = int(np.floor((bval - cmin) * inv_crange))
                if k < 0:
                    k = 0
                elif k > 63:
                    k = 63
                cr = vir64[k, 0]
                cg = vir64[k, 1]
                cb = vir64[k, 2]

                # 2. Sub-pixel gradient-normalized streamline iso-contours (400 levels)
                if prange > 1.0e-15:
                    p00 = psi[i0, j0]
                    p01 = psi[i0, j0 + 1]
                    p10 = psi[i0 + 1, j0]
                    p11 = psi[i0 + 1, j0 + 1]
                    ps = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11

                    u_lev = (ps - lev_p0) * inv_pstep
                    m = int(np.floor(u_lev + 0.5))
                    if m < 0:
                        m = 0
                    elif m > max_m:
                        m = max_m
                    lval = lev_p0 + m * p_step
                    dpsi = abs(ps - lval)

                    dp_deta = ((1.0 - wj) * (p10 - p00) + wj * (p11 - p01)) * inv_deta
                    dp_dmu = ((1.0 - wi) * (p01 - p00) + wi * (p11 - p10)) * inv_dmu
                    dp_dc = dp_dmu * dmu_dc[r, c] + dp_deta * deta_dc[r, c]
                    dp_dr = dp_dmu * dmu_dr[r, c] + dp_deta * deta_dr[r, c]
                    grad_px = np.sqrt(dp_dc * dp_dc + dp_dr * dp_dr) + 1.0e-18
                    dist_px = dpsi / grad_px

                    if dist_px < line_aa:
                        alpha = 1.0 - dist_px / line_aa
                        kl = int(np.floor((lval - cmin) * inv_crange))
                        if kl < 0:
                            kl = 0
                        elif kl > 63:
                            kl = 63
                        ia = 1.0 - alpha
                        cr = ia * cr + alpha * vir64[kl, 0]
                        cg = ia * cg + alpha * vir64[kl, 1]
                        cb = ia * cb + alpha * vir64[kl, 2]

            # 3. Black parabola surface (eta = 1, linewidth=1)
            pd = parab_dist_px[r, c]
            if pd < parab_hw + parab_aa:
                pa = 1.0 if pd <= parab_hw else 1.0 - (pd - parab_hw) / parab_aa
                ipa = 1.0 - pa
                cr *= ipa
                cg *= ipa
                cb *= ipa

            # 4. Optional red synthetic jet arc (eta = 1, linewidth=2)
            if has_jet and pd < jet_hw + jet_aa:
                mu_val = mu_map[r, c]
                if jet_mu_lo <= mu_val <= jet_mu_hi:
                    ja = 1.0 if pd <= jet_hw else 1.0 - (pd - jet_hw) / jet_aa
                    ija = 1.0 - ja
                    cr = ija * cr + ja * 255.0
                    cg = ija * cg
                    cb = ija * cb

            # 5. Pre-rendered static axes chrome (borders & inward ticks)
            ca = chrome_alpha[r, c]
            if ca > 0.0:
                ica = 1.0 - ca
                cr = ica * cr + ca * chrome_rgb[r, c, 0]
                cg = ica * cg + ca * chrome_rgb[r, c, 1]
                cb = ica * cb + ca * chrome_rgb[r, c, 2]

            out_img[rr, c, 0] = np.uint8(min(255.0, max(0.0, cr + 0.5)))
            out_img[rr, c, 1] = np.uint8(min(255.0, max(0.0, cg + 0.5)))
            out_img[rr, c, 2] = np.uint8(min(255.0, max(0.0, cb + 0.5)))


def render_fields_fast(
    speed: np.ndarray,
    psi_scaled: np.ndarray,
    smin: float,
    smax: float,
    pmin: float,
    pmax: float,
    cmin: float,
    cmax: float,
    tcache: GridTransformCache,
    *,
    jet_start: int | None = None,
    jet_end: int | None = None,
    xmin: float = -20.0,
    xmax: float = 20.0,
    ymin: float = 1.0,
    ymax: float = 11.0,
) -> np.ndarray:
    """Render a 1191x881 RGB uint8 frame using the Numba pixel shader."""
    scache = get_fast_shader_cache(tcache.nx, tcache.my, tcache.n_eta, xmin, xmax, ymin, ymax)
    chrome = get_static_chrome()
    vir64, _ = get_octave_viridis_64()

    canvas = chrome.base_canvas.copy()
    has_jet = (
        jet_start is not None
        and jet_end is not None
        and 1 <= jet_start < jet_end <= tcache.nx
    )
    jet_mu_lo = float(tcache.mu_1d[jet_start - 1]) if has_jet else 0.0
    jet_mu_hi = float(tcache.mu_1d[jet_end - 1]) if has_jet else 0.0
    n_psi_levels = max(1, (tcache.nx - 1) // 2)

    _shade_fast_axes(
        speed,
        psi_scaled,
        scache.i0_map,
        scache.j0_map,
        scache.wi_map,
        scache.wj_map,
        scache.valid_map,
        scache.dmu_dc,
        scache.dmu_dr,
        scache.deta_dc,
        scache.deta_dr,
        scache.parab_dist_px,
        scache.mu_map,
        chrome.axes_rgb,
        chrome.axes_alpha,
        scache.inv_dmu,
        scache.inv_deta,
        smin,
        smax,
        pmin,
        pmax,
        n_psi_levels,
        cmin,
        cmax,
        vir64,
        has_jet,
        jet_mu_lo,
        jet_mu_hi,
        canvas,
        AXES_R_START,
    )
    return canvas


# ---------------------------------------------------------------------------
# Engine 2: Fast Cropped Vector Matplotlib (contourf + contour)
# ---------------------------------------------------------------------------


def render_fields_matplotlib(
    speed: np.ndarray,
    psi_scaled: np.ndarray,
    smin: float,
    smax: float,
    pmin: float,
    pmax: float,
    cmin: float,
    cmax: float,
    tcache: GridTransformCache,
    *,
    jet_start: int | None = None,
    jet_end: int | None = None,
) -> np.ndarray:
    """Render a 1191x881 RGB uint8 frame using cropped vector Matplotlib."""
    _, vir64_01 = get_octave_viridis_64()
    chrome = get_static_chrome()

    # Exact 100 contourf levels merged to distinct viridis(64) color transitions
    lev_s = np.linspace(smin, smax, N_CONTOURF_LEVELS + 2)[1:-1]
    cf_bounds_full = np.concatenate(([smin - 1.0e-9], lev_s, [smax + 1.0e-9]))
    cf_vals = np.concatenate(([smin], lev_s))
    cf_idx = np.clip(np.floor((cf_vals - cmin) / (cmax - cmin) * 64.0).astype(int), 0, 63)

    merged_bounds = [float(cf_bounds_full[0])]
    merged_colors = [vir64_01[cf_idx[0]]]
    for i in range(1, len(cf_idx)):
        if cf_idx[i] != cf_idx[i - 1]:
            merged_bounds.append(float(cf_bounds_full[i]))
            merged_colors.append(vir64_01[cf_idx[i]])
    merged_bounds.append(float(cf_bounds_full[-1]))

    r0, r1, c0, c1 = tcache.crop_r0, tcache.crop_r1, tcache.crop_c0, tcache.crop_c1
    sp_crop = speed[r0:r1, c0:c1]
    ps_crop = psi_scaled[r0:r1, c0:c1]

    n_psi_levels = max(1, (tcache.nx - 1) // 2)
    lev_p = np.linspace(pmin, pmax, n_psi_levels + 2)[1:-1]
    ps_lo, ps_hi = float(ps_crop.min()), float(ps_crop.max())
    lev_p_vis = lev_p[(lev_p >= ps_lo) & (lev_p <= ps_hi)]
    lp_idx = np.clip(np.floor((lev_p_vis - cmin) / (cmax - cmin) * 64.0).astype(int), 0, 63)
    lp_colors = vir64_01[lp_idx]

    W, H = CANVAS_WIDTH, CANVAS_HEIGHT
    dpi = 100.0
    # Match exact pixel centers: col = x0 - 0.5, row = H - y0 - 0.5
    x0_px = AXES_C_LEFT + 0.5
    w_px = AXES_C_RIGHT - AXES_C_LEFT
    y0_px = H - AXES_R_BOT - 0.5
    h_px = AXES_R_BOT - AXES_R_TOP

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="white")
    ax = fig.add_axes([x0_px / W, y0_px / H, w_px / W, h_px / H])
    cs = ax.contourf(
        tcache.x_crop,
        tcache.y_crop,
        sp_crop,
        levels=merged_bounds,
        colors=merged_colors,
        antialiased=True,
    )
    cs.set_edgecolor("face")
    cs.set_linewidth(0.4)

    if len(lev_p_vis) > 0:
        ax.contour(
            tcache.x_crop,
            tcache.y_crop,
            ps_crop,
            levels=lev_p_vis,
            colors=lp_colors,
            linewidths=0.72,
            linestyles="solid",
            antialiased=True,
        )

    m_b = tcache.parab_vis_mask
    ax.plot(tcache.bx[m_b], tcache.by[m_b], "k", linewidth=0.95)
    if jet_start is not None and jet_end is not None and 1 <= jet_start < jet_end <= tcache.nx:
        jsl = slice(jet_start - 1, jet_end)
        ax.plot(tcache.bx[jsl], tcache.by[jsl], "r-", linewidth=2.0)

    ax.set_xlim(X_MIN_VIEW, X_MAX_VIEW)
    ax.set_ylim(Y_MIN_VIEW, Y_MAX_VIEW)
    ax.set_axis_off()
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)

    # Composite exact pixel-matched static borders, inward ticks, and bottom labels
    a = chrome.full_alpha[:, :, None]
    out = rgb.astype(np.float64) * (1.0 - a) + chrome.full_rgb * a
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# High-level APIs: render_frame_data() and zero-I/O render_state()
# ---------------------------------------------------------------------------


def save_rgb_image(rgb: np.ndarray, output_path: Path | str, *, jpeg_quality: int = DEFAULT_JPEG_QUALITY) -> None:
    """Save an RGB uint8 image (using Octave-matched JPEG Q=75 4:2:0 for .jpg)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb)
    if out.suffix.lower() in {".jpg", ".jpeg"}:
        img.save(out, format="JPEG", quality=jpeg_quality, subsampling=2)
    else:
        img.save(out)


def render_frame_data(
    frame: CFCFrameData,
    *,
    engine: Engine = "fast",
    xmin: float = -20.0,
    xmax: float = 20.0,
    ymin: float = 1.0,
    ymax: float = 11.0,
    output_path: Path | str | None = None,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    return_timings: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Transform and render a parsed :class:`CFCFrameData` snapshot."""
    n_eta = min((frame.nx - 1) // 2 + 1, frame.psi.shape[0])
    t0 = time.perf_counter()
    tcache = get_transform_cache(frame.nx, frame.my, n_eta, xmin, xmax, ymin, ymax)
    speed, psi_scaled, smin, smax, pmin, pmax, cmin, cmax = compute_octave_fields(
        frame.psi[:n_eta], frame.u[:n_eta], frame.v[:n_eta], tcache
    )
    t1 = time.perf_counter()

    if engine == "fast":
        rgb = render_fields_fast(
            speed,
            psi_scaled,
            smin,
            smax,
            pmin,
            pmax,
            cmin,
            cmax,
            tcache,
            jet_start=frame.jet_start,
            jet_end=frame.jet_end,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
        )
    elif engine == "matplotlib":
        rgb = render_fields_matplotlib(
            speed,
            psi_scaled,
            smin,
            smax,
            pmin,
            pmax,
            cmin,
            cmax,
            tcache,
            jet_start=frame.jet_start,
            jet_end=frame.jet_end,
        )
    else:
        raise ValueError(f"Unknown engine: {engine!r} (expected 'fast' or 'matplotlib')")
    t2 = time.perf_counter()

    if output_path is not None:
        save_rgb_image(rgb, output_path, jpeg_quality=jpeg_quality)
    t3 = time.perf_counter()

    if return_timings:
        return rgb, {
            "io_ms": frame.io_seconds * 1000.0,
            "parse_ms": frame.parse_seconds * 1000.0,
            "transform_ms": (t1 - t0) * 1000.0,
            "render_ms": (t2 - t1) * 1000.0,
            "save_ms": (t3 - t2) * 1000.0,
        }
    return rgb


def render_state(
    state: FlowState,
    config: SimulationConfig,
    *,
    engine: Engine = "fast",
    output_path: Path | str | None = None,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> np.ndarray:
    """Zero-I/O render directly from an in-memory solver :class:`FlowState`.

    Plugs directly into ``dst_thomas`` / Numba / NumPy solvers without touching disk.
    ``state`` arrays have solver layout ``(Nx, My) = (config.nx + 2, config.my + 2)``.
    """
    nx, my = state.psi.shape
    n_eta = min((nx - 1) // 2 + 1, my)
    psi_slice = np.ascontiguousarray(state.psi[:, :n_eta].T, dtype=np.float64)
    u_slice = np.ascontiguousarray(state.u[:, :n_eta].T, dtype=np.float64)
    v_slice = np.ascontiguousarray(state.v[:, :n_eta].T, dtype=np.float64)

    frame = CFCFrameData(
        psi=psi_slice,
        u=u_slice,
        v=v_slice,
        omega=None,
        nx=nx,
        my=my,
        out_in=[],
        out_dp=[],
        jet_start=config.jet_start,
        jet_end=config.jet_end,
    )
    rgb = render_frame_data(
        frame,
        engine=engine,
        xmin=config.xmin,
        xmax=config.xmax,
        ymin=config.ymin,
        ymax=config.ymax,
        output_path=output_path,
        jpeg_quality=jpeg_quality,
    )
    assert isinstance(rgb, np.ndarray)
    return rgb


# ---------------------------------------------------------------------------
# Verification metrics, diff visualization, and MP4 encoding
# ---------------------------------------------------------------------------


def jpeg_roundtrip(rgb: np.ndarray, quality: int = DEFAULT_JPEG_QUALITY) -> np.ndarray:
    """Encode/decode RGB via Octave-matched JPEG Q=75 4:2:0."""
    bio = io.BytesIO()
    Image.fromarray(rgb).save(bio, format="JPEG", quality=quality, subsampling=2)
    bio.seek(0)
    return np.asarray(Image.open(bio), dtype=np.uint8)


def compute_image_metrics(
    pred_u8: np.ndarray,
    ref_u8: np.ndarray,
    *,
    interior_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute full-image RGB MAE, RMSE, PSNR (dB), SSIM, and interior-field MAE."""
    p = pred_u8.astype(np.float64)
    r = ref_u8.astype(np.float64)
    diff = p - r
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    psnr = float(20.0 * np.log10(255.0 / rmse)) if rmse > 0.0 else float("inf")

    # Standard Wang et al. (2004) SSIM (Gaussian sigma=1.5, 11x11 window, per-channel mean)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_channels = []
    for ch in range(3):
        x = p[:, :, ch]
        y = r[:, :, ch]
        ux = gaussian_filter(x, sigma=1.5, truncate=3.5)
        uy = gaussian_filter(y, sigma=1.5, truncate=3.5)
        uxx = gaussian_filter(x * x, sigma=1.5, truncate=3.5)
        uyy = gaussian_filter(y * y, sigma=1.5, truncate=3.5)
        uxy = gaussian_filter(x * y, sigma=1.5, truncate=3.5)
        vx = np.maximum(0.0, uxx - ux * ux)
        vy = np.maximum(0.0, uyy - uy * uy)
        vxy = uxy - ux * uy
        ssim_map = ((2.0 * ux * uy + c1) * (2.0 * vxy + c2)) / (
            (ux * ux + uy * uy + c1) * (vx + vy + c2)
        )
        ssim_channels.append(float(np.mean(ssim_map[5:-5, 5:-5])))

    out = {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "psnr_db": round(psnr, 3),
        "ssim": round(float(np.mean(ssim_channels)), 6),
    }
    if interior_mask is not None:
        out["interior_field_mae"] = round(float(np.mean(np.abs(diff[interior_mask]))), 4)
    return out


def compute_non_contour_interior_mask(
    psi_scaled: np.ndarray,
    pmin: float,
    pmax: float,
    tcache: GridTransformCache,
    *,
    xmin: float = -20.0,
    xmax: float = 20.0,
    ymin: float = 1.0,
    ymax: float = 11.0,
) -> np.ndarray:
    """Return boolean mask (881, 1191) of fluid interior pixels >= 3 px away from contours/wall/ticks."""
    scache = get_fast_shader_cache(tcache.nx, tcache.my, tcache.n_eta, xmin, xmax, ymin, ymax)
    mask = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH), dtype=bool)
    i0, j0 = scache.i0_map, scache.j0_map
    wi, wj = scache.wi_map, scache.wj_map
    p00 = psi_scaled[i0, j0]
    p01 = psi_scaled[i0, j0 + 1]
    p10 = psi_scaled[i0 + 1, j0]
    p11 = psi_scaled[i0 + 1, j0 + 1]
    ps = (1.0 - wi) * (1.0 - wj) * p00 + (1.0 - wi) * wj * p01 + wi * (1.0 - wj) * p10 + wi * wj * p11

    n_psi = max(1, (tcache.nx - 1) // 2)
    p_step = (pmax - pmin) / (n_psi + 1.0)
    lev_p0 = pmin + p_step
    m = np.clip(np.floor((ps - lev_p0) / p_step + 0.5).astype(np.int64), 0, n_psi - 1)
    dpsi = np.abs(ps - (lev_p0 + m * p_step))
    dp_deta = ((1.0 - wj) * (p10 - p00) + wj * (p11 - p01)) * scache.inv_deta
    dp_dmu = ((1.0 - wi) * (p01 - p00) + wi * (p11 - p10)) * scache.inv_dmu
    dp_dc = dp_dmu * scache.dmu_dc + dp_deta * scache.deta_dc
    dp_dr = dp_dmu * scache.dmu_dr + dp_deta * scache.deta_dr
    dist_px = dpsi / (np.hypot(dp_dc, dp_dr) + 1.0e-18)

    ax_mask = (scache.valid_map == 1) & (scache.parab_dist_px >= 4.0) & (dist_px >= 3.0)
    # Exclude border & inward tick regions
    ax_mask[:14, :] = False
    ax_mask[-14:, :] = False
    ax_mask[:, :14] = False
    ax_mask[:, -14:] = False
    mask[AXES_R_START:AXES_R_END, :] = ax_mask
    return mask


def save_diff_and_side_by_side(
    pred_u8: np.ndarray,
    ref_u8: np.ndarray,
    diff_path: Path,
    side_by_side_path: Path | None = None,
    *,
    amplify: int = 5,
) -> None:
    """Save amplified |pred - ref| diff image and optional side-by-side comparison."""
    diff_path.parent.mkdir(parents=True, exist_ok=True)
    diff_amp = np.clip(np.abs(pred_u8.astype(np.int32) - ref_u8.astype(np.int32)) * amplify, 0, 255).astype(
        np.uint8
    )
    Image.fromarray(diff_amp).save(diff_path)
    if side_by_side_path is not None:
        # 2x2 grid or 3-panel horizontal strip: [Ref | Pred | 5x Diff]
        sep = np.full((CANVAS_HEIGHT, 4, 3), 200, dtype=np.uint8)
        strip = np.concatenate([ref_u8, sep, pred_u8, sep, diff_amp], axis=1)
        Image.fromarray(strip).save(side_by_side_path)


def encode_mp4(frame_paths: Sequence[Path], mp4_path: Path, *, fps: int = 15) -> bool:
    """Encode ordered JPEG/PNG frames into an H.264 MP4 movie via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not frame_paths:
        return False
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    # Use concat demuxer so arbitrary frame names work cleanly, and pad 1191x881
    # by 1px to 1192x882 since yuv420p requires even dimensions.
    list_file = mp4_path.with_suffix(".ffconcat")
    duration = 1.0 / max(1, fps)
    lines = ["ffconcat version 1.0"]
    for fp in frame_paths:
        lines.append(f"file '{fp.resolve()}'")
        lines.append(f"duration {duration:.6f}")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white",
                "-r",
                str(fps),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "16",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ],
            check=True,
        )
        return True
    finally:
        if list_file.exists():
            list_file.unlink()


# ---------------------------------------------------------------------------
# CLI & Benchmark Suite
# ---------------------------------------------------------------------------


def warmup_jit(nx: int = 801, my: int = 1601) -> None:
    """Compile all Numba kernels on a tiny dummy array prior to timing."""
    dummy_line = (b"         0.00000000000000E+000" * 4) + b"\r\n"
    _ = _parse_fixed_e_rows(np.frombuffer(dummy_line * 2, dtype=np.uint8), 0, 2, 4, len(dummy_line), 30)
    n_eta = min((nx - 1) // 2 + 1, my)
    tcache = get_transform_cache(nx, my, n_eta)
    z = np.zeros((n_eta, nx), dtype=np.float64)
    z[1, 1] = 1.0
    sp, ps, smin, smax, pmin, pmax, cmin, cmax = compute_octave_fields(z, z, z, tcache)
    _ = render_fields_fast(sp, ps, smin, smax, pmin, pmax, cmin, cmax, tcache)


def run_benchmark_and_export(
    input_path: Path,
    output_dir: Path,
    ref_dir: Path,
    *,
    fps: int = 15,
    render_movie_engine: Engine = "fast",
) -> dict:
    """Run full pixel-match verification on frames 1-3, benchmark both engines, and export all 9 frames + MP4."""
    output_dir.mkdir(parents=True, exist_ok=True)
    kind, members, base_name = list_cfc_sequence(input_path)
    print(f"Discovered {len(members)} snapshots ({kind}): base={base_name}", flush=True)

    warmup_jit(801, 1601)

    def _load(member: str, viz_only: bool = True) -> CFCFrameData:
        if kind == "zip":
            return load_cfc_from_zip(zf, member, viz_only=viz_only)
        return load_cfc_file(member, viz_only=viz_only)

    zf = zipfile.ZipFile(input_path, "r") if kind == "zip" else None
    try:
        # 1. Measure full 154MB ASCII parse time vs viz-slice parse time on Frame 1
        f1_full = _load(members[0], viz_only=False)
        f1_viz = _load(members[0], viz_only=True)
        # Also benchmark disk memmap parse by writing/checking or pure buffer parse
        full_parse_ms = f1_full.parse_seconds * 1000.0
        viz_parse_ms = f1_viz.parse_seconds * 1000.0
        zip_io_ms = f1_viz.io_seconds * 1000.0
        print(
            f"Parse benchmark (154 MB): zip_inflate={zip_io_ms:.1f}ms, "
            f"full_4fields_parse={full_parse_ms:.2f}ms, viz_slice_parse={viz_parse_ms:.2f}ms",
            flush=True,
        )

        # 2. Verify zero-I/O render_state(FlowState, SimulationConfig) matches bit-identically!
        st1 = f1_full.to_flow_state()
        cfg1 = SimulationConfig(
            nx=f1_full.nx - 2,
            my=f1_full.my - 2,
            reynolds=f1_full.out_dp[0] if f1_full.out_dp else 1400.0,
            circulation=1.0,
            dt=0.0003,
            tolerance=1.0e-5,
            boundary_layers=f1_full.out_in[4] if len(f1_full.out_in) > 4 else 80,
        )
        rgb_from_state = render_state(st1, cfg1, engine="fast")
        rgb_from_frame = render_frame_data(f1_viz, engine="fast")
        assert isinstance(rgb_from_frame, np.ndarray)
        state_max_diff = int(np.max(np.abs(rgb_from_state.astype(np.int32) - rgb_from_frame.astype(np.int32))))
        print(f"Zero-I/O render_state() vs file render max RGB diff: {state_max_diff}", flush=True)

        # 3. Verify reference Octave JPGs (_1.jpg, _2.jpg, _3.jpg) with BOTH engines.
        # Note: In the 2019 archive, Octave was run with file_count=2, so _1.jpg = P001,
        # _2.jpg = P002, and _3.jpg = final unnumbered snapshot (k=900,000, members[-1])!
        # We verify each reference JPG against its true matching snapshot (auto-detected
        # if final matches _N.jpg under Octave's file_number > file_count rule).
        ref_files = sorted(
            ref_dir.glob(f"{base_name}_*.jpg"),
            key=lambda p: int(p.stem.rsplit("_", 1)[1]),
        )
        verification: dict[str, dict] = {"fast": {}, "matplotlib": {}}
        timings_acc: dict[str, list[dict[str, float]]] = {"fast": [], "matplotlib": []}
        ref_mapping_notes: dict[str, str] = {}

        for ref_path in ref_files:
            ref_idx = int(ref_path.stem.rsplit("_", 1)[1])
            ref_u8 = np.asarray(Image.open(ref_path), dtype=np.uint8)
            cand_member = members[ref_idx - 1]
            frame = f1_viz if ref_idx == 1 else _load(cand_member, viz_only=True)

            # Check if ref_path is the last reference file generated by Octave's
            # `if file_number > file_count: file = file_base_name` (final snapshot).
            if ref_idx == len(ref_files) and len(members) > len(ref_files):
                final_frame = _load(members[-1], viz_only=True)
                rgb_pos = jpeg_roundtrip(render_frame_data(frame, engine="fast"))  # type: ignore[arg-type]
                rgb_fin = jpeg_roundtrip(render_frame_data(final_frame, engine="fast"))  # type: ignore[arg-type]
                if compute_image_metrics(rgb_fin, ref_u8)["psnr_db"] > compute_image_metrics(rgb_pos, ref_u8)["psnr_db"] + 3.0:
                    frame = final_frame
                    cand_member = members[-1]
            ref_mapping_notes[ref_path.name] = Path(cand_member).name

            tcache = get_transform_cache(frame.nx, frame.my, frame.psi.shape[0])
            _, psi_sc, _, _, pmin, pmax, _, _ = compute_octave_fields(frame.psi, frame.u, frame.v, tcache)
            int_mask = compute_non_contour_interior_mask(psi_sc, pmin, pmax, tcache)

            for eng in ("fast", "matplotlib"):
                out_jpg = output_dir / f"verify_{eng}_{ref_idx}.jpg"
                rgb, tm = render_frame_data(frame, engine=eng, output_path=out_jpg, return_timings=True)
                assert isinstance(rgb, np.ndarray)
                n_rep = 10 if eng == "fast" else 3
                rep_t_tr, rep_t_rn = [], []
                for _ in range(n_rep):
                    _, t_rep = render_frame_data(frame, engine=eng, return_timings=True)
                    rep_t_tr.append(t_rep["transform_ms"])
                    rep_t_rn.append(t_rep["render_ms"])
                tm["transform_ms"] = float(np.median(rep_t_tr))
                tm["render_ms"] = float(np.median(rep_t_rn))
                timings_acc[eng].append(tm)

                pred_jpg = np.asarray(Image.open(out_jpg), dtype=np.uint8)
                metrics_jpg = compute_image_metrics(pred_jpg, ref_u8, interior_mask=int_mask)
                metrics_raw = compute_image_metrics(rgb, ref_u8, interior_mask=int_mask)
                verification[eng][f"ref_{ref_idx}"] = {
                    "ref_jpg": ref_path.name,
                    "source_snapshot": Path(cand_member).name,
                    "timestep_k": frame.out_in[2] if len(frame.out_in) > 2 else None,
                    "jpg_vs_ref": metrics_jpg,
                    "raw_vs_ref": metrics_raw,
                    "timings_ms": {k: round(v, 3) for k, v in tm.items()},
                }
                save_diff_and_side_by_side(
                    pred_jpg,
                    ref_u8,
                    output_dir / f"diff5_{eng}_{ref_idx}.png",
                    output_dir / f"compare_{eng}_{ref_idx}.png" if ref_idx == 1 else None,
                )
                print(
                    f"  Ref _{ref_idx}.jpg <-> {Path(cand_member).name:22s} [{eng:10s}] | "
                    f"JPG: MAE={metrics_jpg['mae']:.3f}, RMSE={metrics_jpg['rmse']:.3f}, "
                    f"PSNR={metrics_jpg['psnr_db']:.2f}dB, SSIM={metrics_jpg['ssim']:.5f}, "
                    f"int_MAE={metrics_jpg['interior_field_mae']:.3f} | "
                    f"RAW: MAE={metrics_raw['mae']:.3f}, PSNR={metrics_raw['psnr_db']:.2f}dB | "
                    f"transform={tm['transform_ms']:.2f}ms, render={tm['render_ms']:.2f}ms",
                    flush=True,
                )

        # 4. Render all 9 frames + encode MP4 movie
        movie_frames: list[Path] = []
        t_all0 = time.perf_counter()
        all_timings = []
        for idx, member in enumerate(members, start=1):
            frame = f1_viz if idx == 1 else _load(member, viz_only=True)
            out_path = output_dir / f"{base_name}_{idx}.jpg"
            _, tm = render_frame_data(
                frame,
                engine=render_movie_engine,
                output_path=out_path,
                return_timings=True,
            )
            movie_frames.append(out_path)
            all_timings.append(tm)
        t_all1 = time.perf_counter()

        mp4_path = output_dir / f"{base_name}.mp4"
        t_enc0 = time.perf_counter()
        mp4_ok = encode_mp4(movie_frames, mp4_path, fps=fps)
        t_enc1 = time.perf_counter()
        print(
            f"Rendered all {len(movie_frames)} frames ({render_movie_engine}) in {t_all1 - t_all0:.2f}s; "
            f"MP4 encoded={mp4_ok} ({t_enc1 - t_enc0:.2f}s) -> {mp4_path}",
            flush=True,
        )
    finally:
        if zf is not None:
            zf.close()

    # Summarize averages & speedups vs legacy Octave (360-480 s/frame, ~420 s/frame midpoint)
    def _avg_metrics(eng: str, key: str) -> dict[str, float]:
        recs = [v[key] for v in verification[eng].values()]
        return {
            m: round(float(np.mean([r[m] for r in recs])), 4 if m != "ssim" else 6)
            for m in ("mae", "rmse", "psnr_db", "ssim", "interior_field_mae")
        }

    fast_render_ms = float(np.mean([t["render_ms"] for t in timings_acc["fast"]]))
    mpl_render_ms = float(np.mean([t["render_ms"] for t in timings_acc["matplotlib"]]))
    transform_ms = float(np.mean([t["transform_ms"] for t in timings_acc["fast"]]))
    save_ms = float(np.mean([t["save_ms"] for t in timings_acc["fast"]]))

    # End-to-end per-frame times:
    # (a) from zip (inflate + parse + transform + render + jpg save)
    fast_e2e_zip_s = (zip_io_ms + viz_parse_ms + transform_ms + fast_render_ms + save_ms) / 1000.0
    mpl_e2e_zip_s = (zip_io_ms + viz_parse_ms + transform_ms + mpl_render_ms + save_ms) / 1000.0
    # (b) in-memory solver zero-I/O (transform + render)
    fast_inmem_s = (transform_ms + fast_render_ms) / 1000.0
    mpl_inmem_s = (transform_ms + mpl_render_ms) / 1000.0

    octave_low_s, octave_mid_s, octave_high_s = 360.0, 420.0, 480.0
    summary = {
        "input_archive": str(input_path),
        "reference_dir": str(ref_dir),
        "output_dir": str(output_dir),
        "frames_rendered": len(movie_frames),
        "mp4_path": str(mp4_path) if mp4_ok else None,
        "mp4_encode_seconds": round(t_enc1 - t_enc0, 3),
        "zero_io_render_state_max_rgb_diff": state_max_diff,
        "reference_snapshot_mapping": ref_mapping_notes,
        "timings": {
            "zip_inflate_154mb_ms": round(zip_io_ms, 2),
            "ascii_parse_full_154mb_ms": round(full_parse_ms, 2),
            "ascii_parse_viz_slice_ms": round(viz_parse_ms, 2),
            "transform_and_speed_ms": round(transform_ms, 3),
            "render_fast_numba_ms": round(fast_render_ms, 3),
            "render_matplotlib_ms": round(mpl_render_ms, 2),
            "jpeg_save_ms": round(save_ms, 2),
            "fast_fps_render_only": round(1000.0 / fast_render_ms, 1),
            "fast_fps_in_memory_total": round(1000.0 / (transform_ms + fast_render_ms), 1),
            "matplotlib_fps_render_only": round(1000.0 / mpl_render_ms, 1),
            "fast_e2e_from_zip_s": round(fast_e2e_zip_s, 4),
            "matplotlib_e2e_from_zip_s": round(mpl_e2e_zip_s, 4),
            "all_9_frames_wall_s": round(t_all1 - t_all0, 3),
        },
        "speedup_vs_octave": {
            "octave_baseline_s_per_frame": [octave_low_s, octave_high_s],
            "fast_e2e_zip_speedup_range": [
                round(octave_low_s / fast_e2e_zip_s, 1),
                round(octave_high_s / fast_e2e_zip_s, 1),
            ],
            "fast_e2e_zip_speedup_mid": round(octave_mid_s / fast_e2e_zip_s, 1),
            "fast_in_memory_speedup_mid": round(octave_mid_s / fast_inmem_s, 1),
            "matplotlib_e2e_zip_speedup_mid": round(octave_mid_s / mpl_e2e_zip_s, 1),
            "matplotlib_in_memory_speedup_mid": round(octave_mid_s / mpl_inmem_s, 1),
        },
        "pixel_match_summary": {
            "fast": {
                "mean_jpg_vs_ref": _avg_metrics("fast", "jpg_vs_ref"),
                "mean_raw_vs_ref": _avg_metrics("fast", "raw_vs_ref"),
            },
            "matplotlib": {
                "mean_jpg_vs_ref": _avg_metrics("matplotlib", "jpg_vs_ref"),
                "mean_raw_vs_ref": _avg_metrics("matplotlib", "raw_vs_ref"),
            },
        },
        "per_frame_verification": verification,
    }

    bench_path = output_dir / "viz_benchmark.json"
    bench_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved benchmark metrics -> {bench_path}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/Users/thorn/Downloads/CFC-20261201T234158Z-1-001.zip"),
        help="Path to CFC .zip archive, directory of Fortran outputs, or single raw file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build/cfc_viz_port"),
        help="Directory for rendered frames, diff images, benchmark JSON, and MP4",
    )
    parser.add_argument(
        "--engine",
        choices=("fast", "matplotlib"),
        default="fast",
        help="Rendering engine: 'fast' (Numba pixel shader) or 'matplotlib' (cropped vector)",
    )
    parser.add_argument("--fps", type=int, default=15, help="Output MP4 frame rate (Octave/MATLAB default: 15)")
    parser.add_argument("--no-movie", action="store_true", help="Skip MP4 encoding")
    parser.add_argument(
        "--verify-dir",
        type=Path,
        default=None,
        help="Directory containing Octave reference JPGs for full verification + benchmark",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run full verification on both engines, render all 9 frames + MP4, and save viz_benchmark.json",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=None,
        help="Optional 1-based frame indices to render (default: all discovered frames)",
    )
    args = parser.parse_args(argv)

    if args.benchmark:
        ref_dir = args.verify_dir or Path("build/cfc_archive")
        run_benchmark_and_export(
            args.input,
            args.output_dir,
            ref_dir,
            fps=args.fps,
            render_movie_engine=args.engine,
        )
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    kind, members, base_name = list_cfc_sequence(args.input)
    if args.engine == "fast":
        warmup_jit(801, 1601)

    selected = (
        [(i, members[i - 1]) for i in args.frames if 1 <= i <= len(members)]
        if args.frames
        else list(enumerate(members, start=1))
    )
    zf = zipfile.ZipFile(args.input, "r") if kind == "zip" else None
    out_paths: list[Path] = []
    try:
        for idx, member in selected:
            frame = load_cfc_from_zip(zf, member, viz_only=True) if zf is not None else load_cfc_file(member, viz_only=True)
            out_path = args.output_dir / f"{base_name}_{idx}.jpg"
            _, tm = render_frame_data(frame, engine=args.engine, output_path=out_path, return_timings=True)
            out_paths.append(out_path)
            print(
                f"Frame {idx}/{len(members)} ({Path(member).name}) -> {out_path} "
                f"[io={tm['io_ms']:.1f}ms parse={tm['parse_ms']:.1f}ms "
                f"xform={tm['transform_ms']:.2f}ms render={tm['render_ms']:.2f}ms]",
                flush=True,
            )
    finally:
        if zf is not None:
            zf.close()

    if not args.no_movie and len(out_paths) > 1:
        mp4_path = args.output_dir / f"{base_name}.mp4"
        ok = encode_mp4(out_paths, mp4_path, fps=args.fps)
        print(f"MP4 movie ({'ok' if ok else 'skipped'}): {mp4_path}", flush=True)


if __name__ == "__main__":
    main()
