"""Backend for graphene FET mobility: load .data CSV, compute R/G/Sigma, linear fit, mobility."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

EPS0 = 8.854e-12  # F/m


def _fmean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def linear_regression(
    xs: Sequence[float], ys: Sequence[float]
) -> Optional[Tuple[float, float, float]]:
    """Return (slope, intercept, r2) or None."""
    n = len(xs)
    if n < 2:
        return None
    mx = _fmean(xs)
    my = _fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    yhat = [slope * x + intercept for x in xs]
    ss_res = sum((y - yh) ** 2 for y, yh in zip(ys, yhat))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return slope, intercept, r2


def read_fet_data(path: Path) -> List[Dict[str, Any]]:
    """Read FourProbeFET .data CSV; return list of dicts with Vds, Id, Vg, Direction, etc."""
    rows: List[Dict[str, Any]] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "SourceDrainVoltage",
            "SourceDrainCurrent",
            "GateVoltage",
            "GateCurrent",
            "ProbeVoltage",
            "Direction",
            "Timestamp",
        }
        if not required.issubset(set(reader.fieldnames or [])):
            missing = sorted(required.difference(set(reader.fieldnames or [])))
            raise ValueError(f"Missing columns in {path}: {missing}")
        for r in reader:
            rows.append(
                {
                    "Vds": float(r["SourceDrainVoltage"]),
                    "Id": float(r["SourceDrainCurrent"]),
                    "Vg": float(r["GateVoltage"]),
                    "Ig": float(r["GateCurrent"]),
                    "Vprobe": float(r["ProbeVoltage"]),
                    "Direction": int(float(r["Direction"])),
                    "Timestamp": float(r["Timestamp"]),
                }
            )
    return rows


def default_label(path: Path) -> str:
    """Device folder name: for .../date/DEVICE/data/file.data return DEVICE."""
    parts = Path(path).resolve().parts
    if len(parts) >= 3:
        return parts[-3]
    return Path(path).stem


def compute_r_g_sigma(rows: List[Dict[str, Any]]) -> Dict[int, Dict[str, List[float]]]:
    """Per-direction Vg, R, G (Sigma). R = |Vds/Id|, G = 1/R."""
    dir_data: Dict[int, Dict[str, List[float]]] = {}
    directions = sorted(set(r["Direction"] for r in rows))
    for d in directions:
        idx = [i for i, r in enumerate(rows) if r["Direction"] == d]
        vg = [rows[i]["Vg"] for i in idx]
        vds = [rows[i]["Vds"] for i in idx]
        id_ = [rows[i]["Id"] for i in idx]
        vds_abs = abs(vds[0]) if vds else 0.0
        r_ = [vds_abs / max(abs(i), 1e-18) for i in id_]
        g_ = [1.0 / x for x in r_]
        dir_data[d] = {"Vg": vg, "R": r_, "G": g_, "Vds_abs": vds_abs}
    return dir_data


def dirac_v(rows: List[Dict[str, Any]]) -> float:
    """Gate voltage at minimum |Id| (over all rows)."""
    if not rows:
        return float("nan")
    i_min = min(range(len(rows)), key=lambda i: abs(rows[i]["Id"]))
    return rows[i_min]["Vg"]


def linear_fit_vg_range(
    vg: Sequence[float],
    g: Sequence[float],
    vg_min: float,
    vg_max: float,
) -> Optional[Tuple[float, float, float, List[float], List[float]]]:
    """Fit G = m*Vg + b in [vg_min, vg_max]. Return (slope, intercept, r2, vg_fit, g_fit) or None."""
    idx = [i for i, v in enumerate(vg) if vg_min <= v <= vg_max]
    if len(idx) < 2:
        return None
    x = [vg[i] for i in idx]
    y = [g[i] for i in idx]
    fit = linear_regression(x, y)
    if fit is None:
        return None
    slope, intercept, r2 = fit
    x_fit = sorted(x)
    y_fit = [slope * xx + intercept for xx in x_fit]
    return slope, intercept, r2, x_fit, y_fit


def cox_si(tox_nm: float, eps_r: float = 3.9) -> float:
    """Oxide capacitance per area in F/m^2."""
    tox_m = tox_nm * 1e-9
    return EPS0 * eps_r / tox_m


def mobility_cm2_vs(
    slope_g: float,
    L_um: float,
    W_um: float,
    tox_nm: float,
    eps_r: float = 3.9,
) -> float:
    """Mobility from G(Vg) slope: mu = (L/(W*Cox))*|m|, result in cm^2/Vs."""
    L_m = L_um * 1e-6
    W_m = W_um * 1e-6
    cox = cox_si(tox_nm, eps_r)
    mu_m2_vs = (L_m / (W_m * cox)) * abs(slope_g)
    return mu_m2_vs * 1e4


def fit_range_branch(dirac_v: float, vg_min: float, vg_max: float) -> str:
    """Return 'hole' if fit range is mostly below Dirac, else 'electron'."""
    mid = (vg_min + vg_max) / 2
    return "hole" if mid < dirac_v else "electron"
