#!/usr/bin/env python3
"""Физические модели динамики галактик, априорные распределения, функции правдоподобия
и оценка байесовской очевидности (evidence ln Z) методом Importance Sampling со
смесью Стьюдента (проверкой ESS) и методом Лапласа.

Модели (на одних и тех же галактиках и данных SPARC):
  - NFW-DM14:   гало NFW + космологический приор Dutton & Macciò (2014) на c200(M200)
  - NFW-free:   гало NFW со свободным c200 (проверка отклонений от ΛCDM-соотношения)
  - Burkert:    кернированное гало Burkert (1995) (проверка проблемы cusp-core)
  - MOND-MLS:   изолированный MOND, функция RAR McGaugh-Lelli-Schombert (2016)
  - MOND-Simp:  изолированный MOND, Simple-функция (предел e=0 у Chae et al. 2020)
  - MOND-MLS-free-a0 / MOND-Simp-free-a0: индивидуальное a0 на галактику
  - EFE-env:    1D радиальная Simple-аппроксимация AQUAL EFE (Chae et al. 2020, ур. 5-6) с фиксированным межгрупповым полем из Tully (2015)
  - EFE-free:   1D радиальная Simple-аппроксимация AQUAL EFE со свободным внешним полем e на галактику

Примечания по физическим допущениям:
  - nu_efe_chae2020 реализует 1D радиальную формулу для Simple-функции mu(x)=x/(1+x),
    а не 3D усреднённый по углу AQUAL/QUMOND и не MLS/RAR-интерполяцию.
  - Точки с V_bar^2 < 0 (например, 2 точки в UGC01281 при фидуциальном M/L из-за
    отрицательного вклада впадин распределения газа HI) обнуляются через max(vbar2/R, 0)
    в ускорении MOND/EFE.
  - По умолчанию используется стандартный усечённый гауссовский приор на ln(Upsilon)
    с шириной 0.1 dex; для проверки чувствительности к экстремальным хвостам (напр. IC2574)
    поддерживаются более широкий (ups_sigma_dex) и робастный Student-t (ups_student_df) приоры.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
import astropy.units as u
from astropy.constants import G as G_CONST, M_sun

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ROTMOD_DIR = DATA_DIR / "rotmod"

# Точные физические константы из astropy
# 1 (km/s)^2 / kpc в m/s^2
ACC_CONV = ((1.0 * (u.km / u.s) ** 2) / (1.0 * u.kpc)).to(u.m / u.s ** 2).value
# G в единицах kpc * (km/s)^2 / Msun
G_KPC = G_CONST.to(u.kpc * (u.km / u.s) ** 2 / u.M_sun).value
# Критическая плотность Вселенной (Planck 2014, h=0.671, совместимо с Dutton & Macciò 2014)
H_DM14 = 0.671
H0_DM14 = 100.0 * H_DM14  # km/s/Mpc
RHO_CRIT_KPC = (
    3.0 * (H0_DM14 * u.km / u.s / u.Mpc) ** 2 / (8.0 * np.pi * G_CONST)
).to(u.M_sun / u.kpc ** 3).value

# Априоры нуисанс-параметров (Li et al. 2018; Lelli et al. 2016; Schombert et al. 2019)
LOG_UPS_DISK_MU = np.log(0.5)
LOG_UPS_BUL_MU = np.log(0.7)
LOG_UPS_SIGMA = 0.1 * np.log(10.0)  # 0.1 dex

# Границы плоских приоров
LOG10_M200_BOUNDS = (9.0, 14.5)
LOG10_C200_BOUNDS = (0.1, 2.5)
DM14_SCATTER = 0.11  # dex

LOG10_RHO0_BUR_BOUNDS = (4.5, 10.5)  # Msun / kpc^3
LOG10_R0_BUR_BOUNDS = (-0.5, 2.5)    # kpc

LOG10_A0_BOUNDS = (-11.5, -8.5)      # m / s^2
LOG10_E_BOUNDS = (-4.0, 0.5)         # e = g_ext / a0

# Фиксированные значения по умолчанию (перезаписываются глобальной подгонкой)
A0_DEFAULT_MLS = 1.2e-10
A0_DEFAULT_SIMPLE = 1.2e-10


@dataclass
class GalaxyData:
    name: str
    T: int
    D0: float
    e_D: float
    f_D: int
    inc0_deg: float
    e_inc_deg: float
    L36: float
    Reff: float
    SBeff: float
    Rdisk: float
    SBdisk: float
    MHI: float
    Vflat: float
    e_Vflat: float
    Q: int
    has_bulge: bool
    eN_tg_050: float
    eN_2m_050: float
    e_dyn_tg_050: float
    host_Nmb: int
    is_UMa: bool
    R0: np.ndarray
    Vobs0: np.ndarray
    e_Vobs0: np.ndarray
    Vgas0: np.ndarray
    Vdisk0: np.ndarray
    Vbul0: np.ndarray
    SBdisk_r: np.ndarray
    SBbul_r: np.ndarray

    @property
    def npts(self) -> int:
        return len(self.R0)

    @property
    def sin_i0(self) -> float:
        return float(np.sin(np.deg2rad(self.inc0_deg)))


def load_sparc_sample(
    quality_allowed: tuple[int, ...] = (1, 2),
    min_inc_deg: float = 30.0,
    min_npts: int = 8,
) -> list[GalaxyData]:
    t1 = pd.read_csv(DATA_DIR / "sparc_table1_parsed.csv")
    env = pd.read_csv(DATA_DIR / "sparc_environment.csv")
    meta = t1.merge(env, on="Galaxy", how="left", suffixes=("", "_env"))

    galaxies: list[GalaxyData] = []
    for _, row in meta.iterrows():
        if int(row["Q"]) not in quality_allowed:
            continue
        if float(row["Inc"]) < min_inc_deg:
            continue
        rf = ROTMOD_DIR / f"{row['Galaxy']}_rotmod.dat"
        if not rf.exists():
            continue
        lines = [
            l.strip() for l in rf.read_text(encoding="utf-8", errors="replace").splitlines()
            if l.strip() and not l.strip().startswith("#")
        ]
        if len(lines) < min_npts:
            continue
        arr = np.array([[float(x) for x in l.split()[:8]] for l in lines], dtype=float)
        R0, Vobs0, e_Vobs0, Vgas0, Vdisk0, Vbul0, sbd, sbb = arr.T
        has_bul = bool(np.any(np.abs(Vbul0) > 0.0))
        galaxies.append(GalaxyData(
            name=str(row["Galaxy"]),
            T=int(row["T"]),
            D0=float(row["D"]),
            e_D=float(row["e_D"]),
            f_D=int(row["f_D"]),
            inc0_deg=float(row["Inc"]),
            e_inc_deg=float(row["e_Inc"]),
            L36=float(row["L36"]),
            Reff=float(row["Reff"]),
            SBeff=float(row["SBeff"]),
            Rdisk=float(row["Rdisk"]),
            SBdisk=float(row["SBdisk"]),
            MHI=float(row["MHI"]),
            Vflat=float(row["Vflat"]),
            e_Vflat=float(row["e_Vflat"]),
            Q=int(row["Q"]),
            has_bulge=has_bul,
            eN_tg_050=float(row["eN_tg_050"]) if np.isfinite(row["eN_tg_050"]) else 0.0,
            eN_2m_050=float(row["eN_2m_050"]) if np.isfinite(row["eN_2m_050"]) else 0.0,
            e_dyn_tg_050=float(row["e_dyn_tg_050"]) if np.isfinite(row["e_dyn_tg_050"]) else 0.0,
            host_Nmb=int(row["host_Nmb"]) if np.isfinite(row["host_Nmb"]) else 1,
            is_UMa=bool(row["is_UMa"]),
            R0=R0, Vobs0=Vobs0, e_Vobs0=e_Vobs0,
            Vgas0=Vgas0, Vdisk0=Vdisk0, Vbul0=Vbul0,
            SBdisk_r=sbd, SBbul_r=sbb,
        ))
    return galaxies


# === Физические функции ===

def eN_to_e_simple(eN: np.ndarray | float) -> np.ndarray | float:
    """Перевод ньютоновского внешнего поля e_N = g_{Ne}/a0 в полное поле MOND
    e = g_ext/a0 для Simple-функции mu(e) = e / (1 + e): e*mu(e) = e_N.
    """
    return 0.5 * (eN + np.sqrt(eN * eN + 4.0 * eN))


def nu_mls(z: np.ndarray) -> np.ndarray:
    """Интерполяционная функция RAR (McGaugh, Lelli & Schombert 2016)."""
    sz = np.sqrt(np.maximum(z, 1e-30))
    denom = -np.expm1(-sz)
    return 1.0 / np.maximum(denom, 1e-30)


def nu_simple(z: np.ndarray) -> np.ndarray:
    """Simple интерполяционная функция MOND (предел e=0 у Chae et al. 2020)."""
    zc = np.maximum(z, 1e-30)
    return 0.5 + np.sqrt(0.25 + 1.0 / zc)


def nu_efe_chae2020(z: np.ndarray, e: float | np.ndarray) -> np.ndarray:
    """Аналитическая 1D радиальная Simple-аппроксимация AQUAL EFE (Chae et al. 2020,
    ApJ 904, 51, ур. 5-6; также Famaey & McGaugh 2012, ур. 59).
    Точно решает (x + e)*mu_Simple(x + e) - e*mu_Simple(e) = z при mu(w)=w/(1+w),
    где e = g_ext / a0 (полное внешнее ускорение в единицах a0).
    Ограничение: не учитывает 3D угловую геометрию (QUMOND/AQUAL) и отличие MLS от Simple.
    """
    zc = np.maximum(z, 1e-30)
    A_e = e * (1.0 + 0.5 * e) / (1.0 + e)
    B_e = 1.0 + e
    term = 0.5 - A_e / zc
    return term + np.sqrt(term * term + B_e / zc)


def v_bar_sq(g: GalaxyData, delta_D: float, ups_d: float, ups_b: float) -> np.ndarray:
    """Квадрат барионной круговой скорости с сохранением знаков вклада газа/диска/балджа."""
    vg2 = np.sign(g.Vgas0) * (g.Vgas0 ** 2)
    vd2 = np.sign(g.Vdisk0) * (g.Vdisk0 ** 2)
    vb2 = np.sign(g.Vbul0) * (g.Vbul0 ** 2)
    return delta_D * (vg2 + ups_d * vd2 + ups_b * vb2)


def dm14_log10_c200(log10_M200: float | np.ndarray) -> float | np.ndarray:
    """Соотношение масса-концентрация Dutton & Macciò (2014) для NFW (Planck, z=0)."""
    return 0.905 - 0.101 * (log10_M200 - (12.0 - np.log10(H_DM14)))


def v_nfw_sq(R_kpc: np.ndarray, log10_M200: float, log10_c200: float) -> np.ndarray:
    """Квадрат скорости вращения сферического гало NFW (Navarro, Frenk & White 1996)."""
    M200 = 10.0 ** log10_M200
    c = 10.0 ** log10_c200
    R200 = (3.0 * M200 / (4.0 * np.pi * 200.0 * RHO_CRIT_KPC)) ** (1.0 / 3.0)
    V200_sq = G_KPC * M200 / R200
    x = c * R_kpc / R200
    gc = np.log1p(c) - c / (1.0 + c)
    gx = np.log1p(x) - x / (1.0 + x)
    return V200_sq * (R200 / R_kpc) * (gx / gc)


def v_burkert_sq(R_kpc: np.ndarray, log10_rho0: float, log10_r0: float) -> np.ndarray:
    """Квадрат скорости вращения кернированного гало Burkert (1995)."""
    rho0 = 10.0 ** log10_rho0
    r0 = 10.0 ** log10_r0
    x = R_kpc / r0
    M_r = np.pi * rho0 * (r0 ** 3) * (np.log1p(x * x) + 2.0 * np.log1p(x) - 2.0 * np.arctan(x))
    return G_KPC * M_r / R_kpc


# === Единый интерфейс параметров, приоров и правдоподобия ===

_SQRT2 = math.sqrt(2.0)
_LOG_SQRT2PI = 0.5 * math.log(2.0 * math.pi)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / _SQRT2))


def _trunc_norm_logpdf(x: float, mu: float, sigma: float, low: float, high: float) -> float:
    if x < low or x > high:
        return -math.inf
    z = (x - mu) / sigma
    lp = -0.5 * z * z - math.log(sigma) - _LOG_SQRT2PI
    z_norm = _norm_cdf((high - mu) / sigma) - _norm_cdf((low - mu) / sigma)
    return lp - math.log(z_norm if z_norm > 1e-300 else 1e-300)


def _trunc_t_logpdf(x: float, mu: float, scale: float, df: float, low: float, high: float) -> float:
    if x < low or x > high:
        return -math.inf
    z = (x - mu) / scale
    lp = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
        - math.log(scale)
        - 0.5 * (df + 1.0) * math.log1p((z * z) / df)
    )
    zn = float(stats.t.cdf((high - mu) / scale, df=df) - stats.t.cdf((low - mu) / scale, df=df))
    return lp - math.log(zn if zn > 1e-300 else 1e-300)


def _trunc_norm_logpdf_vec(x: np.ndarray, mu: float, sigma: float, low: float, high: float) -> np.ndarray:
    out = np.full(len(x), -np.inf)
    m = (x >= low) & (x <= high)
    z_norm = stats.norm.cdf((high - mu) / sigma) - stats.norm.cdf((low - mu) / sigma)
    out[m] = (
        -0.5 * ((x[m] - mu) / sigma) ** 2
        - np.log(sigma * np.sqrt(2.0 * np.pi))
        - np.log(max(z_norm, 1e-300))
    )
    return out


def get_param_names(g: GalaxyData, model_name: str) -> list[str]:
    names = ["ln_Yd"]
    if g.has_bulge:
        names.append("ln_Yb")
    names.extend(["delta_D", "inc_deg"])
    if model_name in ("NFW-DM14", "NFW-free"):
        names.extend(["log10_M200", "log10_c200"])
    elif model_name == "Burkert":
        names.extend(["log10_rho0", "log10_r0"])
    elif model_name in ("MOND-MLS", "MOND-Simp", "EFE-env", "EFE-env-scaled"):
        pass
    elif model_name in ("MOND-MLS-free-a0", "MOND-Simp-free-a0"):
        names.append("log10_a0")
    elif model_name == "EFE-free":
        names.append("log10_e")
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return names


def get_bounds(g: GalaxyData, model_name: str) -> list[tuple[float, float]]:
    bounds = [(np.log(0.05), np.log(5.0))]
    if g.has_bulge:
        bounds.append((np.log(0.05), np.log(5.0)))
    sig_d = max(g.e_D / g.D0, 1e-3)
    d_lo = max(0.15, 1.0 - 6.0 * sig_d)
    d_hi = 1.0 + 6.0 * sig_d
    i_lo = max(5.0, g.inc0_deg - 6.0 * g.e_inc_deg)
    i_hi = min(90.0, g.inc0_deg + 6.0 * g.e_inc_deg)
    bounds.extend([(d_lo, d_hi), (i_lo, i_hi)])

    if model_name in ("NFW-DM14", "NFW-free"):
        bounds.extend([LOG10_M200_BOUNDS, LOG10_C200_BOUNDS])
    elif model_name == "Burkert":
        bounds.extend([LOG10_RHO0_BUR_BOUNDS, LOG10_R0_BUR_BOUNDS])
    elif model_name in ("MOND-MLS-free-a0", "MOND-Simp-free-a0"):
        bounds.append(LOG10_A0_BOUNDS)
    elif model_name == "EFE-free":
        bounds.append(LOG10_E_BOUNDS)
    return bounds


def predict_velocity(
    theta: np.ndarray,
    g: GalaxyData,
    model_name: str,
    a0_fixed: float = A0_DEFAULT_MLS,
    eN_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (V_pred_obs, V_bar_only_obs) в наблюдательной системе (с sin i / sin i0)."""
    idx = 0
    ups_d = float(np.exp(theta[idx])); idx += 1
    if g.has_bulge:
        ups_b = float(np.exp(theta[idx])); idx += 1
    else:
        ups_b = 0.0
    delta_D = float(theta[idx]); idx += 1
    inc_deg = float(theta[idx]); idx += 1

    R = delta_D * g.R0
    vbar2 = v_bar_sq(g, delta_D, ups_d, ups_b)
    proj = np.sin(np.deg2rad(inc_deg)) / g.sin_i0

    if model_name in ("NFW-DM14", "NFW-free"):
        logM = float(theta[idx]); logc = float(theta[idx + 1])
        vtot2 = vbar2 + v_nfw_sq(R, logM, logc)
        vmod = np.sqrt(np.maximum(vtot2, 0.0))
    elif model_name == "Burkert":
        logr0_d = float(theta[idx]); logr0 = float(theta[idx + 1])
        vtot2 = vbar2 + v_burkert_sq(R, logr0_d, logr0)
        vmod = np.sqrt(np.maximum(vtot2, 0.0))
    elif model_name in ("MOND-MLS", "MOND-MLS-free-a0"):
        a0 = a0_fixed if model_name == "MOND-MLS" else 10.0 ** float(theta[idx])
        gN_ms2 = np.maximum(vbar2 / R, 0.0) * ACC_CONV
        z = gN_ms2 / a0
        g_tot = gN_ms2 * nu_mls(z)
        vtot2 = (g_tot / ACC_CONV) * R
        vmod = np.sqrt(np.maximum(vtot2, 0.0))
    elif model_name in ("MOND-Simp", "MOND-Simp-free-a0"):
        a0 = a0_fixed if model_name == "MOND-Simp" else 10.0 ** float(theta[idx])
        gN_ms2 = np.maximum(vbar2 / R, 0.0) * ACC_CONV
        z = gN_ms2 / a0
        g_tot = gN_ms2 * nu_simple(z)
        vtot2 = (g_tot / ACC_CONV) * R
        vmod = np.sqrt(np.maximum(vtot2, 0.0))
    elif model_name in ("EFE-env", "EFE-env-scaled", "EFE-free"):
        if model_name == "EFE-free":
            e_val = 10.0 ** float(theta[idx])
        else:
            # Пересчитываем e_N относительно текущего a0_fixed (исходный eN_tg_050 нормирован на 1.2e-10)
            eN_eff = max(g.eN_tg_050 * (1.2e-10 / a0_fixed) * eN_scale, 0.0)
            e_val = float(eN_to_e_simple(eN_eff))
        gN_ms2 = np.maximum(vbar2 / R, 0.0) * ACC_CONV
        z = gN_ms2 / a0_fixed
        g_tot = gN_ms2 * nu_efe_chae2020(z, e_val)
        vtot2 = (g_tot / ACC_CONV) * R
        vmod = np.sqrt(np.maximum(vtot2, 0.0))
    else:
        raise ValueError(f"Unknown model: {model_name}")

    vbar_obs = np.sign(vbar2) * np.sqrt(np.abs(vbar2)) * proj
    return vmod * proj, vbar_obs


def log_prior(
    theta: np.ndarray,
    g: GalaxyData,
    model_name: str,
    ups_sigma_dex: float = 0.1,
    ups_student_df: float | None = None,
) -> float:
    bounds = get_bounds(g, model_name)
    for val, (lo, hi) in zip(theta, bounds):
        if val < lo or val > hi or not np.isfinite(val):
            return -np.inf

    ups_sig = ups_sigma_dex * math.log(10.0)
    idx = 0
    if ups_student_df is None:
        lp = _trunc_norm_logpdf(theta[idx], LOG_UPS_DISK_MU, ups_sig, bounds[idx][0], bounds[idx][1])
    else:
        lp = _trunc_t_logpdf(theta[idx], LOG_UPS_DISK_MU, ups_sig, ups_student_df, bounds[idx][0], bounds[idx][1])
    idx += 1
    if g.has_bulge:
        if ups_student_df is None:
            lp += _trunc_norm_logpdf(theta[idx], LOG_UPS_BUL_MU, ups_sig, bounds[idx][0], bounds[idx][1])
        else:
            lp += _trunc_t_logpdf(theta[idx], LOG_UPS_BUL_MU, ups_sig, ups_student_df, bounds[idx][0], bounds[idx][1])
        idx += 1

    sig_d = max(g.e_D / g.D0, 1e-3)
    lp += _trunc_norm_logpdf(theta[idx], 1.0, sig_d, bounds[idx][0], bounds[idx][1])
    idx += 1

    lp += _trunc_norm_logpdf(theta[idx], g.inc0_deg, g.e_inc_deg, bounds[idx][0], bounds[idx][1])
    idx += 1

    if model_name == "NFW-DM14":
        logM, logc = float(theta[idx]), float(theta[idx + 1])
        lp -= np.log(LOG10_M200_BOUNDS[1] - LOG10_M200_BOUNDS[0])
        lp += _trunc_norm_logpdf(logc, float(dm14_log10_c200(logM)), DM14_SCATTER, *LOG10_C200_BOUNDS)
    elif model_name == "NFW-free":
        lp -= np.log(LOG10_M200_BOUNDS[1] - LOG10_M200_BOUNDS[0])
        lp -= np.log(LOG10_C200_BOUNDS[1] - LOG10_C200_BOUNDS[0])
    elif model_name == "Burkert":
        lp -= np.log(LOG10_RHO0_BUR_BOUNDS[1] - LOG10_RHO0_BUR_BOUNDS[0])
        lp -= np.log(LOG10_R0_BUR_BOUNDS[1] - LOG10_R0_BUR_BOUNDS[0])
    elif model_name in ("MOND-MLS-free-a0", "MOND-Simp-free-a0"):
        lp -= np.log(LOG10_A0_BOUNDS[1] - LOG10_A0_BOUNDS[0])
    elif model_name == "EFE-free":
        lp -= np.log(LOG10_E_BOUNDS[1] - LOG10_E_BOUNDS[0])
    return float(lp)


def log_likelihood(
    theta: np.ndarray,
    g: GalaxyData,
    model_name: str,
    a0_fixed: float = A0_DEFAULT_MLS,
    eN_scale: float = 1.0,
) -> float:
    vpred, _ = predict_velocity(theta, g, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale)
    if not np.all(np.isfinite(vpred)):
        return -np.inf
    resid = (g.Vobs0 - vpred) / g.e_Vobs0
    chi2 = float(np.dot(resid, resid))
    const = float(np.sum(np.log(2.0 * np.pi * (g.e_Vobs0 ** 2))))
    return -0.5 * (chi2 + const)


def chi2_data(
    theta: np.ndarray,
    g: GalaxyData,
    model_name: str,
    a0_fixed: float = A0_DEFAULT_MLS,
    eN_scale: float = 1.0,
) -> float:
    vpred, _ = predict_velocity(theta, g, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale)
    resid = (g.Vobs0 - vpred) / g.e_Vobs0
    return float(np.dot(resid, resid))


def make_fast_log_posterior(
    g: GalaxyData,
    model_name: str,
    a0_fixed: float = A0_DEFAULT_MLS,
    eN_scale: float = 1.0,
    ups_sigma_dex: float = 0.1,
    ups_student_df: float | None = None,
):
    """Возвращает математически идентичную, но предкомпилированную версию log_posterior
    без повторного вычисления констант, границ и массивов v_gas^2 / v_disk^2 / v_bul^2.
    """
    bounds = get_bounds(g, model_name)
    lo_arr = [b[0] for b in bounds]
    hi_arr = [b[1] for b in bounds]
    d = len(bounds)
    has_bul = g.has_bulge
    R0 = g.R0
    Vobs0 = g.Vobs0
    inv_eV = 1.0 / g.e_Vobs0
    const_ll = float(np.sum(np.log(2.0 * np.pi * (g.e_Vobs0 ** 2))))
    vg2 = np.sign(g.Vgas0) * (g.Vgas0 ** 2)
    vd2 = np.sign(g.Vdisk0) * (g.Vdisk0 ** 2)
    vb2 = np.sign(g.Vbul0) * (g.Vbul0 ** 2)
    sin_i0 = g.sin_i0
    deg2rad = math.pi / 180.0

    sig_d = max(g.e_D / g.D0, 1e-3)
    sig_i = g.e_inc_deg
    inc0 = g.inc0_deg
    ups_sig = ups_sigma_dex * math.log(10.0)
    use_t_ups = ups_student_df is not None
    t_df = float(ups_student_df) if use_t_ups else 0.0
    t_half_dp1 = 0.5 * (t_df + 1.0) if use_t_ups else 0.0
    inv_t_df = (1.0 / t_df) if use_t_ups else 0.0

    # Предвычисленные нормировки усеченных гауссовских (или Student-t для M/L) приоров
    def _tln(mu: float, sig: float, lo: float, hi: float) -> float:
        zn = _norm_cdf((hi - mu) / sig) - _norm_cdf((lo - mu) / sig)
        return -math.log(sig) - _LOG_SQRT2PI - math.log(zn if zn > 1e-300 else 1e-300)

    def _tlt(mu: float, scale: float, df: float, lo: float, hi: float) -> float:
        zn = float(stats.t.cdf((hi - mu) / scale, df=df) - stats.t.cdf((lo - mu) / scale, df=df))
        return (
            math.lgamma(0.5 * (df + 1.0))
            - math.lgamma(0.5 * df)
            - 0.5 * math.log(df * math.pi)
            - math.log(scale)
            - math.log(zn if zn > 1e-300 else 1e-300)
        )

    c_yd = _tlt(LOG_UPS_DISK_MU, ups_sig, t_df, lo_arr[0], hi_arr[0]) if use_t_ups else _tln(LOG_UPS_DISK_MU, ups_sig, lo_arr[0], hi_arr[0])
    idx_off = 1
    if has_bul:
        c_yb = _tlt(LOG_UPS_BUL_MU, ups_sig, t_df, lo_arr[1], hi_arr[1]) if use_t_ups else _tln(LOG_UPS_BUL_MU, ups_sig, lo_arr[1], hi_arr[1])
        idx_off = 2
    else:
        c_yb = 0.0
    c_d = _tln(1.0, sig_d, lo_arr[idx_off], hi_arr[idx_off])
    c_i = _tln(inc0, sig_i, lo_arr[idx_off + 1], hi_arr[idx_off + 1])
    c_nuis = c_yd + c_yb + c_d + c_i

    if model_name == "NFW-DM14":
        c_extra = -math.log(LOG10_M200_BOUNDS[1] - LOG10_M200_BOUNDS[0])
    elif model_name == "NFW-free":
        c_extra = -math.log(LOG10_M200_BOUNDS[1] - LOG10_M200_BOUNDS[0]) - math.log(LOG10_C200_BOUNDS[1] - LOG10_C200_BOUNDS[0])
    elif model_name == "Burkert":
        c_extra = -math.log(LOG10_RHO0_BUR_BOUNDS[1] - LOG10_RHO0_BUR_BOUNDS[0]) - math.log(LOG10_R0_BUR_BOUNDS[1] - LOG10_R0_BUR_BOUNDS[0])
    elif model_name in ("MOND-MLS-free-a0", "MOND-Simp-free-a0"):
        c_extra = -math.log(LOG10_A0_BOUNDS[1] - LOG10_A0_BOUNDS[0])
    elif model_name == "EFE-free":
        c_extra = -math.log(LOG10_E_BOUNDS[1] - LOG10_E_BOUNDS[0])
    else:
        c_extra = 0.0

    c_tot = c_nuis + c_extra - 0.5 * const_ll
    e_fixed = float(eN_to_e_simple(max(g.eN_tg_050 * (1.2e-10 / a0_fixed) * eN_scale, 0.0)))
    A_e_fix = e_fixed * (1.0 + 0.5 * e_fixed) / (1.0 + e_fixed)
    B_e_fix = 1.0 + e_fixed
    log10_h_off = 12.0 - math.log10(H_DM14)
    c_nfw_pref = (3.0 / (4.0 * math.pi * 200.0 * RHO_CRIT_KPC)) ** (1.0 / 3.0)
    inv_acc = 1.0 / ACC_CONV
    m_mode = model_name
    c_lo, c_hi = LOG10_C200_BOUNDS

    def _lp(theta: np.ndarray) -> float:
        for k in range(d):
            v = float(theta[k])
            if not math.isfinite(v) or v < lo_arr[k] or v > hi_arr[k]:
                return -math.inf
        ud = float(theta[0])
        zd = (ud - LOG_UPS_DISK_MU) / ups_sig
        lp = (-t_half_dp1 * math.log1p(zd * zd * inv_t_df)) if use_t_ups else (-0.5 * zd * zd)
        ups_d = math.exp(ud)
        if has_bul:
            ub = float(theta[1])
            zb = (ub - LOG_UPS_BUL_MU) / ups_sig
            lp -= (t_half_dp1 * math.log1p(zb * zb * inv_t_df)) if use_t_ups else (0.5 * zb * zb)
            ups_b = math.exp(ub)
            delta_D = float(theta[2])
            inc_deg = float(theta[3])
            p0_idx = 4
        else:
            ups_b = 0.0
            delta_D = float(theta[1])
            inc_deg = float(theta[2])
            p0_idx = 3

        lp -= 0.5 * ((delta_D - 1.0) / sig_d) ** 2
        lp -= 0.5 * ((inc_deg - inc0) / sig_i) ** 2

        R = delta_D * R0
        vbar2 = delta_D * (vg2 + ups_d * vd2 + (ups_b * vb2 if has_bul else 0.0))
        proj = math.sin(inc_deg * deg2rad) / sin_i0

        if m_mode == "NFW-DM14" or m_mode == "NFW-free":
            lm = float(theta[p0_idx])
            lc = float(theta[p0_idx + 1])
            if m_mode == "NFW-DM14":
                mu_c = 0.905 - 0.101 * (lm - log10_h_off)
                lp += _trunc_norm_logpdf(lc, mu_c, DM14_SCATTER, c_lo, c_hi)
            M200 = 10.0 ** lm
            c = 10.0 ** lc
            R200 = c_nfw_pref * (M200 ** (1.0 / 3.0))
            V200_sq = G_KPC * M200 / R200
            x = (c / R200) * R
            gc = math.log1p(c) - c / (1.0 + c)
            vnfw2 = (V200_sq * R200 / gc) * (np.log1p(x) - x / (1.0 + x)) / R
            vmod = np.sqrt(np.maximum(vbar2 + vnfw2, 0.0))
        elif m_mode == "Burkert":
            rho0 = 10.0 ** float(theta[p0_idx])
            r0 = 10.0 ** float(theta[p0_idx + 1])
            x = R / r0
            M_r = math.pi * rho0 * (r0 ** 3) * (np.log1p(x * x) + 2.0 * np.log1p(x) - 2.0 * np.arctan(x))
            vmod = np.sqrt(np.maximum(vbar2 + G_KPC * M_r / R, 0.0))
        elif m_mode == "MOND-MLS" or m_mode == "MOND-MLS-free-a0":
            a0 = a0_fixed if m_mode == "MOND-MLS" else 10.0 ** float(theta[p0_idx])
            gN = np.maximum(vbar2 / R, 0.0) * ACC_CONV
            z = gN / a0
            nu = 1.0 / np.maximum(-np.expm1(-np.sqrt(np.maximum(z, 1e-30))), 1e-30)
            vmod = np.sqrt(np.maximum(gN * nu * inv_acc * R, 0.0))
        elif m_mode == "MOND-Simp" or m_mode == "MOND-Simp-free-a0":
            a0 = a0_fixed if m_mode == "MOND-Simp" else 10.0 ** float(theta[p0_idx])
            gN = np.maximum(vbar2 / R, 0.0) * ACC_CONV
            zc = np.maximum(gN / a0, 1e-30)
            nu = 0.5 + np.sqrt(0.25 + 1.0 / zc)
            vmod = np.sqrt(np.maximum(gN * nu * inv_acc * R, 0.0))
        else:
            if m_mode == "EFE-free":
                ev = 10.0 ** float(theta[p0_idx])
                ae = ev * (1.0 + 0.5 * ev) / (1.0 + ev)
                be = 1.0 + ev
            else:
                ae = A_e_fix
                be = B_e_fix
            gN = np.maximum(vbar2 / R, 0.0) * ACC_CONV
            zc = np.maximum(gN / a0_fixed, 1e-30)
            term = 0.5 - ae / zc
            nu = term + np.sqrt(term * term + be / zc)
            vmod = np.sqrt(np.maximum(gN * nu * inv_acc * R, 0.0))

        diff = (Vobs0 - vmod * proj) * inv_eV
        return c_tot + lp - 0.5 * float(np.dot(diff, diff))

    return _lp


def log_posterior(
    theta: np.ndarray,
    g: GalaxyData,
    model_name: str,
    a0_fixed: float = A0_DEFAULT_MLS,
    eN_scale: float = 1.0,
    ups_sigma_dex: float = 0.1,
    ups_student_df: float | None = None,
) -> float:
    lp = log_prior(theta, g, model_name, ups_sigma_dex=ups_sigma_dex, ups_student_df=ups_student_df)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta, g, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll


def _initial_guesses(g: GalaxyData, model_name: str) -> list[np.ndarray]:
    base = [LOG_UPS_DISK_MU]
    if g.has_bulge:
        base.append(LOG_UPS_BUL_MU)
    base.extend([1.0, g.inc0_deg])

    guesses = []
    if model_name in ("NFW-DM14", "NFW-free"):
        vf = g.Vflat if g.Vflat > 10.0 else float(np.max(g.Vobs0))
        logM_est = np.clip(11.0 + 3.0 * np.log10(max(vf, 20.0) / 100.0), 9.6, 13.5)
        for dm in (-0.4, 0.0, 0.4):
            lm = float(np.clip(logM_est + dm, 9.2, 14.0))
            lc_dm = float(np.clip(dm14_log10_c200(lm), 0.3, 2.0))
            guesses.append(np.array(base + [lm, lc_dm], dtype=float))
            if model_name == "NFW-free":
                guesses.append(np.array(base + [lm, float(np.clip(lc_dm + 0.35, 0.3, 2.2))], dtype=float))
                guesses.append(np.array(base + [lm, float(np.clip(lc_dm - 0.35, 0.25, 2.0))], dtype=float))
    elif model_name == "Burkert":
        for lr0 in (0.3, 0.8, 1.3):
            for lrho in (6.5, 7.5, 8.5):
                guesses.append(np.array(base + [lrho, lr0], dtype=float))
    elif model_name in ("MOND-MLS-free-a0", "MOND-Simp-free-a0"):
        for la in (-10.2, -9.92, -9.6):
            guesses.append(np.array(base + [la], dtype=float))
    elif model_name == "EFE-free":
        for le in (-3.2, -2.0, -1.2, -0.5):
            guesses.append(np.array(base + [le], dtype=float))
    else:
        guesses.append(np.array(base, dtype=float))
        guesses.append(np.array([LOG_UPS_DISK_MU - 0.15] + base[1:], dtype=float))
        guesses.append(np.array([LOG_UPS_DISK_MU + 0.15] + base[1:], dtype=float))
    return guesses


def fit_map(
    g: GalaxyData,
    model_name: str,
    a0_fixed: float = A0_DEFAULT_MLS,
    eN_scale: float = 1.0,
    ups_sigma_dex: float = 0.1,
    ups_student_df: float | None = None,
) -> tuple[np.ndarray, float]:
    """Многостартовая MAP-оптимизация (-log_posterior) в границах приора."""
    bounds = get_bounds(g, model_name)
    fast_lp = make_fast_log_posterior(
        g, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale,
        ups_sigma_dex=ups_sigma_dex, ups_student_df=ups_student_df,
    )

    def neg_lp(x: np.ndarray) -> float:
        val = fast_lp(x)
        return -val if math.isfinite(val) else 1e30

    best_x = None
    best_val = np.inf
    for x0 in _initial_guesses(g, model_name):
        x0 = np.clip(x0, [b[0] + 1e-6 for b in bounds], [b[1] - 1e-6 for b in bounds])
        res = optimize.minimize(neg_lp, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250})
        if res.fun < best_val and np.isfinite(res.fun):
            best_val = float(res.fun)
            best_x = res.x.copy()
    # Одно финальное уточнение Powell от лучшей точки L-BFGS-B
    if best_x is not None:
        res2 = optimize.minimize(neg_lp, best_x, method="Powell", bounds=bounds, options={"maxiter": 300})
        if res2.fun < best_val and np.isfinite(res2.fun):
            best_val = float(res2.fun)
            best_x = res2.x.copy()

    if best_x is None:
        raise RuntimeError(f"MAP failed for {g.name} / {model_name}")
    return best_x, -best_val


def laplace_log_evidence(
    theta_map: np.ndarray,
    logp_map: float,
    g: GalaxyData,
    model_name: str,
    a0_fixed: float = A0_DEFAULT_MLS,
    eN_scale: float = 1.0,
    ups_sigma_dex: float = 0.1,
    ups_student_df: float | None = None,
) -> float:
    """Аппроксимация Лапласа ln Z_Lap вокруг MAP по численному гессиану."""
    d = len(theta_map)
    bounds = get_bounds(g, model_name)
    steps = np.array([min(1e-3, 1e-3 * (hi - lo)) for lo, hi in bounds])
    # Шаги не должны выходить за границу
    for i, (lo, hi) in enumerate(bounds):
        steps[i] = max(min(steps[i], 0.2 * (theta_map[i] - lo), 0.2 * (hi - theta_map[i])), 1e-6)

    def f(x: np.ndarray) -> float:
        return -log_posterior(
            x, g, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale,
            ups_sigma_dex=ups_sigma_dex, ups_student_df=ups_student_df,
        )

    f0 = -logp_map
    H = np.zeros((d, d), dtype=float)
    for i in range(d):
        ei = np.zeros(d); ei[i] = steps[i]
        fp = f(theta_map + ei); fm = f(theta_map - ei)
        H[i, i] = (fp - 2.0 * f0 + fm) / (steps[i] ** 2)
        for j in range(i + 1, d):
            ej = np.zeros(d); ej[j] = steps[j]
            fpp = f(theta_map + ei + ej)
            fpm = f(theta_map + ei - ej)
            fmp = f(theta_map - ei + ej)
            fmm = f(theta_map - ei - ej)
            val = (fpp - fpm - fmp + fmm) / (4.0 * steps[i] * steps[j])
            H[i, j] = val
            H[j, i] = val

    # Проверка конечности и положительной определенности (если MAP уперся в границу)
    if not np.all(np.isfinite(H)):
        return float("nan")
    try:
        eigvals = np.linalg.eigvalsh(H)
    except np.linalg.LinAlgError:
        return float("nan")
    if np.any(eigvals <= 0.0) or not np.all(np.isfinite(eigvals)):
        return float("nan")
    sign, logdet = np.linalg.slogdet(H)
    if sign <= 0 or not np.isfinite(logdet):
        return float("nan")
    return float(logp_map + 0.5 * d * np.log(2.0 * np.pi) - 0.5 * logdet)


def _mvt_logpdf(x: np.ndarray, mu: np.ndarray, cov: np.ndarray, df: float = 5.0) -> np.ndarray:
    d = len(mu)
    sign, logdet = np.linalg.slogdet(cov)
    diff = x - mu[None, :]
    sol = np.linalg.solve(cov, diff.T).T
    maha = np.sum(diff * sol, axis=1)
    c = (
        special.gammaln(0.5 * (df + d))
        - special.gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - 0.5 * logdet
    )
    return c - 0.5 * (df + d) * np.log1p(maha / df)


def importance_sampling_log_evidence(
    samples: np.ndarray,
    g: GalaxyData,
    model_name: str,
    a0_fixed: float = A0_DEFAULT_MLS,
    eN_scale: float = 1.0,
    n_draws: int = 3500,
    df: float = 5.0,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Несмещенная оценка байесовской очевидности ln Z методом Importance Sampling
    со смесью многомерного распределения Стьюдента (подбирается по первой половине
    MCMC-цепочки, с добавлением широкого компонента для защиты от тяжелых хвостов).

    Возвращает: (ln_Z, mc_se_ln_Z, ess).
    """
    rng = np.random.default_rng(seed)
    n_tot, d = samples.shape
    fit_s = samples[: n_tot // 2]
    mu = np.mean(fit_s, axis=0)
    cov = np.cov(fit_s, rowvar=False)
    cov = np.atleast_2d(cov)
    # Регуляризация ковариации и защитная широкая компонента (80% узкая t_5, 20% 2.25*cov t_3)
    diag_floor = np.diag(np.maximum(np.diag(cov), 1e-8))
    cov1 = cov + 1e-5 * diag_floor
    cov2 = 2.5 * cov1

    n1 = int(0.8 * n_draws)
    n2 = n_draws - n1
    z1 = rng.multivariate_normal(np.zeros(d), cov1, size=n1)
    u1 = rng.chisquare(df, size=n1)
    x1 = mu[None, :] + z1 / np.sqrt(u1[:, None] / df)

    df2 = 3.0
    z2 = rng.multivariate_normal(np.zeros(d), cov2, size=n2)
    u2 = rng.chisquare(df2, size=n2)
    x2 = mu[None, :] + z2 / np.sqrt(u2[:, None] / df2)

    X = np.vstack([x1, x2])
    lp_q1 = _mvt_logpdf(X, mu, cov1, df=df)
    lp_q2 = _mvt_logpdf(X, mu, cov2, df=df2)
    log_q = np.logaddexp(np.log(0.8) + lp_q1, np.log(0.2) + lp_q2)

    lp_fn = make_fast_log_posterior(
        g, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale,
    )
    log_p = np.array([lp_fn(X[k]) for k in range(n_draws)])
    log_w = log_p - log_q
    valid = np.isfinite(log_w)
    if np.sum(valid) < 20:
        return float("nan"), float("nan"), 0.0

    # Включаем нулевые веса вне приора в знаменатель M = n_draws!
    lw_all = np.where(valid, log_w, -np.inf)
    max_lw = float(np.max(lw_all))
    w_scaled = np.exp(lw_all - max_lw)
    mean_w = float(np.mean(w_scaled))
    ln_Z = max_lw + np.log(mean_w)

    # Kish ESS и оценка дисперсии log Z (дельта-метод)
    sum_w = float(np.sum(w_scaled))
    sum_w2 = float(np.sum(w_scaled ** 2))
    ess = (sum_w ** 2) / sum_w2 if sum_w2 > 0 else 0.0
    var_w = float(np.var(w_scaled, ddof=1)) / n_draws
    se_ln_Z = float(np.sqrt(var_w) / mean_w) if mean_w > 0 else float("nan")
    return float(ln_Z), se_ln_Z, float(ess)


if __name__ == "__main__":
    # Быстрый юнит-тест физических пределов и единиц
    assert abs(ACC_CONV - 3.2407792896664e-14) < 1e-20, f"ACC_CONV mismatch: {ACC_CONV}"
    z_test = np.logspace(-4, 3, 200)
    assert np.allclose(nu_efe_chae2020(z_test, 0.0), nu_simple(z_test), rtol=1e-12), "EFE e=0 != simple"
    assert np.allclose(nu_efe_chae2020(np.array([1e6]), 0.05), 1.0, rtol=1e-4), "EFE high-z limit"
    e_val = 0.05
    expected_low = (1.0 + e_val) ** 2 / (2.0 * e_val * (1.0 + 0.5 * e_val))
    assert np.isclose(nu_efe_chae2020(np.array([1e-10]), e_val)[0], expected_low, rtol=1e-4), "EFE low-z limit"
    assert np.isclose(nu_mls(np.array([1e-6]))[0], 1e3, rtol=1e-2), "MLS low-z limit"
    assert np.isclose(nu_mls(np.array([1e3]))[0], 1.0, rtol=1e-4), "MLS high-z limit"
    # Проверка NFW при M200=1e12 Msun, c=10
    v2 = v_nfw_sq(np.array([212.2]), 12.0, 1.0)[0]
    assert 135.0 < np.sqrt(v2) < 150.0, f"NFW V200 unexpected: {np.sqrt(v2)}"
    # Проверка Burkert малые r: M ~ 4/3 pi rho0 r^3
    vb2 = v_burkert_sq(np.array([1e-3]), 7.0, 1.0)[0]
    expected_vb2 = G_KPC * (4.0 / 3.0) * np.pi * 1e7 * (1e-3) ** 2
    assert np.isclose(vb2, expected_vb2, rtol=1e-3), f"Burkert small-r mismatch: {vb2} vs {expected_vb2}"
    # Проверка eN -> e
    e_t = 0.03
    eN_t = e_t * (e_t / (1.0 + e_t))
    assert np.isclose(eN_to_e_simple(eN_t), e_t, rtol=1e-12), "eN_to_e inverse failed"

    gals = load_sparc_sample()
    n_pts = sum(g.npts for g in gals)
    print(f"Unit tests PASSED! Loaded clean sample: {len(gals)} galaxies, {n_pts} pts, "
          f"bulges={sum(g.has_bulge for g in gals)}")
    print(f"ACC_CONV = {ACC_CONV:.6e}, RHO_CRIT_KPC = {RHO_CRIT_KPC:.3f} Msun/kpc^3")
    # Проверка совпадения fast_lp и log_posterior (Gaussian и Student-t M/L)
    g0 = gals[0]
    for m_chk in ("NFW-DM14", "Burkert", "MOND-MLS", "EFE-env", "EFE-free"):
        x0 = _initial_guesses(g0, m_chk)[0]
        for df_chk in (None, 4.0):
            flp = make_fast_log_posterior(g0, m_chk, ups_student_df=df_chk)
            ref = log_posterior(x0, g0, m_chk, ups_student_df=df_chk)
            assert abs(flp(x0) - ref) < 1e-11, f"fast_lp mismatch on {m_chk} df={df_chk}: {flp(x0)} vs {ref}"
    # Проверка отрицательных V_bar^2 точек при Yd=0.5, Yb=0.7
    n_neg = 0
    neg_gals = []
    for g in gals:
        vb2 = v_bar_sq(g, 1.0, 0.5, 0.7 if g.has_bulge else 0.0)
        k_neg = int(np.sum(vb2 < 0))
        if k_neg:
            n_neg += k_neg
            neg_gals.append((g.name, k_neg))
    print(f"Points with Vbar^2 < 0 at fiducial M/L (clamped to 0 in MOND/EFE): {n_neg} / {n_pts} in {neg_gals}")
