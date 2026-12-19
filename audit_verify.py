#!/usr/bin/env python3
"""Independent Red-Team Audit Script for d:/cosmology-lab SPARC analysis.

Strictly computes all physics formulas from scratch in pure SI units (zero imports
from scripts/models.py inside the independent physics functions), then cross-checks
against scripts/models.py, data/*, and results/*.
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ROTMOD_DIR = DATA_DIR / "rotmod"
RESULTS_DIR = ROOT / "results"

# === Pure SI fundamental constants (CODATA 2018 / IAU 2015) ===
G_SI = 6.67430e-11                   # m^3 kg^-1 s^-2
M_SUN_SI = 1.988409870698051e30      # kg
PC_SI = 3.0856775814913673e16        # m
KPC_SI = 1.0e3 * PC_SI
MPC_SI = 1.0e6 * PC_SI
KM_SI = 1.0e3
H_DM14_IND = 0.671
H0_DM14_SI = (100.0 * H_DM14_IND * KM_SI) / MPC_SI
RHO_CRIT_SI = 3.0 * H0_DM14_SI ** 2 / (8.0 * math.pi * G_SI)
A0_REF_SI = 1.2e-10

KEY5 = ["NGC3198", "NGC5055", "F571-8", "IC2574", "NGC5033"]
CV10 = ["NGC3198", "NGC5055", "F571-8", "IC2574", "NGC5033",
        "NGC2403", "IC4202", "NGC5371", "NGC5907", "DDO154"]


def load_galaxy_raw(name: str, t1: pd.DataFrame, env: pd.DataFrame) -> dict:
    r = t1[t1["Galaxy"] == name].iloc[0]
    e = env[env["Galaxy"] == name].iloc[0]
    rf = ROTMOD_DIR / f"{name}_rotmod.dat"
    rows = []
    for line in rf.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            rows.append([float(x) for x in s.split()[:8]])
    arr = np.array(rows, dtype=float)
    return {
        "name": name,
        "T": int(r["T"]),
        "Q": int(r["Q"]),
        "D0": float(r["D"]),
        "e_D": float(r["e_D"]),
        "f_D": int(r["f_D"]),
        "inc0": float(r["Inc"]),
        "e_inc": float(r["e_Inc"]),
        "SBeff": float(r["SBeff"]),
        "Reff": float(r["Reff"]),
        "R0": arr[:, 0],
        "Vobs0": arr[:, 1],
        "e_Vobs0": arr[:, 2],
        "Vgas0": arr[:, 3],
        "Vdisk0": arr[:, 4],
        "Vbul0": arr[:, 5],
        "has_bulge": bool(np.any(np.abs(arr[:, 5]) > 0.0)),
        "eN_tg_050": float(e["eN_tg_050"]),
        "eN_2m_050": float(e["eN_2m_050"]),
        "Tully_Nest": int(e["Tully_Nest"]),
        "host_Nmb": int(e["host_Nmb"]),
        "host_sep_Mpc": float(e["host_sep_Mpc"]) if pd.notna(e["host_sep_Mpc"]) else np.nan,
        "g_tg_bar_vec_050": float(e["g_tg_bar_vec_050"]),
        "g_tg_bar_max": float(e["g_tg_bar_max"]),
    }


# === Independent pure-SI forward models (NO imports from models.py) ===

def indep_v_bar_si(gal: dict, delta_D: float, ups_d: float, ups_b: float) -> tuple[np.ndarray, np.ndarray]:
    R_m = delta_D * gal["R0"] * KPC_SI
    vg2 = np.sign(gal["Vgas0"]) * (gal["Vgas0"] * KM_SI) ** 2
    vd2 = np.sign(gal["Vdisk0"]) * (gal["Vdisk0"] * KM_SI) ** 2
    vb2 = np.sign(gal["Vbul0"]) * (gal["Vbul0"] * KM_SI) ** 2
    vbar2_m2s2 = delta_D * (vg2 + ups_d * vd2 + ups_b * vb2)
    return R_m, vbar2_m2s2


def indep_eN_to_e_simple(eN: float) -> float:
    if eN <= 0.0:
        return 0.0
    # Solve e * (e / (1 + e)) = eN numerically from scratch
    return float(optimize.brentq(lambda e: e * e / (1.0 + e) - eN, 0.0, max(10.0, 2.0 * eN + 2.0)))


def indep_v_efe_exact_root(gN_ms2: np.ndarray, a0_ms2: float, e_ext: float) -> np.ndarray:
    """Solve 1D AQUAL equation (x+e)*mu_simple(x+e) - e*mu_simple(e) = z numerically for x = g/a0."""
    z_arr = np.maximum(gN_ms2, 0.0) / a0_ms2
    mu_e = e_ext / (1.0 + e_ext)
    g_out = np.zeros_like(z_arr)
    for k, z in enumerate(z_arr):
        if z <= 0.0:
            g_out[k] = 0.0
            continue
        f = lambda x: (x + e_ext) ** 2 / (1.0 + x + e_ext) - e_ext * mu_e - z
        hi = max(2.0 * z + 2.0 * math.sqrt(z) + 10.0, 100.0)
        x_sol = optimize.brentq(f, 0.0, hi, xtol=1e-15, rtol=1e-14)
        g_out[k] = x_sol * a0_ms2
    return g_out


def indep_predict_kms(
    gal: dict,
    model: str,
    ups_d: float,
    ups_b: float,
    delta_D: float,
    inc_deg: float,
    extra: tuple[float, ...] = (),
    a0_fixed: float = 1.2e-10,
    eN_scale: float = 1.0,
) -> np.ndarray:
    R_m, vbar2 = indep_v_bar_si(gal, delta_D, ups_d, ups_b)
    proj = math.sin(math.radians(inc_deg)) / math.sin(math.radians(gal["inc0"]))

    if model == "V_bar":
        vmod_ms = np.sqrt(np.maximum(vbar2, 0.0))
    elif model == "MOND-MLS":
        gN = np.maximum(vbar2 / R_m, 0.0)
        # McGaugh+2016 eq. (4): g_obs = g_bar / (1 - exp(-sqrt(g_bar / g_dag)))
        z = np.maximum(gN / a0_fixed, 1e-30)
        g_tot = gN / (1.0 - np.exp(-np.sqrt(z)))
        vmod_ms = np.sqrt(np.maximum(g_tot * R_m, 0.0))
    elif model == "MOND-Simp":
        gN = np.maximum(vbar2 / R_m, 0.0)
        # Famaey & Binney 2005 simple IF: mu(x) = x/(1+x) => nu(z) = 0.5 + sqrt(0.25 + 1/z)
        z = np.maximum(gN / a0_fixed, 1e-30)
        g_tot = gN * (0.5 + np.sqrt(0.25 + 1.0 / z))
        vmod_ms = np.sqrt(np.maximum(g_tot * R_m, 0.0))
    elif model in ("EFE-env", "EFE-free"):
        if model == "EFE-free":
            e_val = 10.0 ** extra[0]
        else:
            eN_eff = max(gal["eN_tg_050"] * (A0_REF_SI / a0_fixed) * eN_scale, 0.0)
            e_val = indep_eN_to_e_simple(eN_eff)
        gN = np.maximum(vbar2 / R_m, 0.0)
        g_tot = indep_v_efe_exact_root(gN, a0_fixed, e_val)
        vmod_ms = np.sqrt(np.maximum(g_tot * R_m, 0.0))
    elif model in ("NFW-DM14", "NFW-free"):
        M200_kg = (10.0 ** extra[0]) * M_SUN_SI
        c = 10.0 ** extra[1]
        R200_m = (3.0 * M200_kg / (4.0 * math.pi * 200.0 * RHO_CRIT_SI)) ** (1.0 / 3.0)
        rs_m = R200_m / c
        # Standard NFW M(r) = M200 * f(r/rs) / f(c), f(u) = ln(1+u) - u/(1+u)
        u = R_m / rs_m
        fu = np.log(1.0 + u) - u / (1.0 + u)
        fc = math.log(1.0 + c) - c / (1.0 + c)
        M_enc = M200_kg * (fu / fc)
        vnfw2 = G_SI * M_enc / R_m
        vmod_ms = np.sqrt(np.maximum(vbar2 + vnfw2, 0.0))
    elif model == "Burkert":
        rho0_si = (10.0 ** extra[0]) * M_SUN_SI / (KPC_SI ** 3)
        r0_m = (10.0 ** extra[1]) * KPC_SI
        # Numerical integration of 4*pi*r^2 * rho0 / [(1+r/r0)*(1+(r/r0)^2)] from 0 to R
        M_enc = np.empty_like(R_m)
        for k, rm in enumerate(R_m):
            val, _ = integrate.quad(
                lambda r: 4.0 * math.pi * r * r * rho0_si / ((1.0 + r / r0_m) * (1.0 + (r / r0_m) ** 2)),
                0.0, rm, epsabs=0.0, epsrel=1e-11
            )
            M_enc[k] = val
        vbur2 = G_SI * M_enc / R_m
        vmod_ms = np.sqrt(np.maximum(vbar2 + vbur2, 0.0))
    else:
        raise ValueError(model)

    return (vmod_ms / KM_SI) * proj


def parse_vizier_tsv(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    hidx = next(i for i, l in enumerate(lines) if l.strip() and not l.startswith("#"))
    cols = [c.strip() for c in lines[hidx].split("\t")]
    rows = []
    for l in lines[hidx + 3:]:
        if l.strip():
            p = [x.strip() for x in l.split("\t")]
            if len(p) == len(cols):
                rows.append(p)
    df = pd.DataFrame(rows, columns=cols)
    for c in cols:
        if c != "Name":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def section1_formula_and_env_audit(t1: pd.DataFrame, env: pd.DataFrame, fits: pd.DataFrame, M) -> None:
    print("=" * 80)
    print("SECTION 1: INDEPENDENT FORMULA, UNITS & SELF-FIELD AUDIT")
    print("=" * 80)

    # Check fundamental constants vs models.py
    acc_conv_ind = (KM_SI ** 2) / KPC_SI
    g_kpc_ind = G_SI * M_SUN_SI / (KPC_SI * KM_SI ** 2)
    rho_crit_kpc_ind = RHO_CRIT_SI * (KPC_SI ** 3) / M_SUN_SI
    print(f"ACC_CONV:     indep={acc_conv_ind:.12e}  models.py={M.ACC_CONV:.12e}  rel_diff={abs(acc_conv_ind-M.ACC_CONV)/acc_conv_ind:.2e}")
    print(f"G_KPC:        indep={g_kpc_ind:.12e}  models.py={M.G_KPC:.12e}  rel_diff={abs(g_kpc_ind-M.G_KPC)/g_kpc_ind:.2e}")
    print(f"RHO_CRIT_KPC: indep={rho_crit_kpc_ind:.10f}  models.py={M.RHO_CRIT_KPC:.10f}  rel_diff={abs(rho_crit_kpc_ind-M.RHO_CRIT_KPC)/rho_crit_kpc_ind:.2e}")
    # Also check DM14 formula at M200 = 1e12 Msun (h = 0.671)
    dm14_ref = 0.905 - 0.101 * math.log10(1e12 * H_DM14_IND / 1e12)
    print(f"DM14 log10 c200(1e12 Msun): indep={dm14_ref:.6f}  models.py={M.dm14_log10_c200(12.0):.6f}")

    # Check 3D perpendicular vs 1D parallel EFE difference at e=0.01..0.1
    print("\n--- Compare 1D Simple AQUAL (Chae+2020 eq 5-6) vs numerical simple-nu & QUMOND-like 3D ---")
    for e_val in [0.005, 0.01, 0.02, 0.05]:
        z_t = np.array([0.05, 0.1, 0.5, 1.0])
        nu_1d = M.nu_efe_chae2020(z_t, e_val)
        nu_iso = M.nu_simple(z_t)
        nu_mls_iso = M.nu_mls(z_t)
        print(f"  e={e_val:.3f}: ratio nu_1D_EFE/nu_Simp = {np.round(nu_1d/nu_iso, 4)}  |  nu_MLS/nu_Simp = {np.round(nu_mls_iso/nu_iso, 4)}")

    # Compare 5 key galaxies at MAP parameters from mcmc_galaxy_fits.csv
    gals_m = {g.name: g for g in M.load_sparc_sample()}
    print("\n--- Pure-SI independent verification vs models.py on 5 key galaxies (at MAP) ---")
    max_dv_all = 0.0
    for gname in KEY5:
        gal = load_galaxy_raw(gname, t1, env)
        gm = gals_m[gname]
        print(f"\nGalaxy {gname}: T={gal['T']}, Q={gal['Q']}, D0={gal['D0']}+/-{gal['e_D']} (f_D={gal['f_D']}), "
              f"i0={gal['inc0']}+/-{gal['e_inc']}, N={len(gal['R0'])}, bulge={gal['has_bulge']}, "
              f"eN_tg_050={gal['eN_tg_050']:.3e}, eN_2m_050={gal['eN_2m_050']:.3e}, Tully_Nest={gal['Tully_Nest']}, "
              f"host_Nmb={gal['host_Nmb']}, host_sep={gal['host_sep_Mpc']}")
        # Check negative Vbar^2 points at fiducial M/L
        _, vb2_fid = indep_v_bar_si(gal, 1.0, 0.5, 0.7 if gal["has_bulge"] else 0.0)
        n_neg = int(np.sum(vb2_fid < 0))
        if n_neg > 0:
            print(f"  WARNING: {n_neg} points have Vbar^2 < 0 at fiducial M/L!")

        for mname in ["MOND-MLS", "MOND-Simp", "EFE-env", "EFE-free", "NFW-DM14", "Burkert"]:
            row = fits[(fits["Galaxy"] == gname) & (fits["model"] == mname)].iloc[0]
            ud = math.exp(float(row["ln_Yd_map"]))
            ub = math.exp(float(row["ln_Yb_map"])) if gal["has_bulge"] else 0.0
            dD = float(row["delta_D_map"])
            inc = float(row["inc_deg_map"])
            a0f = float(row["a0_fixed"])
            pnames = M.get_param_names(gm, mname)
            theta = np.array([float(row[f"{p}_map"]) for p in pnames])
            extra = ()
            if mname == "NFW-DM14":
                extra = (float(row["log10_M200_map"]), float(row["log10_c200_map"]))
            elif mname == "Burkert":
                extra = (float(row["log10_rho0_map"]), float(row["log10_r0_map"]))
            elif mname == "EFE-free":
                extra = (float(row["log10_e_map"]),)

            v_ind = indep_predict_kms(gal, mname, ud, ub, dD, inc, extra=extra, a0_fixed=a0f, eN_scale=float(row["eN_scale"]))
            v_mod, _ = M.predict_velocity(theta, gm, mname, a0_fixed=a0f, eN_scale=float(row["eN_scale"]))
            dv_max = float(np.max(np.abs(v_ind - v_mod)))
            max_dv_all = max(max_dv_all, dv_max)

            # Check V_bar explicitly
            _, vb2_map = indep_v_bar_si(gal, dD, ud, ub)
            vb_ind = np.sign(vb2_map) * np.sqrt(np.abs(vb2_map)) / KM_SI * math.sin(math.radians(inc)) / math.sin(math.radians(gal["inc0"]))
            _, vb_mod = M.predict_velocity(theta, gm, mname, a0_fixed=a0f, eN_scale=float(row["eN_scale"]))
            dvb_max = float(np.max(np.abs(vb_ind - vb_mod)))

            chi2_ind = float(np.sum(((gal["Vobs0"] - v_ind) / gal["e_Vobs0"]) ** 2))
            dchi2 = abs(chi2_ind - float(row["chi2_map"]))
            print(f"  {mname:10s}: max|dV|={dv_max:.2e} km/s, max|dVbar|={dvb_max:.2e}, "
                  f"chi2_ind={chi2_ind:7.2f} (csv={row['chi2_map']:7.2f}, diff={dchi2:.2e}), "
                  f"Yd={ud:.3f}, dD={dD:.3f}, i={inc:.2f}")
    print(f"\nGlobal max |V_indep - V_models.py| across 5 galaxies x 6 models = {max_dv_all:.3e} km/s")

    # Verify distance & inclination invariance of g_bar and sin(i) scaling
    gal3 = load_galaxy_raw("NGC3198", t1, env)
    r1, vb2_1 = indep_v_bar_si(gal3, 1.0, 0.5, 0.0)
    r2, vb2_2 = indep_v_bar_si(gal3, 1.25, 0.5, 0.0)
    print(f"Distance invariance check max|g_bar(1.25) - g_bar(1.0)| = {np.max(np.abs(vb2_2/r2 - vb2_1/r1)):.3e} m/s^2")
    # Check V_obs0 scaling: if V_obs0 = V_los / sin(i0), then V_true(i) = V_obs0 * sin(i0)/sin(i)
    # => V_mod(i) compared to V_obs0 is V_mod(i) * sin(i)/sin(i0)
    v_obs_i_scaled = indep_predict_kms(gal3, "MOND-MLS", 0.5, 0.0, 1.0, 75.0, a0_fixed=1.2e-10)
    v_true_75 = indep_predict_kms(gal3, "MOND-MLS", 0.5, 0.0, 1.0, gal3["inc0"], a0_fixed=1.2e-10)
    ratio = v_obs_i_scaled / v_true_75
    print(f"sin(i)/sin(i0) check (75 vs {gal3['inc0']}): ratio={ratio[0]:.6f} vs sin(75)/sin({gal3['inc0']})={math.sin(math.radians(75))/math.sin(math.radians(gal3['inc0'])):.6f}")

    # Check total Vbar^2 < 0 points across all 131 galaxies
    n_neg_tot = 0
    neg_gals = []
    for g in M.load_sparc_sample():
        vb2 = M.v_bar_sq(g, 1.0, 0.5, 0.7 if g.has_bulge else 0.0)
        k = int(np.sum(vb2 < 0))
        if k > 0:
            n_neg_tot += k
            neg_gals.append((g.name, k))
    print(f"Points with Vbar^2 < 0 at fiducial M/L across all 131 galaxies: {n_neg_tot} in {neg_gals}")

    # === CRITICAL AUDIT: Self-field contamination in build_environment.py:139! ===
    print("\n--- CRITICAL AUDIT: build_environment.py Tully 2015 self-field check ---")
    tully_g = parse_vizier_tsv(DATA_DIR / "tully2015_groups.tsv").dropna(
        subset=["_RA.icrs", "_DE.icrs", "DM", "Mlum", "logLK"]
    ).copy()
    tully_g["D_mpc"] = 10.0 ** ((tully_g["DM"].values - 25.0) / 5.0)
    tully_g = tully_g[tully_g["D_mpc"] <= 160.0].copy()
    tully_g["M_bar"] = 0.6 * (10.0 ** tully_g["logLK"].values)

    def to_xyz(ra, dec, d):
        r, dc = np.deg2rad(ra), np.deg2rad(dec)
        return np.column_stack([d * np.cos(dc) * np.cos(r), d * np.cos(dc) * np.sin(r), d * np.sin(dc)])

    tg_xyz = to_xyz(tully_g["_RA.icrs"].values, tully_g["_DE.icrs"].values, tully_g["D_mpc"].values)
    tg_mbar = tully_g["M_bar"].values
    tg_nest = tully_g["Nest"].values
    tg_nmb = tully_g["Nmb"].values
    tg_d = tully_g["D_mpc"].values
    tg_ra = tully_g["_RA.icrs"].values
    tg_dec = tully_g["_DE.icrs"].values
    g_mpc_msun = G_SI * M_SUN_SI / (MPC_SI ** 2)

    # Check top contributors for key galaxies
    check_gals = ["NGC5055", "IC2574", "NGC5033", "NGC3198", "F571-8", "NGC5985", "NGC5907", "UGC05764"]
    clean_gals = {g.name for g in M.load_sparc_sample()}
    for gname in check_gals:
        r = t1[t1["Galaxy"] == gname].iloc[0]
        e = env[env["Galaxy"] == gname].iloc[0]
        r0 = to_xyz(np.array([r["_RAJ2000"]]), np.array([r["_DEJ2000"]]), np.array([r["D"]]))[0]
        dr = tg_xyz - r0[None, :]
        dist2 = np.sum(dr ** 2, axis=1)
        dist = np.sqrt(dist2)
        mnest = int(e["Tully_Nest"])
        mask = (dist > 0.05) & ~((tg_nest == mnest) & (tg_nmb <= 1))
        g_each = g_mpc_msun * tg_mbar / (dist2 + 0.50 ** 2)
        g_each_masked = np.where(mask, g_each, 0.0)
        g_vec_all = np.linalg.norm(g_mpc_msun * np.sum((tg_mbar[mask] * (dist2[mask] + 0.50 ** 2) ** (-1.5))[:, None] * dr[mask], axis=0))
        # Now recompute excluding matched_nest completely (even if Nmb >= 2!)
        mask_no_host = (dist > 0.05) & (tg_nest != mnest)
        g_vec_no_host = np.linalg.norm(g_mpc_msun * np.sum((tg_mbar[mask_no_host] * (dist2[mask_no_host] + 0.50 ** 2) ** (-1.5))[:, None] * dr[mask_no_host], axis=0))
        # Also compute angular separation of nearest groups
        cos_ang = np.clip(
            math.sin(math.radians(r["_DEJ2000"])) * np.sin(np.deg2rad(tg_dec))
            + math.cos(math.radians(r["_DEJ2000"])) * np.cos(np.deg2rad(tg_dec))
            * np.cos(np.deg2rad(tg_ra - r["_RAJ2000"])),
            -1.0, 1.0,
        )
        ang_deg = np.rad2deg(np.arccos(cos_ang))

        top_idx = np.argsort(g_each_masked)[::-1][:4]
        print(f"\n[{gname}] D_sparc={r['D']:.2f} Mpc, matched_Nest={mnest} (Nmb={int(e['host_Nmb'])}), "
              f"eN_orig={g_vec_all/A0_REF_SI:.4e} (csv={e['eN_tg_050']:.4e}), "
              f"eN_no_host={g_vec_no_host/A0_REF_SI:.4e} (ratio={g_vec_no_host/max(g_vec_all,1e-30):.3f})")
        for idx in top_idx:
            is_self = (int(tg_nest[idx]) == mnest)
            print(f"   Nest={int(tg_nest[idx]):6d} {'<== OWN HOST!' if is_self else '             '} "
                  f"Nmb={int(tg_nmb[idx]):4d} D_grp={tg_d[idx]:6.2f} dist={dist[idx]:6.2f} Mpc "
                  f"ang={ang_deg[idx]:6.2f} deg M_bar={tg_mbar[idx]:.2e} g_i/A0={g_each[idx]/A0_REF_SI:.4e}")

    # Check ALL 131 clean galaxies for own-host contamination (>10% change when excluding matched_nest)
    print("\n--- All clean galaxies where excluding own Tully group (Nmb>=2) drops eN by >20% ---")
    n_contam = 0
    contam_rows = []
    for _, r in t1[t1["Galaxy"].isin(clean_gals)].iterrows():
        e = env[env["Galaxy"] == r["Galaxy"]].iloc[0]
        mnest = int(e["Tully_Nest"])
        if mnest <= 0 or int(e["host_Nmb"]) <= 1:
            continue
        r0 = to_xyz(np.array([r["_RAJ2000"]]), np.array([r["_DEJ2000"]]), np.array([r["D"]]))[0]
        dr = tg_xyz - r0[None, :]
        dist2 = np.sum(dr ** 2, axis=1)
        dist = np.sqrt(dist2)
        mask = (dist > 0.05) & ~((tg_nest == mnest) & (tg_nmb <= 1))
        mask_nh = (dist > 0.05) & (tg_nest != mnest)
        g_all = np.linalg.norm(g_mpc_msun * np.sum((tg_mbar[mask] * (dist2[mask] + 0.50 ** 2) ** (-1.5))[:, None] * dr[mask], axis=0))
        g_nh = np.linalg.norm(g_mpc_msun * np.sum((tg_mbar[mask_nh] * (dist2[mask_nh] + 0.50 ** 2) ** (-1.5))[:, None] * dr[mask_nh], axis=0))
        ratio = g_nh / max(g_all, 1e-30)
        if ratio < 0.8 or ratio > 1.25:
            n_contam += 1
            contam_rows.append((r["Galaxy"], mnest, int(e["host_Nmb"]), float(e["host_sep_Mpc"]),
                                g_all / A0_REF_SI, g_nh / A0_REF_SI, ratio))
    contam_rows.sort(key=lambda x: x[4], reverse=True)
    print(f"Found {n_contam} clean galaxies where own host group (Nmb>=2) shifts eN_tg_050 by >20%:")
    for row in contam_rows[:20]:
        print(f"  {row[0]:12s} Nest={row[1]:6d} Nmb={row[2]:4d} host_sep={row[3]:5.2f} Mpc  "
              f"eN_orig={row[4]:.4e}  eN_no_host={row[5]:.4e}  ratio={row[6]:.3f}")


def fit_mle_and_laplace(g, mname: str, M, a0_fixed: float = 1.2e-10, eN_scale: float = 1.0,
                        custom_bounds=None, custom_prior_fn=None):
    bounds = custom_bounds if custom_bounds is not None else M.get_bounds(g, mname)
    # 1) MAP with (optional custom) prior
    def neg_lp(x):
        if custom_prior_fn is None:
            lp = M.log_prior(x, g, mname)
        else:
            lp = custom_prior_fn(x, g, mname)
        if not math.isfinite(lp):
            return 1e30
        ll = M.log_likelihood(x, g, mname, a0_fixed=a0_fixed, eN_scale=eN_scale)
        return -(lp + ll) if math.isfinite(ll) else 1e30

    best_x, best_f = None, np.inf
    for x0 in M._initial_guesses(g, mname):
        x0c = np.clip(x0, [b[0] + 1e-6 for b in bounds], [b[1] - 1e-6 for b in bounds])
        res = optimize.minimize(neg_lp, x0c, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250})
        if res.fun < best_f and np.isfinite(res.fun):
            best_f, best_x = float(res.fun), res.x.copy()
    if best_x is None:
        return None, np.nan, np.nan, np.nan
    logp_map = -best_f
    ll_at_map = M.log_likelihood(best_x, g, mname, a0_fixed=a0_fixed, eN_scale=eN_scale)
    chi2_at_map = M.chi2_data(best_x, g, mname, a0_fixed=a0_fixed, eN_scale=eN_scale)
    if custom_prior_fn is None:
        lnz_lap = M.laplace_log_evidence(best_x, logp_map, g, mname, a0_fixed=a0_fixed, eN_scale=eN_scale)
    else:
        lnz_lap = np.nan
    return best_x, logp_map, ll_at_map, chi2_at_map, lnz_lap


def section2_priors_aic_bic_cv(fits: pd.DataFrame, ga: dict, M) -> None:
    print("\n" + "=" * 80)
    print("SECTION 2: PRIORS / LINDLEY EFFECT, AIC/BIC AUDIT & 5-FOLD RADIAL CV")
    print("=" * 80)

    gals = M.load_sparc_sample()
    gmap = {g.name: g for g in gals}
    a0_mls = ga["models"]["MOND-MLS"]["a0_med"]
    a0_simp = ga["models"]["MOND-Simp"]["a0_med"]
    a0_efe = ga["models"]["EFE-env"]["a0_med"]

    # 2A. Audit exact AIC/BIC formulas in run_mcmc_sparc.py + global Occam adjustment
    print("\n--- 2A. Audit of model_comparison_summary.csv (AIC, BIC, lnZ_IS, ESS, Laplace fallbacks) ---")
    sdf = pd.read_csv(RESULTS_DIR / "model_comparison_summary.csv")
    print(sdf[["model", "k_tot", "dof", "n_valid_Lap", "min_ESS", "med_ESS", "dAIC_vs_MLS", "dBIC_vs_MLS", "dlnZ_vs_MLS"]].to_string(index=False))

    # Check how many galaxies hit low ESS (<120) or prior boundaries
    print("\n--- Low ESS (< 120) galaxies across models ---")
    low_ess = fits[fits["ESS"] < 120.0]
    print(f"Total chain fits with ESS < 120: {len(low_ess)} / {len(fits)}")
    if len(low_ess):
        print(low_ess[["Galaxy", "model", "ESS", "lnZ_IS", "lnZ_IS_se", "lnZ_Lap"]].sort_values("ESS").head(15).to_string(index=False))

    # Check NFW-DM14 effective k penalty in BIC (if c200 is prior-constrained vs free)
    n_pts = 3034
    mls_row = sdf[sdf["model"] == "MOND-MLS"].iloc[0]
    nfw_row = sdf[sdf["model"] == "NFW-DM14"].iloc[0]
    bur_row = sdf[sdf["model"] == "Burkert"].iloc[0]
    nfwf_row = sdf[sdf["model"] == "NFW-free"].iloc[0]
    print(f"\nBIC sensitivity check (current code uses k_tot=685 for NFW-DM14 and global ln(3034)={math.log(n_pts):.3f}):")
    bic_dm14_k1 = (685 - 131) * math.log(n_pts) - 2.0 * nfw_row["logL_map"]
    print(f"  dBIC(NFW-DM14 - MLS): reported={nfw_row['dBIC_vs_MLS']:+.1f} | if c200 NOT counted as full free param (k=554)={bic_dm14_k1 - mls_row['BIC']:+.1f}")
    # Per-galaxy BIC: sum_j (k_j * ln(N_j) - 2 logL_j)
    for mn in ["Burkert", "NFW-free", "NFW-DM14", "MOND-MLS-free-a0", "MOND-Simp-free-a0", "EFE-free", "EFE-env", "MOND-MLS", "MOND-Simp"]:
        sub = fits[fits["model"] == mn]
        bic_pg = float(np.sum(sub["k_tot"] * np.log(sub["npts"]) - 2.0 * sub["logL_map"]))
        if mn == "MOND-MLS":
            bic_pg_ref = bic_pg + math.log(n_pts)  # +1 global param
        sub_mls = fits[fits["model"] == "MOND-MLS"]
        ref_pg = float(np.sum(sub_mls["k_tot"] * np.log(sub_mls["npts"]) - 2.0 * sub_mls["logL_map"])) + math.log(n_pts)
        kg = 1 if mn in ("MOND-MLS", "MOND-Simp", "EFE-env", "EFE-free") else 0
        print(f"  Per-gal BIC {mn:18s}: dBIC_pg vs MLS = {(bic_pg + kg * math.log(n_pts)) - ref_pg:+8.1f}  "
              f"| sum(chi2_map)={sub['chi2_map'].sum():8.1f} | med(chi2_map/dof)={np.median(sub['chi2_map']/sub['dof']):.3f}")

    # 2B. Check Lindley's paradox / prior volume sensitivity analytically (exact shift for interior posteriors!)
    print("\n--- 2B. Prior Volume (Lindley Effect) Analysis across 131 galaxies ---")
    # Exact analytical shift if posterior lies well inside flat box:
    # changing box width from W0 to W1 shifts lnZ by -N_gal * ln(W1 / W0) per galaxy!
    d_m200_0 = M.LOG10_M200_BOUNDS[1] - M.LOG10_M200_BOUNDS[0]  # 5.5
    d_c200_0 = M.LOG10_C200_BOUNDS[1] - M.LOG10_C200_BOUNDS[0]  # 2.4
    d_rho0_0 = M.LOG10_RHO0_BUR_BOUNDS[1] - M.LOG10_RHO0_BUR_BOUNDS[0]  # 6.0
    d_r0_0 = M.LOG10_R0_BUR_BOUNDS[1] - M.LOG10_R0_BUR_BOUNDS[0]  # 3.0
    d_a0_0 = M.LOG10_A0_BOUNDS[1] - M.LOG10_A0_BOUNDS[0]  # 3.0
    d_e_0 = M.LOG10_E_BOUNDS[1] - M.LOG10_E_BOUNDS[0]  # 4.5
    print(f"  Current flat prior widths & penalty per galaxy (x131 total):")
    print(f"    NFW-DM14:         M200={d_m200_0:.1f} -> -ln={-math.log(d_m200_0):.3f}/gal ({-131*math.log(d_m200_0):+.1f} tot) + DM14 N(0.11 dex)")
    print(f"    NFW-free:         M200={d_m200_0:.1f}, c200={d_c200_0:.1f} -> -ln={-math.log(d_m200_0*d_c200_0):.3f}/gal ({-131*math.log(d_m200_0*d_c200_0):+.1f} tot)")
    print(f"    Burkert:          rho0={d_rho0_0:.1f}, r0={d_r0_0:.1f} -> -ln={-math.log(d_rho0_0*d_r0_0):.3f}/gal ({-131*math.log(d_rho0_0*d_r0_0):+.1f} tot)")
    print(f"    MOND-MLS-free-a0: a0={d_a0_0:.1f} -> -ln={-math.log(d_a0_0):.3f}/gal ({-131*math.log(d_a0_0):+.1f} tot)")
    print(f"    EFE-free:         log10_e={d_e_0:.1f} -> -ln={-math.log(d_e_0):.3f}/gal ({-131*math.log(d_e_0):+.1f} tot)")
    print(f"  If NFW-DM14 M200 prior widened [7,16] (W=9) vs narrowed [10,13.5] (W=3.5): shift = {-131*math.log(9/3.5):+.1f} nats")
    print(f"  If Burkert prior widened [3,12]x[-1,3] (W=36) vs narrowed [5.5,9.5]x[0,2] (W=8): shift = {-131*math.log(36/8):+.1f} nats")
    print(f"  NOTE: Because dlnZ(Burkert-MLS)=+2357 and dlnZ(NFW-DM14-MLS)=+1010, Lindley shifts of ~100-200 nats DO NOT flip global ranking,")
    print(f"        BUT on individual galaxies (~1-3 nats!) AND for NFW-free vs NFW-DM14 (+226 nats!), prior choice strongly matters!")

    # Check actual empirical parameter ranges & boundary hits across all 131 galaxies
    print("\n--- Empirical MAP/median parameter ranges & prior boundary proximity ---")
    checks = [
        ("NFW-DM14", "log10_M200", M.LOG10_M200_BOUNDS),
        ("NFW-free", "log10_M200", M.LOG10_M200_BOUNDS),
        ("NFW-free", "log10_c200", M.LOG10_C200_BOUNDS),
        ("Burkert", "log10_rho0", M.LOG10_RHO0_BUR_BOUNDS),
        ("Burkert", "log10_r0", M.LOG10_R0_BUR_BOUNDS),
        ("MOND-MLS-free-a0", "log10_a0", M.LOG10_A0_BOUNDS),
        ("MOND-Simp-free-a0", "log10_a0", M.LOG10_A0_BOUNDS),
        ("EFE-free", "log10_e", M.LOG10_E_BOUNDS),
    ]
    for mn, col, (lo, hi) in checks:
        sub = fits[fits["model"] == mn]
        vals = sub[f"{col}_med"].values
        mvals = sub[f"{col}_map"].values
        n_lo = int(np.sum(mvals < lo + 0.05))
        n_hi = int(np.sum(mvals > hi - 0.05))
        print(f"  {mn:18s} {col:12s} bounds=[{lo:5.1f},{hi:5.1f}]  med range=[{vals.min():6.2f},{vals.max():6.2f}]  "
              f"p5/p95=[{np.percentile(vals,5):6.2f},{np.percentile(vals,95):6.2f}]  MAP near lo/hi={n_lo:2d}/{n_hi:2d}")

    # Check Burkert rho0*r0 correlation! (Unpenalized flat prior vs physical surface density!)
    bur_f = fits[fits["model"] == "Burkert"]
    surf_d = bur_f["log10_rho0_med"].values + bur_f["log10_r0_med"].values  # log10(Msun/kpc^2) -> -6 for pc^2
    print(f"  Burkert log10(rho0*r0 [Msun/pc^2]): med={np.median(surf_d-6):.2f}, p5={np.percentile(surf_d-6,5):.2f}, p95={np.percentile(surf_d-6,95):.2f}, std={np.std(surf_d):.2f}")

    # Check exact Occam penalty for EFE-env-scaled (report/code used hardcoded -1.5!)
    a0_coarse = np.linspace(-10.05, -9.75, 19)
    beta_grid = np.array([0.0, 0.3, 1.0, 3.0, 10.0, 25.0, 50.0, 100.0, 200.0])
    rows_b = ga["efe_beta_scan"]["rows"]
    lnz_b = np.array([r["lnZ_marg_over_a0"] for r in rows_b])
    log_b = np.log10(np.maximum(beta_grid[1:], 1e-6))
    # Rough uniform-in-log10(beta) Occam penalty over [0.3, 200]
    p_b = np.exp(lnz_b[1:] - np.max(lnz_b[1:]))
    norm_b = integrate.trapezoid(p_b, log_b)
    occam_b_exact = math.log(norm_b) - math.log(log_b[-1] - log_b[0])
    print(f"\n  Hardcoded beta Occam check: code used -1.50 nats | approx uniform-in-log10(beta in [0.3,200]) = {occam_b_exact:+.2f} nats")

    # Check Laplace fallback bug in fit_global_and_profile.py!
    mls_curve = np.array(ga["models"]["MOND-MLS"]["sum_logZ_curve"])
    mls_grid = np.array(ga["grid_log10_a0"])
    mls_c2 = np.array(ga["models"]["MOND-MLS"]["sum_chi2_curve"])
    jumps = np.diff(mls_curve)
    print(f"  MOND-MLS sum_logZ_curve around peak (idx 10..20):")
    for i in range(12, 22):
        print(f"    a0={10**mls_grid[i]*1e10:.3f}e-10  sum_lnZ={mls_curve[i]:10.2f}  sum_chi2={mls_c2[i]:9.2f}")

    # 2C. Check true MLE (no prior penalty on NFW-DM14? Actually with nuisance priors we compare fixed-prior MAP vs MLE-data)
    # and 5-FOLD RADIAL CROSS-VALIDATION on 10 complex galaxies!
    print("\n--- 2C. 5-Fold Cross-Validation by Radial Points (Out-of-Sample Log-Likelihood) ---")
    cv_models = [
        ("Burkert", a0_mls, 1.0, 2),
        ("NFW-DM14", a0_mls, 1.0, 2),
        ("NFW-free", a0_mls, 1.0, 2),
        ("MOND-MLS", a0_mls, 1.0, 0),
        ("MOND-Simp", a0_simp, 1.0, 0),
        ("EFE-env", a0_efe, 1.0, 0),
        ("EFE-free", a0_simp, 1.0, 1),
        ("MOND-MLS-free-a0", a0_mls, 1.0, 1),
    ]
    cv_rows = []
    # Two CV schemes: (a) interleaved/stratified modulo-5 folds (checks general fit across radius),
    # (b) outer-20% holdout (extrapolation test: checks outer rotation curve / EFE!)
    for gname in CV10:
        g = gmap[gname]
        n = g.npts
        # Interleaved 5-fold (deterministic, covers entire radial range in every train split)
        fold_ids = np.arange(n) % 5
        # Outer 20% holdout (at least 2 points)
        n_out = max(2, n // 5)
        out_mask = np.zeros(n, dtype=bool)
        out_mask[-n_out:] = True

        rec = {"Galaxy": gname, "npts": n, "Q": g.Q, "inc0": g.inc0_deg}
        for mname, a0f, esc, _ in cv_models:
            oos_ll_5f = 0.0
            oos_chi2_5f = 0.0
            for f in range(5):
                tr = fold_ids != f
                te = fold_ids == f
                g_tr = M.GalaxyData(**{
                    **g.__dict__,
                    "R0": g.R0[tr], "Vobs0": g.Vobs0[tr], "e_Vobs0": g.e_Vobs0[tr],
                    "Vgas0": g.Vgas0[tr], "Vdisk0": g.Vdisk0[tr], "Vbul0": g.Vbul0[tr],
                    "SBdisk_r": g.SBdisk_r[tr], "SBbul_r": g.SBbul_r[tr],
                })
                g_te = M.GalaxyData(**{
                    **g.__dict__,
                    "R0": g.R0[te], "Vobs0": g.Vobs0[te], "e_Vobs0": g.e_Vobs0[te],
                    "Vgas0": g.Vgas0[te], "Vdisk0": g.Vdisk0[te], "Vbul0": g.Vbul0[te],
                    "SBdisk_r": g.SBdisk_r[te], "SBbul_r": g.SBbul_r[te],
                })
                tm, _ = M.fit_map(g_tr, mname, a0_fixed=a0f, eN_scale=esc)
                oos_ll_5f += M.log_likelihood(tm, g_te, mname, a0_fixed=a0f, eN_scale=esc)
                oos_chi2_5f += M.chi2_data(tm, g_te, mname, a0_fixed=a0f, eN_scale=esc)
            # Outer holdout
            tr_o = ~out_mask
            g_tro = M.GalaxyData(**{
                **g.__dict__,
                "R0": g.R0[tr_o], "Vobs0": g.Vobs0[tr_o], "e_Vobs0": g.e_Vobs0[tr_o],
                "Vgas0": g.Vgas0[tr_o], "Vdisk0": g.Vdisk0[tr_o], "Vbul0": g.Vbul0[tr_o],
                "SBdisk_r": g.SBdisk_r[tr_o], "SBbul_r": g.SBbul_r[tr_o],
            })
            g_teo = M.GalaxyData(**{
                **g.__dict__,
                "R0": g.R0[out_mask], "Vobs0": g.Vobs0[out_mask], "e_Vobs0": g.e_Vobs0[out_mask],
                "Vgas0": g.Vgas0[out_mask], "Vdisk0": g.Vdisk0[out_mask], "Vbul0": g.Vbul0[out_mask],
                "SBdisk_r": g.SBdisk_r[out_mask], "SBbul_r": g.SBbul_r[out_mask],
            })
            tmo, _ = M.fit_map(g_tro, mname, a0_fixed=a0f, eN_scale=esc)
            oos_ll_out = M.log_likelihood(tmo, g_teo, mname, a0_fixed=a0f, eN_scale=esc)
            rec[f"ll5f_{mname}"] = oos_ll_5f
            rec[f"chi25f_{mname}"] = oos_chi2_5f
            rec[f"llout_{mname}"] = oos_ll_out
        cv_rows.append(rec)

    cvdf = pd.DataFrame(cv_rows)
    print("\n5-fold OOS log-likelihood DELTA vs MOND-MLS (positive = BETTER out-of-sample than MOND-MLS):")
    cols_print = ["Galaxy", "npts"]
    for mname, _, _, _ in cv_models:
        if mname == "MOND-MLS":
            continue
        cvdf[f"d5f_{mname}"] = cvdf[f"ll5f_{mname}"] - cvdf["ll5f_MOND-MLS"]
        cols_print.append(f"d5f_{mname}")
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print(cvdf[cols_print].round(1).to_string(index=False))

    print("\nSum over 10 galaxies (5-fold OOS dlogL vs MLS  |  OOS chi2  |  Outer-20% dlogL vs MLS):")
    for mname, _, _, _ in cv_models:
        d5 = float((cvdf[f"ll5f_{mname}"] - cvdf["ll5f_MOND-MLS"]).sum())
        c5 = float(cvdf[f"chi25f_{mname}"].sum())
        do = float((cvdf[f"llout_{mname}"] - cvdf["llout_MOND-MLS"]).sum())
        print(f"  {mname:18s}: dOOS_5f={d5:+8.1f}  |  OOS_chi2={c5:8.1f}  |  dOOS_outer20={do:+8.1f}")

    # Also print WITHOUT IC4202/F571-8 (the extreme edge-on outliers!)
    cv_no_edge = cvdf[~cvdf["Galaxy"].isin(["IC4202", "F571-8", "NGC5907"])]
    print("\nSum over 7 NON-edge-on galaxies (excl. IC4202, F571-8, NGC5907):")
    for mname, _, _, _ in cv_models:
        d5 = float((cv_no_edge[f"ll5f_{mname}"] - cv_no_edge["ll5f_MOND-MLS"]).sum())
        c5 = float(cv_no_edge[f"chi25f_{mname}"].sum())
        do = float((cv_no_edge[f"llout_{mname}"] - cv_no_edge["llout_MOND-MLS"]).sum())
        print(f"  {mname:18s}: dOOS_5f={d5:+8.1f}  |  OOS_chi2={c5:8.1f}  |  dOOS_outer20={do:+8.1f}")

    # Also check: true unconstrained (in-box) MLE for MOND-MLS vs NFW-DM14 vs Burkert on KEY5
    # to check how much priors pull logL_map away from logL_mle!
    print("\n--- Check MAP vs looser-prior MLE log-likelihood on 5 key galaxies ---")
    for gname in KEY5:
        g = gmap[gname]
        # Relax Yd/Yb sigma to 1.0 dex, D/i to 5x reported error (within wide box)
        def loose_prior(x, gg, mn):
            return 0.0  # pure flat MLE inside bounds
        line = [f"{gname:8s}"]
        for mname, a0f in [("NFW-DM14", a0_mls), ("Burkert", a0_mls), ("MOND-MLS", a0_mls), ("EFE-env", a0_efe)]:
            b = M.get_bounds(g, mname)
            _, _, ll_map, c2_map, _ = fit_mle_and_laplace(g, mname, M, a0_fixed=a0f)
            _, _, ll_mle, c2_mle, _ = fit_mle_and_laplace(g, mname, M, a0_fixed=a0f, custom_bounds=b, custom_prior_fn=loose_prior)
            line.append(f"{mname}:chi2(MAP={c2_map:5.1f},MLE={c2_mle:5.1f})")
        print("  " + " | ".join(line))


def hier_sigma_int(x: np.ndarray, sig: np.ndarray) -> dict:
    mu_grid = np.linspace(np.median(x) - 0.5, np.median(x) + 0.5, 201)
    si_grid = np.linspace(0.0, 0.80, 201)
    MM, SS = np.meshgrid(mu_grid, si_grid, indexing="ij")
    var = sig[None, None, :] ** 2 + SS[:, :, None] ** 2
    ll = -0.5 * np.sum(((x[None, None, :] - MM[:, :, None]) ** 2) / var + np.log(2.0 * np.pi * var), axis=2)
    post = np.exp(ll - np.max(ll))
    p_si = integrate.trapezoid(post, mu_grid, axis=0)
    p_si /= integrate.trapezoid(p_si, si_grid)
    cdf = integrate.cumulative_trapezoid(p_si, si_grid, initial=0.0)
    si16, si50, si84 = np.interp([0.16, 0.50, 0.84], cdf, si_grid)
    w = 1.0 / np.maximum(sig ** 2, 1e-8)
    mu_ivw = float(np.sum(w * x) / np.sum(w))
    chi2_red = float(np.sum(((x - mu_ivw) / sig) ** 2) / max(len(x) - 1, 1))
    return {
        "n": len(x),
        "sigma_int": float(si50),
        "p16": float(si16),
        "p84": float(si84),
        "raw_std": float(np.std(x, ddof=1)),
        "mad": float(1.4826 * np.median(np.abs(x - np.median(x)))),
        "mu_ivw": mu_ivw,
        "chi2_red_univ": chi2_red,
    }


def section3_attack_main_findings(t1: pd.DataFrame, env: pd.DataFrame, fits: pd.DataFrame, ga: dict, M) -> None:
    print("\n" + "=" * 80)
    print("SECTION 3: ATTACKING MAIN FINDINGS (a0 SCATTER & EFE SIGNAL)")
    print("=" * 80)

    gals = M.load_sparc_sample()
    gmap = {g.name: g for g in gals}
    a0_mls = ga["models"]["MOND-MLS"]["a0_med"]
    a0_simp = ga["models"]["MOND-Simp"]["a0_med"]
    a0_efe = ga["models"]["EFE-env"]["a0_med"]

    # === 3A: Attack sigma_int(log10 a0) = 0.459 dex ===
    print("\n--- 3A. Attacking sigma_int(log10 a0) = 0.459 dex (MOND-MLS-free-a0) ---")
    fa0 = fits[fits["model"] == "MOND-MLS-free-a0"].copy()
    mls = fits[fits["model"] == "MOND-MLS"].set_index("Galaxy")
    fa0["chi2_red_MLS"] = (fa0["Galaxy"].map(mls["chi2_med"]) / fa0["Galaxy"].map(mls["dof"])).values
    fa0["chi2_MLS"] = fa0["Galaxy"].map(mls["chi2_med"]).values
    fa0["chi2_red_free"] = fa0["chi2_med"] / fa0["dof"]
    fa0["sig_a0"] = 0.5 * (fa0["log10_a0_p84"] - fa0["log10_a0_p16"])
    fa0["z_from_global"] = (fa0["log10_a0_med"] - math.log10(a0_mls)) / fa0["sig_a0"]
    fa0["D_pull"] = (fa0["delta_D_med"] - 1.0) / (fa0["e_D"] / fa0["D0"])
    fa0["i_pull"] = (fa0["inc_deg_med"] - fa0["inc0"]) / fa0["e_inc"]

    # Show top 15 outliers in |z_from_global| and in |log10_a0_med - global|
    print("\nTop 15 extreme log10_a0_med outliers in MOND-MLS-free-a0:")
    fa0["abs_dev"] = np.abs(fa0["log10_a0_med"] - math.log10(a0_mls))
    cols = ["Galaxy", "T", "Q", "inc0", "has_bulge", "log10_a0_med", "sig_a0", "z_from_global",
            "chi2_red_MLS", "chi2_red_free", "Yd_med", "D_pull", "i_pull"]
    print(fa0.sort_values("abs_dev", ascending=False)[cols].head(15).round(3).to_string(index=False))

    # Show top 10 driving chi2_univ (z_from_global^2)
    fa0["z2"] = fa0["z_from_global"] ** 2
    print(f"\nSum(z^2) around global a0 = {fa0['z2'].sum():.1f}; top 10 galaxies carry {100*fa0.sort_values('z2', ascending=False)['z2'].head(10).sum()/fa0['z2'].sum():.1f}%!")
    print(fa0.sort_values("z2", ascending=False)[["Galaxy", "Q", "inc0", "has_bulge", "log10_a0_med", "sig_a0", "z2", "chi2_red_MLS", "chi2_red_free"]].head(10).round(3).to_string(index=False))

    # Compare subsets & trimming!
    subsets = [
        ("Full sample (131)", np.ones(len(fa0), dtype=bool)),
        ("Trim 10% worst chi2_red_MLS", fa0["chi2_red_MLS"] <= np.percentile(fa0["chi2_red_MLS"], 90)),
        ("Trim 10% worst chi2_MLS (abs)", fa0["chi2_MLS"] <= np.percentile(fa0["chi2_MLS"], 90)),
        ("Trim 10% worst chi2_red_free", fa0["chi2_red_free"] <= np.percentile(fa0["chi2_red_free"], 90)),
        ("Trim 20% worst chi2_red_MLS", fa0["chi2_red_MLS"] <= np.percentile(fa0["chi2_red_MLS"], 80)),
        ("Trim 10% worst |log10_a0 dev|", fa0["abs_dev"] <= np.percentile(fa0["abs_dev"], 90)),
        ("Good fits only (chi2_r_MLS < 2)", fa0["chi2_red_MLS"] < 2.0),
        ("Very good fits (chi2_r_free < 1.5)", fa0["chi2_red_free"] < 1.5),
        ("Q=1 only", fa0["Q"] == 1),
        ("Q=2 only", fa0["Q"] == 2),
        ("No bulge", ~fa0["has_bulge"]),
        ("Inc in [40, 80] deg (no edge/face)", (fa0["inc0"] >= 40) & (fa0["inc0"] <= 80)),
        ("Q=1, no bulge, Inc[40,80], chi2_r_f<2", (fa0["Q"] == 1) & (~fa0["has_bulge"]) & (fa0["inc0"] >= 40) & (fa0["inc0"] <= 80) & (fa0["chi2_red_free"] < 2.0)),
        ("First 40 gals (same as [SYNTHETIC]!)", fa0["Galaxy"].isin([g.name for g in gals[:40]])),
        ("Exclude |log10_a0 - (-9.94)| > 1.0", fa0["abs_dev"] <= 1.0),
        ("Exclude near prior bounds ([-11.3,-8.7])", (fa0["log10_a0_med"] > -11.3) & (fa0["log10_a0_med"] < -8.7)),
    ]
    print("\n--- sigma_int(log10 a0) & correlations across trimmed/clean subsets ---")
    print(f"{'Subset':40s} {'N':>3s} {'sig_int':>7s} {'[16,84]':>13s} {'raw_std':>7s} {'MAD':>6s} {'c2r_u':>6s} {'rho(SB)':>8s} {'p(SB)':>9s} {'rho(T)':>7s} {'p(T)':>9s}")
    for lbl, m in subsets:
        sub = fa0[m]
        if len(sub) < 8:
            continue
        hs = hier_sigma_int(sub["log10_a0_med"].values, sub["sig_a0"].values)
        r_sb, p_sb = stats.spearmanr(np.log10(np.maximum(sub["SBeff"].values, 1e-3)), sub["log10_a0_med"].values)
        r_t, p_t = stats.spearmanr(sub["T"].values, sub["log10_a0_med"].values)
        print(f"{lbl:40s} {hs['n']:3d} {hs['sigma_int']:7.3f} [{hs['p16']:.3f},{hs['p84']:.3f}] "
              f"{hs['raw_std']:7.3f} {hs['mad']:6.3f} {hs['chi2_red_univ']:6.2f} "
              f"{r_sb:+8.3f} {p_sb:9.2e} {r_t:+7.3f} {p_t:9.2e}")

    # Test RELAXED nuisance priors (2x sigma on D, i, 0.2 dex on Yd/Yb) + sigma_floor = 3 km/s on ALL 131 galaxies via fast MAP!
    print("\n--- Test: Relaxing nuisance priors & adding sigma_floor on ALL 131 galaxies (MOND-MLS-free-a0 MAP) ---")
    for lbl, sig_y_dex, mult_di, s_floor in [
        ("Baseline (0.1 dex, 1x D/i, fl=0)", 0.10, 1.0, 0.0),
        ("Relax M/L only (0.2 dex, 1x, fl=0)", 0.20, 1.0, 0.0),
        ("Relax D,i only (0.1 dex, 2x, fl=0)", 0.10, 2.0, 0.0),
        ("Relax all + fl=3 km/s", 0.20, 2.0, 3.0),
        ("Baseline priors + fl=5 km/s", 0.10, 1.0, 5.0),
    ]:
        a0_hats = []
        sig_ys = sig_y_dex * math.log(10.0)
        for g in gals:
            gu = M.GalaxyData(**{**g.__dict__, "e_Vobs0": np.sqrt(g.e_Vobs0 ** 2 + s_floor ** 2)}) if s_floor > 0 else g
            b = M.get_bounds(gu, "MOND-MLS-free-a0")
            # widen D/i bounds if mult_di > 1
            if mult_di > 1.0:
                idx_d = 2 if gu.has_bulge else 1
                sd = max(gu.e_D / gu.D0, 1e-3) * mult_di
                b[idx_d] = (max(0.15, 1.0 - 6.0 * sd), 1.0 + 6.0 * sd)
                b[idx_d + 1] = (max(5.0, gu.inc0_deg - 6.0 * gu.e_inc_deg * mult_di), min(90.0, gu.inc0_deg + 6.0 * gu.e_inc_deg * mult_di))
            def neg_lp_r(x):
                for v, (lo, hi) in zip(x, b):
                    if v < lo or v > hi or not math.isfinite(v):
                        return 1e30
                idx = 0
                lp = -0.5 * ((x[idx] - M.LOG_UPS_DISK_MU) / sig_ys) ** 2; idx += 1
                if gu.has_bulge:
                    lp += -0.5 * ((x[idx] - M.LOG_UPS_BUL_MU) / sig_ys) ** 2; idx += 1
                sd_use = max(gu.e_D / gu.D0, 1e-3) * mult_di
                lp += -0.5 * ((x[idx] - 1.0) / sd_use) ** 2; idx += 1
                lp += -0.5 * ((x[idx] - gu.inc0_deg) / (gu.e_inc_deg * mult_di)) ** 2
                ll = M.log_likelihood(x, gu, "MOND-MLS-free-a0")
                return -(lp + ll) if math.isfinite(ll) else 1e30
            best_x, best_f = None, 1e30
            for x0 in M._initial_guesses(gu, "MOND-MLS-free-a0"):
                x0c = np.clip(x0, [bb[0] + 1e-5 for bb in b], [bb[1] - 1e-5 for bb in b])
                res = optimize.minimize(neg_lp_r, x0c, method="L-BFGS-B", bounds=b, options={"maxiter": 150})
                if res.fun < best_f:
                    best_f, best_x = float(res.fun), res.x.copy()
            a0_hats.append(float(best_x[-1]))
        arr = np.array(a0_hats)
        r_sb, p_sb = stats.spearmanr([math.log10(max(g.SBeff, 1e-3)) for g in gals], arr)
        r_t, p_t = stats.spearmanr([g.T for g in gals], arr)
        # Also trim 10% worst dev
        mad = 1.4826 * np.median(np.abs(arr - np.median(arr)))
        print(f"  {lbl:36s}: raw_std={np.std(arr,ddof=1):.3f}, MAD={mad:.3f}, med={np.median(arr):.3f}, "
              f"rho(SB)={r_sb:+.3f} (p={p_sb:.1e}), rho(T)={r_t:+.3f} (p={p_t:.1e})")

    # === 3B: Attack EFE signal (NGC5055, IC2574, NGC5033) ===
    print("\n--- 3B. DECOMPOSITION OF EFE SIGNAL: a0-shift vs REAL e_env! ---")
    simp = fits[fits["model"] == "MOND-Simp"].set_index("Galaxy")
    efenv = fits[fits["model"] == "EFE-env"].set_index("Galaxy")
    efree = fits[fits["model"] == "EFE-free"].set_index("Galaxy")

    # Compute pure EFE at FIXED a0 = a0_efe = 1.2961e-10 (e=e_env vs e=0!)
    decomp = []
    for g in gals:
        # 1) MOND-Simp at a0_simp (1.197e-10)
        t0, lp0, _, c0, lz0 = fit_mle_and_laplace(g, "MOND-Simp", M, a0_fixed=a0_simp)
        # 2) MOND-Simp at a0_efe (1.296e-10, e=0!)  <-- separates a0 shift from e_env!
        t1x, lp1, _, c1, lz1 = fit_mle_and_laplace(g, "MOND-Simp", M, a0_fixed=a0_efe)
        # 3) EFE-env at a0_efe (1.296e-10, e=e_env!)
        t2, lp2, _, c2, lz2 = fit_mle_and_laplace(g, "EFE-env", M, a0_fixed=a0_efe)
        lz0_u = lz0 if np.isfinite(lz0) else lp0
        lz1_u = lz1 if np.isfinite(lz1) else lp1
        lz2_u = lz2 if np.isfinite(lz2) else lp2
        e_mond = float(M.eN_to_e_simple(g.eN_tg_050 * (1.2e-10 / a0_efe)))
        decomp.append({
            "Galaxy": g.name,
            "eN_tg_050": g.eN_tg_050,
            "e_env_mond": e_mond,
            "dlnZ_IS_total": float(efenv.loc[g.name, "lnZ_IS"] - simp.loc[g.name, "lnZ_IS"]),
            "dlnZ_Lap_total": float(lz2_u - lz0_u),
            "dlnZ_a0_shift": float(lz1_u - lz0_u),
            "dlnZ_pure_EFE": float(lz2_u - lz1_u),
            "dchi2_total": float(c0 - c2),
            "dchi2_a0_shift": float(c0 - c1),
            "dchi2_pure_EFE": float(c1 - c2),
        })
    ddf = pd.DataFrame(decomp)
    print(f"\nSUM across all 131 galaxies (Laplace):")
    print(f"  EFE-env(1.296) - Simp(1.197) [TOTAL]:     dlnZ = {ddf['dlnZ_Lap_total'].sum():+7.2f}  |  dchi2 = {ddf['dchi2_total'].sum():+7.1f}")
    print(f"  Simp(1.296, e=0) - Simp(1.197) [a0 SHIFT]: dlnZ = {ddf['dlnZ_a0_shift'].sum():+7.2f}  |  dchi2 = {ddf['dchi2_a0_shift'].sum():+7.1f}")
    print(f"  EFE-env(1.296) - Simp(1.296) [PURE EFE]:   dlnZ = {ddf['dlnZ_pure_EFE'].sum():+7.2f}  |  dchi2 = {ddf['dchi2_pure_EFE'].sum():+7.1f}")
    # Also check sum without NGC5055, IC2574, NGC5033 and WITHOUT NGC5055 alone
    for ex_name, ex_list in [("excl NGC5055", ["NGC5055"]), ("excl top-3 (NGC5055,IC2574,NGC5033)", ["NGC5055", "IC2574", "NGC5033"])]:
        sub = ddf[~ddf["Galaxy"].isin(ex_list)]
        print(f"  [{ex_name}] TOTAL dlnZ_IS={sub['dlnZ_IS_total'].sum():+6.2f} | TOTAL dlnZ_Lap={sub['dlnZ_Lap_total'].sum():+6.2f} | PURE EFE={sub['dlnZ_pure_EFE'].sum():+6.2f}")

    print("\nTop 10 winners and bottom 5 losers of EFE-env vs MOND-Simp (DECOMPOSED into a0-shift vs pure-EFE!):")
    print(ddf.sort_values("dlnZ_IS_total", ascending=False).head(10).round(3).to_string(index=False))
    print("...")
    print(ddf.sort_values("dlnZ_IS_total", ascending=True).head(5).round(3).to_string(index=False))

    # Print explicit radial curves & residuals for NGC5055, IC2574, NGC5033!
    print("\n--- 3C. Detailed Rotation Curves & Residuals for NGC5055, IC2574, NGC5033 ---")
    for gname in ["NGC5055", "IC2574", "NGC5033"]:
        g = gmap[gname]
        e = env[env["Galaxy"] == gname].iloc[0]
        print(f"\n>>> {gname} (T={g.T}, Q={g.Q}, D0={g.D0}+/-{g.e_D}, i0={g.inc0_deg}+/-{g.e_inc_deg}, "
              f"bulge={g.has_bulge}, Tully_Nest={e['Tully_Nest']}, Nmb={e['host_Nmb']}, "
              f"eN_tg_050={g.eN_tg_050:.3e}, e_env_mond={M.eN_to_e_simple(g.eN_tg_050*1.2e-10/a0_efe):.4f}, "
              f"e_fit={10**efree.loc[gname,'log10_e_med']:.4f})")
        for mn in ["NFW-DM14", "Burkert", "MOND-MLS", "MOND-Simp", "EFE-env", "EFE-free"]:
            row = fits[(fits["Galaxy"] == gname) & (fits["model"] == mn)].iloc[0]
            dpull = (row["delta_D_med"] - 1.0) / (g.e_D / g.D0)
            ipull = (row["inc_deg_med"] - g.inc0_deg) / g.e_inc_deg
            print(f"  {mn:10s}: chi2={row['chi2_med']:6.2f} (c2/dof={row['chi2_med']/row['dof']:.2f}), "
                  f"lnZ_IS={row['lnZ_IS']:7.2f}, Yd={row['Yd_med']:.3f}, "
                  f"D={row['delta_D_med']*g.D0:.2f} ({dpull:+.2f}s), i={row['inc_deg_med']:.2f} ({ipull:+.2f}s)")
        # Predict curves at posterior medians
        preds = {}
        for mn, a0f in [("MOND-Simp", a0_simp), ("EFE-env", a0_efe), ("EFE-free", a0_simp), ("NFW-DM14", a0_mls), ("MOND-MLS", a0_mls)]:
            row = fits[(fits["Galaxy"] == gname) & (fits["model"] == mn)].iloc[0]
            pnames = M.get_param_names(g, mn)
            th = np.array([float(row[f"{p}_med"]) for p in pnames])
            vp, vb = M.predict_velocity(th, g, mn, a0_fixed=a0f)
            preds[mn] = vp
            if mn == "MOND-Simp":
                preds["Vbar"] = vb
        print(f"  {'R_kpc':>6s} {'Vobs':>6s} {'eV':>5s} {'Vbar':>6s} {'Simp':>6s} {'EFEnv':>6s} {'EFree':>6s} {'NFW':>6s} | {'rSimp':>6s} {'rEFEnv':>6s} {'rEFree':>6s} {'rNFW':>6s} (in sigma)")
        # Print every point if <= 30, else stride 2 (always include first & last 5)
        idxs = list(range(g.npts)) if g.npts <= 30 else sorted(set(list(range(0, g.npts, 2)) + list(range(g.npts - 5, g.npts))))
        for k in idxs:
            print(f"  {g.R0[k]:6.2f} {g.Vobs0[k]:6.1f} {g.e_Vobs0[k]:5.1f} {preds['Vbar'][k]:6.1f} "
                  f"{preds['MOND-Simp'][k]:6.1f} {preds['EFE-env'][k]:6.1f} {preds['EFE-free'][k]:6.1f} {preds['NFW-DM14'][k]:6.1f} | "
                  f"{(g.Vobs0[k]-preds['MOND-Simp'][k])/g.e_Vobs0[k]:+6.2f} "
                  f"{(g.Vobs0[k]-preds['EFE-env'][k])/g.e_Vobs0[k]:+6.2f} "
                  f"{(g.Vobs0[k]-preds['EFE-free'][k])/g.e_Vobs0[k]:+6.2f} "
                  f"{(g.Vobs0[k]-preds['NFW-DM14'][k])/g.e_Vobs0[k]:+6.2f}")

    # === 3D: NGC5055 Warp / Inclination Attack ===
    print("\n--- 3D. NGC5055 Warp / Inclination Attack (SPARC uses constant i0=59+/-6 deg; outer HI disk warps!) ---")
    g55 = gmap["NGC5055"]
    for label, r_max, s_i_mult in [
        ("Full disk, i0=59+/-6 (baseline)", 999.0, 1.0),
        ("Inner disk R<=25 kpc (pre-warp)", 25.0, 1.0),
        ("Inner disk R<=30 kpc", 30.0, 1.0),
        ("Inner disk R<=35 kpc", 35.0, 1.0),
        ("Full disk, i0=59+/-12 (2x e_i)", 999.0, 2.0),
    ]:
        mk = g55.R0 <= r_max
        gs = M.GalaxyData(**{
            **g55.__dict__,
            "e_inc_deg": g55.e_inc_deg * s_i_mult,
            "R0": g55.R0[mk], "Vobs0": g55.Vobs0[mk], "e_Vobs0": g55.e_Vobs0[mk],
            "Vgas0": g55.Vgas0[mk], "Vdisk0": g55.Vdisk0[mk], "Vbul0": g55.Vbul0[mk],
            "SBdisk_r": g55.SBdisk_r[mk], "SBbul_r": g55.SBbul_r[mk],
        })
        _, lp_s, _, c_s, lz_s = fit_mle_and_laplace(gs, "MOND-Simp", M, a0_fixed=a0_simp)
        _, lp_e, _, c_e, lz_e = fit_mle_and_laplace(gs, "EFE-env", M, a0_fixed=a0_efe)
        _, lp_f, _, c_f, lz_f = fit_mle_and_laplace(gs, "EFE-free", M, a0_fixed=a0_simp)
        _, lp_n, _, c_n, lz_n = fit_mle_and_laplace(gs, "NFW-DM14", M, a0_fixed=a0_mls)
        print(f"  {label:35s} (N={gs.npts:2d}): chi2 Simp={c_s:5.1f} EFEnv={c_e:5.1f} EFree={c_f:5.1f} NFW={c_n:5.1f} | "
              f"dlnZ_Lap(EFEnv-Simp)={(lz_e if np.isfinite(lz_e) else lp_e)-(lz_s if np.isfinite(lz_s) else lp_s):+6.2f}")

    # Test radius-dependent warp inclination on NGC5055 in isolated MOND-Simp (no EFE!)
    # If outer disk (>20 kpc) has a different inclination (Battaglia+2006 HI warp: i drops to ~50 or rises to ~65-70)
    print("\n  Testing simple outer-warp inclination on NGC5055 in ISOLATED MOND-Simp (e=0!):")
    row55 = fits[(fits["Galaxy"] == "NGC5055") & (fits["model"] == "MOND-Simp")].iloc[0]
    pnames55 = M.get_param_names(g55, "MOND-Simp")
    th55 = np.array([float(row55[f"{p}_med"]) for p in pnames55])
    vp_iso, _ = M.predict_velocity(th55, g55, "MOND-Simp", a0_fixed=a0_simp)
    # Solve implied inclination i_req(R) = arcsin(Vobs0/V_mod_int * sin(i0)) at each point for R >= 20 kpc!
    i_med55 = float(row55["inc_deg_med"])
    v_mod_int = vp_iso / (math.sin(math.radians(i_med55)) / math.sin(math.radians(g55.inc0_deg)))
    sin_req = np.clip((g55.Vobs0 / v_mod_int) * math.sin(math.radians(g55.inc0_deg)), -1.0, 1.0)
    i_req_deg = np.rad2deg(np.arcsin(sin_req))
    print(f"    (Using isolated MOND-Simp median Yd={row55['Yd_med']:.3f}, D_scale={row55['delta_D_med']:.3f}, inner i_fit={i_med55:.1f} deg)")
    for k in range(g55.npts):
        if g55.R0[k] >= 18.0:
            print(f"    R={g55.R0[k]:5.2f} kpc: Vobs={g55.Vobs0[k]:5.1f}  V_iso_true={v_mod_int[k]:5.1f}  i_implied_to_match_iso={i_req_deg[k]:5.1f} deg (di={i_req_deg[k]-i_med55:+.1f} deg)")

    # === 3E: Permutation test check with RE-OPTIMIZED a0 + excluding own Tully host! ===
    print("\n--- 3E. Audit of EFE-env excluding own Tully host group (Nmb>=2) + re-opt a0 check ---")
    # Recompute eN_tg_050 with matched_nest excluded completely!
    tully_g = parse_vizier_tsv(DATA_DIR / "tully2015_groups.tsv").dropna(
        subset=["_RA.icrs", "_DE.icrs", "DM", "Mlum", "logLK"]
    ).copy()
    tully_g["D_mpc"] = 10.0 ** ((tully_g["DM"].values - 25.0) / 5.0)
    tully_g = tully_g[tully_g["D_mpc"] <= 160.0].copy()
    tully_g["M_bar"] = 0.6 * (10.0 ** tully_g["logLK"].values)
    r_rad, dc_rad = np.deg2rad(tully_g["_RA.icrs"].values), np.deg2rad(tully_g["_DE.icrs"].values)
    tg_xyz = np.column_stack([tully_g["D_mpc"].values * np.cos(dc_rad) * np.cos(r_rad),
                              tully_g["D_mpc"].values * np.cos(dc_rad) * np.sin(r_rad),
                              tully_g["D_mpc"].values * np.sin(dc_rad)])
    tg_mbar = tully_g["M_bar"].values
    tg_nest = tully_g["Nest"].values
    g_mpc_msun = G_SI * M_SUN_SI / (MPC_SI ** 2)

    gals_nohost = []
    for g in gals:
        rt = t1[t1["Galaxy"] == g.name].iloc[0]
        re = env[env["Galaxy"] == g.name].iloc[0]
        mnest = int(re["Tully_Nest"])
        rr, dd = math.radians(rt["_RAJ2000"]), math.radians(rt["_DEJ2000"])
        r0 = np.array([rt["D"] * math.cos(dd) * math.cos(rr), rt["D"] * math.cos(dd) * math.sin(rr), rt["D"] * math.sin(dd)])
        dr = tg_xyz - r0[None, :]
        dist2 = np.sum(dr ** 2, axis=1)
        dist = np.sqrt(dist2)
        mask_nh = (dist > 0.05) & (tg_nest != mnest)
        g_nh = np.linalg.norm(g_mpc_msun * np.sum((tg_mbar[mask_nh] * (dist2[mask_nh] + 0.50 ** 2) ** (-1.5))[:, None] * dr[mask_nh], axis=0))
        gals_nohost.append(M.GalaxyData(**{**g.__dict__, "eN_tg_050": float(g_nh / A0_REF_SI)}))

    # Evaluate EFE-env on orig vs no-host (at a0_efe = 1.296e-10) AND compare top-3!
    sum_orig, sum_nh = 0.0, 0.0
    for g, gnh in zip(gals, gals_nohost):
        _, lp1, _, c1, lz1 = fit_mle_and_laplace(g, "EFE-env", M, a0_fixed=a0_efe)
        _, lp2, _, c2, lz2 = fit_mle_and_laplace(gnh, "EFE-env", M, a0_fixed=a0_efe)
        u1 = lz1 if np.isfinite(lz1) else lp1
        u2 = lz2 if np.isfinite(lz2) else lp2
        sum_orig += u1
        sum_nh += u2
        if abs(u2 - u1) > 1.0 or g.name in ("NGC5055", "IC2574", "NGC5033"):
            print(f"  {g.name:10s}: eN orig={g.eN_tg_050:.3e} -> nohost={gnh.eN_tg_050:.3e} | dlnZ(nohost - orig)={u2-u1:+6.2f}  dchi2(orig-nohost)={c1-c2:+6.2f}")
    print(f"  TOTAL sum lnZ_Lap (nohost - orig) at a0={a0_efe:.3e}: {sum_nh - sum_orig:+.2f} nats")


def main() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import models as M

    t1 = pd.read_csv(DATA_DIR / "sparc_table1_parsed.csv")
    env = pd.read_csv(DATA_DIR / "sparc_environment.csv")
    fits = pd.read_csv(RESULTS_DIR / "mcmc_galaxy_fits.csv")
    ga = json.loads((RESULTS_DIR / "global_a0_fits.json").read_text(encoding="utf-8"))

    section1_formula_and_env_audit(t1, env, fits, M)
    section2_priors_aic_bic_cv(fits, ga, M)
    section3_attack_main_findings(t1, env, fits, ga, M)


if __name__ == "__main__":
    main()
