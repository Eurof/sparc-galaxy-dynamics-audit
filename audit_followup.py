#!/usr/bin/env python3
"""Targeted Red-Team follow-up checks to lock down every quantitative claim."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import models as M

RESULTS_DIR = ROOT / "results"


def fit_map_lap(g, mn, a0f=1.2e-10, esc=1.0, s_floor=0.0):
    gu = M.GalaxyData(**{**g.__dict__, "e_Vobs0": np.sqrt(g.e_Vobs0 ** 2 + s_floor ** 2)}) if s_floor > 0 else g
    tm, lpm = M.fit_map(gu, mn, a0_fixed=a0f, eN_scale=esc)
    ll = M.log_likelihood(tm, gu, mn, a0_fixed=a0f, eN_scale=esc)
    lp = M.log_prior(tm, gu, mn)
    c2 = M.chi2_data(tm, gu, mn, a0_fixed=a0f, eN_scale=esc)
    lz = M.laplace_log_evidence(tm, lpm, gu, mn, a0_fixed=a0f, eN_scale=esc)
    return tm, lpm, lp, ll, c2, lz


def main() -> None:
    gals = M.load_sparc_sample()
    gmap = {g.name: g for g in gals}
    fits = pd.read_csv(RESULTS_DIR / "mcmc_galaxy_fits.csv")
    ga = json.loads((RESULTS_DIR / "global_a0_fits.json").read_text(encoding="utf-8"))
    asum = json.loads((RESULTS_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    a0_mls = ga["models"]["MOND-MLS"]["a0_med"]
    a0_simp = ga["models"]["MOND-Simp"]["a0_med"]
    a0_efe = ga["models"]["EFE-env"]["a0_med"]

    # 1. Check lnB typo in analysis_summary.json
    print("=== 1. Check report.md lnB(scatter vs univ) for MLS vs Simp ===")
    for mn in ["MOND-MLS-free-a0", "MOND-Simp-free-a0"]:
        hf = asum["a0_universality"][mn]["hierarchical_fit"]
        print(f"  {mn}: sigma_int={hf['sigma_int_med']:.4f}, LRT={hf['LRT_2dlnL']:.2f}, lnB={hf['lnB_H1_scatter_vs_H0_univ']:.4f}, chi2_red_univ={hf['chi2_red_univ']:.2f}")

    # 2. Prior-vs-Likelihood decomposition of EFE-env vs MOND-Simp on top winners & IC2574!
    print("\n=== 2. PRIOR vs LIKELIHOOD decomposition of EFE-env(a0=1.296) vs MOND-Simp(a0=1.197) ===")
    print(f"  {'Galaxy':10s} {'dlogL':>8s} {'dprior':>8s} {'d(lp+ll)':>9s} {'dOccam':>7s} {'dlnZ_Lap':>9s} {'dlnZ_IS':>8s} | {'Yd_S':>5s}->{'Yd_E':<5s} {'i_S':>5s}->{'i_E':<5s} {'dD_S':>5s}->{'dD_E':<5s}")
    for gname in ["NGC5055", "IC2574", "NGC5033", "NGC2403", "NGC2903", "UGC05253", "UGC09133", "NGC3198", "NGC1003", "F571-8"]:
        g = gmap[gname]
        ts, lpm_s, lp_s, ll_s, c2_s, lz_s = fit_map_lap(g, "MOND-Simp", a0f=a0_simp)
        te, lpm_e, lp_e, ll_e, c2_e, lz_e = fit_map_lap(g, "EFE-env", a0f=a0_efe)
        row_s = fits[(fits["Galaxy"] == gname) & (fits["model"] == "MOND-Simp")].iloc[0]
        row_e = fits[(fits["Galaxy"] == gname) & (fits["model"] == "EFE-env")].iloc[0]
        d_ll = ll_e - ll_s
        d_lp = lp_e - lp_s
        d_lpm = lpm_e - lpm_s
        d_lz = (lz_e - lz_s) if (np.isfinite(lz_e) and np.isfinite(lz_s)) else np.nan
        d_occ = d_lz - d_lpm if np.isfinite(d_lz) else np.nan
        d_is = float(row_e["lnZ_IS"] - row_s["lnZ_IS"])
        print(f"  {gname:10s} {d_ll:+8.2f} {d_lp:+8.2f} {d_lpm:+9.2f} {d_occ:+7.2f} {d_lz:+9.2f} {d_is:+8.2f} | "
              f"{math.exp(ts[0]):5.3f}->{math.exp(te[0]):<5.3f} {ts[-1]:5.1f}->{te[-1]:<5.1f} {ts[-2]:5.3f}->{te[-2]:<5.3f}")

    # Also check IC2574 EFE-free vs MOND-Simp!
    print("\n  Check IC2574 & NGC5055 & NGC5033: EFE-free vs MOND-Simp (dlogL vs dprior):")
    for gname in ["NGC5055", "IC2574", "NGC5033"]:
        g = gmap[gname]
        ts, lpm_s, lp_s, ll_s, c2_s, lz_s = fit_map_lap(g, "MOND-Simp", a0f=a0_simp)
        tf, lpm_f, lp_f, ll_f, c2_f, lz_f = fit_map_lap(g, "EFE-free", a0f=a0_simp)
        # Note EFE-free has extra -ln(4.5)=-1.504 flat prior on log10_e
        print(f"  {gname:8s}: dchi2={c2_s-c2_f:+6.2f} (dlogL={ll_f-ll_s:+6.2f}), dprior={lp_f-lp_s:+6.2f} (incl -1.50 on log10_e), "
              f"Yd: {math.exp(ts[0]):.3f}->{math.exp(tf[0]):.3f}, i: {ts[-2]:.1f}->{tf[-2]:.1f}, e_fit={10**tf[-1]:.4f}")

    # 3. NGC5055 & IC2574 & NGC5033 sensitivity to sigma_floor AND dropping 0.4 km/s points in NGC5055!
    print("\n=== 3. Top-3 EFE winners under sigma_floor = 0, 2, 5 km/s ===")
    for s_fl in [0.0, 2.0, 5.0]:
        parts = []
        tot_d_all = 0.0
        for gname in ["NGC5055", "IC2574", "NGC5033"]:
            g = gmap[gname]
            _, lpm_s, _, _, c2_s, lz_s = fit_map_lap(g, "MOND-Simp", a0f=a0_simp, s_floor=s_fl)
            _, lpm_e, _, _, c2_e, lz_e = fit_map_lap(g, "EFE-env", a0f=a0_efe, s_floor=s_fl)
            _, lpm_s2, _, _, c2_s2, lz_s2 = fit_map_lap(g, "MOND-Simp", a0f=a0_efe, s_floor=s_fl)
            dlz = (lz_e if np.isfinite(lz_e) else lpm_e) - (lz_s if np.isfinite(lz_s) else lpm_s)
            dpure = (lz_e if np.isfinite(lz_e) else lpm_e) - (lz_s2 if np.isfinite(lz_s2) else lpm_s2)
            parts.append(f"{gname}: dlnZ={dlz:+6.2f}(pure={dpure:+6.2f},dchi2={c2_s-c2_e:+5.1f})")
        print(f"  floor={s_fl:.1f} km/s | " + " | ".join(parts))

    # Drop ONLY the 2 tiny-error points (e_Vobs < 0.5 km/s) in NGC5055!
    g55 = gmap["NGC5055"]
    tiny_idx = np.where(g55.e_Vobs0 < 0.6)[0]
    print(f"\n  NGC5055 points with e_Vobs < 0.6 km/s: R={g55.R0[tiny_idx].tolist()}, Vobs={g55.Vobs0[tiny_idx].tolist()}, eV={g55.e_Vobs0[tiny_idx].tolist()}")
    mk = g55.e_Vobs0 >= 0.6
    g55_no_tiny = M.GalaxyData(**{
        **g55.__dict__,
        "R0": g55.R0[mk], "Vobs0": g55.Vobs0[mk], "e_Vobs0": g55.e_Vobs0[mk],
        "Vgas0": g55.Vgas0[mk], "Vdisk0": g55.Vdisk0[mk], "Vbul0": g55.Vbul0[mk],
        "SBdisk_r": g55.SBdisk_r[mk], "SBbul_r": g55.SBbul_r[mk],
    })
    _, lpm_s, _, _, c2_s, lz_s = fit_map_lap(g55_no_tiny, "MOND-Simp", a0f=a0_simp)
    _, lpm_e, _, _, c2_e, lz_e = fit_map_lap(g55_no_tiny, "EFE-env", a0f=a0_efe)
    print(f"  NGC5055 dropping {len(tiny_idx)} pts with eV<0.6 km/s (N={g55_no_tiny.npts}): "
          f"chi2 Simp={c2_s:.1f} vs EFEnv={c2_e:.1f} (dchi2={c2_s-c2_e:+.1f}), dlnZ_Lap={(lz_e-lz_s):+.2f} (was +33.88!)")

    # Also check ALL 131 galaxies: how many gain from pure EFE vs prior-shift with floor=2 & 5 km/s?
    print("\n  Sum of EFE-env(1.296) - Simp(1.197) across 131 galaxies at floor=0, 2, 5 km/s:")
    for s_fl in [0.0, 2.0, 5.0]:
        tot_tot, tot_pure, tot_ex3, tot_pure_ex3 = 0.0, 0.0, 0.0, 0.0
        for g in gals:
            _, lpm_s, _, _, _, lz_s = fit_map_lap(g, "MOND-Simp", a0f=a0_simp, s_floor=s_fl)
            _, lpm_s2, _, _, _, lz_s2 = fit_map_lap(g, "MOND-Simp", a0f=a0_efe, s_floor=s_fl)
            _, lpm_e, _, _, _, lz_e = fit_map_lap(g, "EFE-env", a0f=a0_efe, s_floor=s_fl)
            us = lz_s if np.isfinite(lz_s) else lpm_s
            us2 = lz_s2 if np.isfinite(lz_s2) else lpm_s2
            ue = lz_e if np.isfinite(lz_e) else lpm_e
            tot_tot += (ue - us)
            tot_pure += (ue - us2)
            if g.name not in ("NGC5055", "IC2574", "NGC5033"):
                tot_ex3 += (ue - us)
                tot_pure_ex3 += (ue - us2)
        print(f"    floor={s_fl:.1f}: TOTAL={tot_tot:+6.2f} (excl top-3={tot_ex3:+6.2f}) | PURE EFE={tot_pure:+6.2f} (excl top-3={tot_pure_ex3:+6.2f})")

    # 4. Check Laplace fallback count in global_a0_fits.json AND check efe_controls permutation test with RE-OPTIMIZED a0!
    print("\n=== 4. Permutation test sanity check: re-optimize a0 per shuffle (beta=1.0, 20 shuffles, fast L-BFGS-B) ===", flush=True)
    a0_scan = np.linspace(math.log10(1.14e-10), math.log10(1.40e-10), 9)
    eN_orig = np.array([g.eN_tg_050 for g in gals])

    def _fast_map_lpm(g, a0):
        b = M.get_bounds(g, "EFE-env")
        flp = M.make_fast_log_posterior(g, "EFE-env", a0_fixed=a0, eN_scale=1.0)
        x0 = np.array([M.LOG_UPS_DISK_MU] + ([M.LOG_UPS_BUL_MU] if g.has_bulge else []) + [1.0, g.inc0_deg])
        x0 = np.clip(x0, [bb[0] + 1e-6 for bb in b], [bb[1] - 1e-6 for bb in b])
        res = optimize.minimize(lambda x: -flp(x) if math.isfinite(flp(x)) else 1e30, x0, method="L-BFGS-B", bounds=b, options={"maxiter": 120})
        return -float(res.fun)

    def eval_best_a0_lpm(eN_vec):
        best_lpm = -np.inf
        best_a0 = None
        for la in a0_scan:
            a0 = 10.0 ** la
            s_lpm = 0.0
            for g, en in zip(gals, eN_vec):
                gs = M.GalaxyData(**{**g.__dict__, "eN_tg_050": float(en)})
                s_lpm += _fast_map_lpm(gs, a0)
            if s_lpm > best_lpm:
                best_lpm = s_lpm
                best_a0 = a0
        return best_lpm, best_a0

    real_lpm, real_a0 = eval_best_a0_lpm(eN_orig)
    rng = np.random.default_rng(777)
    shuf_lpms = []
    shuf_a0s = []
    for i in range(20):
        en_s = rng.permutation(eN_orig)
        lp_s, a0_s = eval_best_a0_lpm(en_s)
        shuf_lpms.append(lp_s)
        shuf_a0s.append(a0_s)
    sa = np.array(shuf_lpms)
    print(f"  REAL (opt a0={real_a0:.3e}): sum_logp_map = {real_lpm:.2f}")
    print(f"  20 SHUFFLES (each re-opt a0!): mean={sa.mean():.2f}+/-{sa.std(ddof=1):.2f}, max={sa.max():.2f}, min={sa.min():.2f}")
    print(f"  REAL beats {int(np.sum(real_lpm > sa))}/20 shuffles (diff vs mean={real_lpm - sa.mean():+.2f}, z={(real_lpm-sa.mean())/sa.std(ddof=1):+.2f}, "
          f"mean opt a0_shuf={np.mean(shuf_a0s):.3e})", flush=True)

    # Check how many galaxies in SPARC have extreme Yd pulls in MOND-MLS
    print("\n=== 5. Check extreme Yd pulls & Laplace fallback impact across 131 galaxies ===")
    mls = fits[fits["model"] == "MOND-MLS"].copy()
    mls["Yd_pull"] = (mls["ln_Yd_med"] - M.LOG_UPS_DISK_MU) / M.LOG_UPS_SIGMA
    mls["D_pull"] = (mls["delta_D_med"] - 1.0) / (mls["e_D"] / mls["D0"])
    mls["i_pull"] = (mls["inc_deg_med"] - mls["inc0"]) / mls["e_inc"]
    print(f"  MOND-MLS |Yd_pull| > 3 sigma: {int((mls['Yd_pull'].abs()>3).sum())} / 131 (max={mls['Yd_pull'].abs().max():.2f})")
    print(f"  MOND-MLS |D_pull|  > 3 sigma: {int((mls['D_pull'].abs()>3).sum())} / 131 (max={mls['D_pull'].abs().max():.2f})")
    print(f"  MOND-MLS |i_pull|  > 2 sigma: {int((mls['i_pull'].abs()>2).sum())} / 131 (max={mls['i_pull'].abs().max():.2f})")
    # Check what |logp_map - lnZ_Lap| typically is!
    valid = mls[np.isfinite(mls["lnZ_Lap"])]
    diff_fb = valid["logp_map"] - valid["lnZ_Lap"]
    print(f"  Typical Laplace fallback bias (logp_map - lnZ_Lap) for MOND-MLS (n={len(valid)}): "
          f"med={diff_fb.median():+.2f}, p90={diff_fb.quantile(0.9):+.2f}, max={diff_fb.max():+.2f} nats!")
    # Check on MOND-MLS grid at a0=1.122 vs 1.155 how many Laplace NaNs occurred!
    for a0_t in [1.090e-10, 1.122e-10, 1.155e-10, 1.189e-10]:
        n_nan = 0
        for g in gals:
            tm, lpm = M.fit_map(g, "MOND-MLS", a0_fixed=a0_t)
            lz = M.laplace_log_evidence(tm, lpm, g, "MOND-MLS", a0_fixed=a0_t)
            if not np.isfinite(lz):
                n_nan += 1
        print(f"  MOND-MLS at a0={a0_t:.3e}: Laplace NaNs (triggers lpm fallback!) = {n_nan} / 131")

    # 6. Check a0_scatter when clipped to the [SYNTHETIC] grid [-10.35, -9.50]!
    print("\n=== 6. Check [SYNTHETIC] apples-to-oranges comparison for a0 scatter ===")
    fa0 = fits[fits["model"] == "MOND-MLS-free-a0"]
    vals_all = fa0["log10_a0_med"].values
    vals_clip = np.clip(vals_all, -10.35, -9.50)
    print(f"  Full [-11.5,-8.5]: raw_std={np.std(vals_all,ddof=1):.3f} dex, IQR/1.349={(np.percentile(vals_all,75)-np.percentile(vals_all,25))/1.349:.3f} dex")
    print(f"  Clipped to [SYNTHETIC] grid [-10.35,-9.50]: raw_std={np.std(vals_clip,ddof=1):.3f} dex (synth was 0.090 dex; max possible std on uniform = {(0.85)/math.sqrt(12):.3f} dex)")
    # Count how many real galaxies lie OUTSIDE the [SYNTHETIC] grid [-10.35, -9.50]!
    n_out = int(np.sum((vals_all < -10.35) | (vals_all > -9.50)))
    print(f"  Real galaxies OUTSIDE [-10.35, -9.50]: {n_out} / 131 ({100*n_out/131:.1f}%)!")

    # 7. Check Outer-20% holdout breakdown on the 10 CV galaxies!
    print("\n=== 7. Outer-20% holdout OOS dlogL (EFE-env - MOND-MLS) breakdown ===")
    for gname in ["NGC3198", "NGC5055", "F571-8", "IC2574", "NGC5033", "NGC2403", "IC4202", "NGC5371", "NGC5907", "DDO154"]:
        g = gmap[gname]
        n = g.npts
        n_out = max(2, n // 5)
        tr = np.arange(n) < (n - n_out)
        te = ~tr
        g_tr = M.GalaxyData(**{**g.__dict__, "R0": g.R0[tr], "Vobs0": g.Vobs0[tr], "e_Vobs0": g.e_Vobs0[tr],
                               "Vgas0": g.Vgas0[tr], "Vdisk0": g.Vdisk0[tr], "Vbul0": g.Vbul0[tr],
                               "SBdisk_r": g.SBdisk_r[tr], "SBbul_r": g.SBbul_r[tr]})
        g_te = M.GalaxyData(**{**g.__dict__, "R0": g.R0[te], "Vobs0": g.Vobs0[te], "e_Vobs0": g.e_Vobs0[te],
                               "Vgas0": g.Vgas0[te], "Vdisk0": g.Vdisk0[te], "Vbul0": g.Vbul0[te],
                               "SBdisk_r": g.SBdisk_r[te], "SBbul_r": g.SBbul_r[te]})
        tm_m, _ = M.fit_map(g_tr, "MOND-MLS", a0_fixed=a0_mls)
        tm_s, _ = M.fit_map(g_tr, "MOND-Simp", a0_fixed=a0_simp)
        tm_e, _ = M.fit_map(g_tr, "EFE-env", a0_fixed=a0_efe)
        tm_f, _ = M.fit_map(g_tr, "EFE-free", a0_fixed=a0_simp)
        tm_n, _ = M.fit_map(g_tr, "NFW-DM14", a0_fixed=a0_mls)
        ll_m = M.log_likelihood(tm_m, g_te, "MOND-MLS", a0_fixed=a0_mls)
        ll_s = M.log_likelihood(tm_s, g_te, "MOND-Simp", a0_fixed=a0_simp)
        ll_e = M.log_likelihood(tm_e, g_te, "EFE-env", a0_fixed=a0_efe)
        ll_f = M.log_likelihood(tm_f, g_te, "EFE-free", a0_fixed=a0_simp)
        ll_n = M.log_likelihood(tm_n, g_te, "NFW-DM14", a0_fixed=a0_mls)
        print(f"  {gname:8s} (out={n_out:2d}): EFE-Simp={ll_e-ll_s:+6.1f}  EFE-MLS={ll_e-ll_m:+6.1f}  EFree-Simp={ll_f-ll_s:+6.1f}  NFW-MLS={ll_n-ll_m:+6.1f}")


if __name__ == "__main__":
    main()
