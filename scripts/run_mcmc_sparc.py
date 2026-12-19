#!/usr/bin/env python3
"""Этап B: Полный MCMC-анализ (emcee) для всех 131 чистых галактик SPARC
по 10 конкурирующим моделям на абсолютно одинаковых данных и априорах:
  - NFW-DM14        (ΛCDM NFW + приор Dutton & Macciò 2014)
  - NFW-free        (ΛCDM NFW со свободным c200)
  - Burkert         (кернированное гало Burkert 1995)
  - MOND-MLS        (RAR/MLS16 с глобальным a0)
  - MOND-Simp       (Simple с глобальным a0)
  - MOND-MLS-free-a0 (индивидуальное a0, MLS16)
  - MOND-Simp-free-a0 (индивидуальное a0, Simple)
  - EFE-env         (Chae+2020 AQUAL EFE, фиксированный каталог Tully 2015)
  - EFE-env-scaled  (Chae+2020 AQUAL EFE, масштабированный глобальным beta_best)
  - EFE-free        (Chae+2020 AQUAL EFE, свободное e на галактику)

Для каждой пары (галактика, модель) вычисляются:
  - апостериорные медианы и 16/84% перцентили всех параметров,
  - chi2_data (MAP и медиана), logL_data, log_post_map,
  - lnZ_IS (± mc_se, ESS) и lnZ_Lap,
  - диагностика сходимости emcee (acceptance fraction, tau_max, n_eff).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import emcee

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import models as M

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CHAINS_DIR = RESULTS_DIR / "chains"

SHOWCASE_GALAXIES = {"NGC3198", "NGC2403", "DDO154", "UGC02885", "NGC5055", "NGC6195"}
RESIDUAL_MODELS = {"NFW-DM14", "Burkert", "MOND-MLS", "MOND-Simp", "EFE-env", "EFE-env-scaled", "EFE-free"}

NWALKERS = 24
NBURN = 300
NPROD = 600


def _run_one_galaxy(args):
    g, model_configs, base_seed = args
    rng_seed = base_seed
    rows = []
    resid_rows = []
    chain_blobs = {}

    for m_idx, cfg in enumerate(model_configs):
        mname = cfg["name"]
        a0_fix = float(cfg["a0_fixed"])
        e_scale = float(cfg["eN_scale"])
        pnames = M.get_param_names(g, mname)
        bounds = M.get_bounds(g, mname)
        d = len(pnames)

        seed = rng_seed + m_idx * 10007
        rng = np.random.default_rng(seed)

        theta_map, logp_map = M.fit_map(g, mname, a0_fixed=a0_fix, eN_scale=e_scale)
        chi2_map = M.chi2_data(theta_map, g, mname, a0_fixed=a0_fix, eN_scale=e_scale)
        ll_map = M.log_likelihood(theta_map, g, mname, a0_fixed=a0_fix, eN_scale=e_scale)
        lnz_lap = M.laplace_log_evidence(theta_map, logp_map, g, mname, a0_fixed=a0_fix, eN_scale=e_scale)

        # Инициализация ансамбля вокруг MAP с масштабом, пропорциональным ширине приора
        widths = np.array([hi - lo for lo, hi in bounds])
        step_init = np.minimum(0.01 * widths, 0.03)
        p0 = theta_map[None, :] + rng.normal(0.0, 1.0, size=(NWALKERS, d)) * step_init[None, :]
        for j, (lo, hi) in enumerate(bounds):
            p0[:, j] = np.clip(p0[:, j], lo + 1e-6, hi - 1e-6)

        fast_lp = M.make_fast_log_posterior(g, mname, a0_fixed=a0_fix, eN_scale=e_scale)
        sampler = emcee.EnsembleSampler(
            NWALKERS,
            d,
            fast_lp,
        )
        # Установим детерминированное состояние генератора emcee
        sampler.random_state = np.random.RandomState(seed + 17).get_state()
        state = sampler.run_mcmc(p0, NBURN, progress=False)
        sampler.reset()
        sampler.run_mcmc(state, NPROD, progress=False)

        chain = sampler.get_chain(flat=True)
        acc = float(np.mean(sampler.acceptance_fraction))
        try:
            tau = sampler.get_autocorr_time(tol=0, quiet=True)
            tau_max = float(np.max(tau))
        except Exception:
            tau_max = float("nan")
        n_eff = float(len(chain) / tau_max) if (np.isfinite(tau_max) and tau_max > 0) else float("nan")

        # Оценка байесовской очевидности Student-t defensive Importance Sampling (с расширением до 40k при ESS < 120)
        lnz_is, lnz_se, ess = M.importance_sampling_log_evidence(
            chain, g, mname, a0_fixed=a0_fix, eN_scale=e_scale, n_draws=3500, seed=seed + 31
        )
        for retry_i, n_try in enumerate((12000, 40000), start=1):
            if np.isfinite(ess) and ess >= 120.0:
                break
            lnz_is2, lnz_se2, ess2 = M.importance_sampling_log_evidence(
                chain, g, mname, a0_fixed=a0_fix, eN_scale=e_scale, n_draws=n_try, seed=seed + 53 + retry_i * 19
            )
            if np.isfinite(ess2) and ess2 > (ess if np.isfinite(ess) else 0.0):
                lnz_is, lnz_se, ess = lnz_is2, lnz_se2, ess2

        q16 = np.percentile(chain, 16, axis=0)
        q50 = np.percentile(chain, 50, axis=0)
        q84 = np.percentile(chain, 84, axis=0)

        chi2_med = M.chi2_data(q50, g, mname, a0_fixed=a0_fix, eN_scale=e_scale)
        ll_med = M.log_likelihood(q50, g, mname, a0_fixed=a0_fix, eN_scale=e_scale)

        k_nuis = 4 if g.has_bulge else 3
        k_extra = d - k_nuis

        rec = {
            "Galaxy": g.name,
            "model": mname,
            "npts": g.npts,
            "T": g.T,
            "Q": g.Q,
            "D0": g.D0,
            "e_D": g.e_D,
            "f_D": g.f_D,
            "inc0": g.inc0_deg,
            "e_inc": g.e_inc_deg,
            "L36": g.L36,
            "Reff": g.Reff,
            "SBeff": g.SBeff,
            "SBdisk": g.SBdisk,
            "Vflat": g.Vflat,
            "has_bulge": g.has_bulge,
            "eN_tg_050": g.eN_tg_050,
            "e_dyn_tg_050": g.e_dyn_tg_050,
            "host_Nmb": g.host_Nmb,
            "is_UMa": g.is_UMa,
            "a0_fixed": a0_fix,
            "eN_scale": e_scale,
            "k_nuis": k_nuis,
            "k_extra": k_extra,
            "k_tot": d,
            "dof": g.npts - d,
            "chi2_map": chi2_map,
            "chi2_med": chi2_med,
            "logL_map": ll_map,
            "logL_med": ll_med,
            "logp_map": logp_map,
            "lnZ_IS": lnz_is,
            "lnZ_IS_se": lnz_se,
            "ESS": ess,
            "lnZ_Lap": lnz_lap,
            "acc_frac": acc,
            "tau_max": tau_max,
            "n_eff": n_eff,
        }
        # Записываем все параметры (включая преобразование Upsilon в линейный масштаб)
        for j, pn in enumerate(pnames):
            rec[f"{pn}_med"] = float(q50[j])
            rec[f"{pn}_p16"] = float(q16[j])
            rec[f"{pn}_p84"] = float(q84[j])
            rec[f"{pn}_map"] = float(theta_map[j])
        # Удобные алиасы
        rec["Yd_med"] = float(np.exp(rec["ln_Yd_med"]))
        rec["Yb_med"] = float(np.exp(rec["ln_Yb_med"])) if g.has_bulge else np.nan
        rows.append(rec)

        # Точечные остатки по радиусу (и ускорения RAR) при апостериорной медиане
        if mname in RESIDUAL_MODELS:
            vpred, vbar = M.predict_velocity(q50, g, mname, a0_fixed=a0_fix, eN_scale=e_scale)
            delta_D = float(q50[pnames.index("delta_D")])
            inc_med = float(q50[pnames.index("inc_deg")])
            R_eff_kpc = delta_D * g.R0
            sin_ratio = np.sin(np.deg2rad(inc_med)) / g.sin_i0
            # Перевод наблюдаемого и модельного ускорения в m/s^2 (в плоскости галактики)
            vobs_int = g.Vobs0 / sin_ratio
            vpred_int = vpred / sin_ratio
            vbar_int = vbar / sin_ratio
            g_obs = (vobs_int ** 2 / R_eff_kpc) * M.ACC_CONV
            g_pred = (vpred_int ** 2 / R_eff_kpc) * M.ACC_CONV
            g_bar = (np.sign(vbar_int) * (vbar_int ** 2) / R_eff_kpc) * M.ACC_CONV
            for k in range(g.npts):
                log_g_resid = (
                    float(np.log10(g_obs[k] / g_pred[k]))
                    if (g_obs[k] > 0 and g_pred[k] > 0)
                    else np.nan
                )
                resid_rows.append({
                    "Galaxy": g.name,
                    "model": mname,
                    "T": g.T,
                    "SBeff": g.SBeff,
                    "SBdisk": g.SBdisk,
                    "SBdisk_r": float(g.SBdisk_r[k]),
                    "SBbul_r": float(g.SBbul_r[k]),
                    "Reff": g.Reff,
                    "R0": float(g.R0[k]),
                    "R_kpc": float(R_eff_kpc[k]),
                    "R_over_Reff": float(g.R0[k] / g.Reff) if g.Reff > 0 else np.nan,
                    "Vobs0": float(g.Vobs0[k]),
                    "e_Vobs0": float(g.e_Vobs0[k]),
                    "Vpred0": float(vpred[k]),
                    "Vbar0": float(vbar[k]),
                    "resid_kms": float(g.Vobs0[k] - vpred[k]),
                    "resid_sigma": float((g.Vobs0[k] - vpred[k]) / g.e_Vobs0[k]),
                    "g_obs": float(g_obs[k]),
                    "g_pred": float(g_pred[k]),
                    "g_bar": float(g_bar[k]),
                    "resid_logg": log_g_resid,
                    "eN_tg_050": g.eN_tg_050,
                    "is_UMa": g.is_UMa,
                    "host_Nmb": g.host_Nmb,
                })

        if g.name in SHOWCASE_GALAXIES and mname in ("NFW-DM14", "MOND-MLS", "MOND-MLS-free-a0", "EFE-free"):
            chain_blobs[mname] = (np.array(pnames, dtype=object), chain[::4].astype(np.float32))

    return g.name, rows, resid_rows, chain_blobs


def _build_summary(df: pd.DataFrame, model_configs: list[dict], gals: list) -> pd.DataFrame:
    """Сводная таблица сравнения моделей (включая по-галактичный BIC, k_eff BIC и общий Laplace)."""
    n_pts = int(sum(g.npts for g in gals))
    k_nuis_tot = int(sum(4 if g.has_bulge else 3 for g in gals))

    # Общее пересечение галактик с валидным гессианом Лапласа во ВСЕХ моделях (без несопоставимых сумм!)
    valid_lap_sets = [
        set(df.loc[(df["model"] == cfg["name"]) & np.isfinite(df["lnZ_Lap"]), "Galaxy"])
        for cfg in model_configs
    ]
    common_lap_gals = set.intersection(*valid_lap_sets) if valid_lap_sets else set()

    summary = []
    for cfg in model_configs:
        mn = cfg["name"]
        sub = df[df["model"] == mn]
        k_extra_tot = int(sub["k_extra"].sum())
        k_global = int(cfg["k_global"])
        k_tot = k_nuis_tot + k_extra_tot + k_global
        # Для NFW-DM14 концентрация c200 жёстко ограничена космологическим приором (0.11 dex),
        # поэтому дополнительно считаем k_eff (без штрафа c200 как полностью свободного параметра).
        k_eff = (k_tot - len(sub)) if mn == "NFW-DM14" else k_tot
        chi2_map_sum = float(sub["chi2_map"].sum())
        chi2_med_sum = float(sub["chi2_med"].sum())
        ll_map_sum = float(sub["logL_map"].sum())
        aic = 2.0 * k_tot - 2.0 * ll_map_sum
        bic_global = k_tot * np.log(n_pts) - 2.0 * ll_map_sum
        bic_keff = k_eff * np.log(n_pts) - 2.0 * ll_map_sum
        bic_per_gal = float(np.sum(sub["k_tot"] * np.log(sub["npts"]) - 2.0 * sub["logL_map"])) + k_global * np.log(n_pts)
        valid_is = np.isfinite(sub["lnZ_IS"])
        valid_lap = np.isfinite(sub["lnZ_Lap"])
        lnz_is_sum = float(sub.loc[valid_is, "lnZ_IS"].sum())
        lnz_is_se = float(np.sqrt(np.sum(sub.loc[valid_is, "lnZ_IS_se"] ** 2)))
        lnz_lap_common_sum = float(sub.loc[sub["Galaxy"].isin(common_lap_gals), "lnZ_Lap"].sum())
        summary.append({
            "model": mn,
            "n_gal": int(len(sub)),
            "n_pts": n_pts,
            "k_global": k_global,
            "k_extra_local": k_extra_tot,
            "k_tot": k_tot,
            "k_eff": k_eff,
            "dof": n_pts - k_tot,
            "chi2_map": chi2_map_sum,
            "chi2_med": chi2_med_sum,
            "chi2_red_map": chi2_map_sum / (n_pts - k_tot),
            "chi2_red_med": chi2_med_sum / (n_pts - k_tot),
            "med_gal_chi2_red": float(np.median(sub["chi2_med"] / sub["dof"])),
            "logL_map": ll_map_sum,
            "AIC": aic,
            "BIC": bic_global,
            "BIC_keff": bic_keff,
            "BIC_per_gal": bic_per_gal,
            "lnZ_IS_sum": lnz_is_sum,
            "lnZ_IS_se": lnz_is_se,
            "n_valid_IS": int(valid_is.sum()),
            "lnZ_Lap_common_sum": lnz_lap_common_sum,
            "n_common_Lap": int(len(common_lap_gals)),
            "n_valid_Lap": int(valid_lap.sum()),
            "med_ESS": float(np.nanmedian(sub["ESS"])),
            "min_ESS": float(np.nanmin(sub["ESS"])),
            "med_acc": float(np.median(sub["acc_frac"])),
            "med_tau_max": float(np.nanmedian(sub["tau_max"])),
            "med_n_eff": float(np.nanmedian(sub["n_eff"])),
        })

    sdf = pd.DataFrame(summary)
    ref_row = sdf.loc[sdf["model"] == "MOND-MLS"].iloc[0]
    sdf["dAIC_vs_MLS"] = sdf["AIC"] - float(ref_row["AIC"])
    sdf["dBIC_vs_MLS"] = sdf["BIC"] - float(ref_row["BIC"])
    sdf["dBIC_keff_vs_MLS"] = sdf["BIC_keff"] - float(ref_row["BIC_keff"])
    sdf["dBIC_pg_vs_MLS"] = sdf["BIC_per_gal"] - float(ref_row["BIC_per_gal"])
    sdf["dlnZ_vs_MLS"] = sdf["lnZ_IS_sum"] - float(ref_row["lnZ_IS_sum"])
    return sdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Run emcee MCMC on SPARC galaxies.")
    parser.add_argument("--summary-only", action="store_true", help="Recompute model_comparison_summary.csv from existing fits.")
    parser.add_argument("--galaxies", type=str, default="", help="Comma-separated subset of galaxies to refresh in-place.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHAINS_DIR.mkdir(parents=True, exist_ok=True)

    ga = json.loads((RESULTS_DIR / "global_a0_fits.json").read_text(encoding="utf-8"))
    a0_mls = ga["models"]["MOND-MLS"]["a0_med"]
    a0_simp = ga["models"]["MOND-Simp"]["a0_med"]
    a0_efe = ga["models"]["EFE-env"]["a0_med"]
    beta_best = ga["efe_beta_scan"]["best_beta"]
    a0_efe_scaled = ga["efe_beta_scan"]["best_a0_at_best_beta"]

    model_configs = [
        {"name": "NFW-DM14", "a0_fixed": a0_mls, "eN_scale": 1.0, "k_global": 0},
        {"name": "NFW-free", "a0_fixed": a0_mls, "eN_scale": 1.0, "k_global": 0},
        {"name": "Burkert", "a0_fixed": a0_mls, "eN_scale": 1.0, "k_global": 0},
        {"name": "MOND-MLS", "a0_fixed": a0_mls, "eN_scale": 1.0, "k_global": 1},
        {"name": "MOND-Simp", "a0_fixed": a0_simp, "eN_scale": 1.0, "k_global": 1},
        {"name": "MOND-MLS-free-a0", "a0_fixed": a0_mls, "eN_scale": 1.0, "k_global": 0},
        {"name": "MOND-Simp-free-a0", "a0_fixed": a0_simp, "eN_scale": 1.0, "k_global": 0},
        {"name": "EFE-env", "a0_fixed": a0_efe, "eN_scale": 1.0, "k_global": 1},
        {"name": "EFE-env-scaled", "a0_fixed": a0_efe_scaled, "eN_scale": beta_best, "k_global": 2},
        {"name": "EFE-free", "a0_fixed": a0_simp, "eN_scale": 1.0, "k_global": 1},
    ]

    gals = M.load_sparc_sample()
    if args.summary_only:
        df = pd.read_csv(RESULTS_DIR / "mcmc_galaxy_fits.csv")
        sdf = _build_summary(df, model_configs, gals)
        sdf.to_csv(RESULTS_DIR / "model_comparison_summary.csv", index=False)
        cols_show = ["model", "k_tot", "k_eff", "chi2_med", "med_gal_chi2_red", "dAIC_vs_MLS",
                     "dBIC_vs_MLS", "dBIC_keff_vs_MLS", "dBIC_pg_vs_MLS", "dlnZ_vs_MLS", "n_common_Lap", "med_ESS"]
        print(sdf[cols_show].to_string(index=False))
        return

    target_set = {s.strip() for s in args.galaxies.split(",") if s.strip()}
    run_gals = [(i, g) for i, g in enumerate(gals) if (not target_set or g.name in target_set)]
    n_workers = min(12, max(2, (os.cpu_count() or 4) - 1))
    print(f"Launching emcee MCMC on {len(run_gals)}/{len(gals)} galaxies x {len(model_configs)} models "
          f"(walkers={NWALKERS}, burn={NBURN}, prod={NPROD}, workers={n_workers})")
    print(f"Global params: a0_MLS={a0_mls:.4e}, a0_Simp={a0_simp:.4e}, a0_EFE_env={a0_efe:.4e}, "
          f"EFE_scaled=(beta={beta_best}, a0={a0_efe_scaled:.4e})")

    t0 = time.time()
    tasks = [(g, model_configs, 100000 + i * 1000) for i, g in run_gals]
    new_rows = []
    new_resids = []
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for gname, rows, rrows, blobs in ex.map(_run_one_galaxy, tasks):
            new_rows.extend(rows)
            new_resids.extend(rrows)
            for mname, (pn, ch) in blobs.items():
                np.savez_compressed(CHAINS_DIR / f"{gname}_{mname}.npz", param_names=pn, samples=ch)
            done += 1
            if done % 20 == 0 or done == len(run_gals):
                print(f"  Progress: {done}/{len(run_gals)} galaxies ({time.time()-t0:.1f}s)")

    if target_set and (RESULTS_DIR / "mcmc_galaxy_fits.csv").exists():
        old_df = pd.read_csv(RESULTS_DIR / "mcmc_galaxy_fits.csv")
        df = pd.concat([old_df[~old_df["Galaxy"].isin(target_set)], pd.DataFrame(new_rows)], ignore_index=True)
        old_rdf = pd.read_csv(RESULTS_DIR / "mcmc_point_residuals.csv")
        rdf = pd.concat([old_rdf[~old_rdf["Galaxy"].isin(target_set)], pd.DataFrame(new_resids)], ignore_index=True)
    else:
        df = pd.DataFrame(new_rows)
        rdf = pd.DataFrame(new_resids)

    df.to_csv(RESULTS_DIR / "mcmc_galaxy_fits.csv", index=False)
    rdf.to_csv(RESULTS_DIR / "mcmc_point_residuals.csv", index=False)
    sdf = _build_summary(df, model_configs, gals)
    sdf.to_csv(RESULTS_DIR / "model_comparison_summary.csv", index=False)

    print("\n=== MODEL COMPARISON SUMMARY (131 galaxies, 3034 points) ===")
    cols_show = ["model", "k_tot", "k_eff", "chi2_med", "chi2_red_med", "med_gal_chi2_red",
                 "dAIC_vs_MLS", "dBIC_vs_MLS", "dBIC_keff_vs_MLS", "dBIC_pg_vs_MLS",
                 "dlnZ_vs_MLS", "lnZ_IS_se", "n_common_Lap", "med_ESS", "med_n_eff"]
    print(sdf[cols_show].to_string(index=False))
    print(f"\nSaved results/mcmc_galaxy_fits.csv, mcmc_point_residuals.csv, model_comparison_summary.csv ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
