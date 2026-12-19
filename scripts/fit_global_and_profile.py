#!/usr/bin/env python3
"""Этап A:
1. Валидация оценщика байесовской очевидности (IS) и восстановление a0 на [SYNTHETIC]-тестах.
2. Глобальная байесовская маргинализация по нуисанс-параметрам (Upsilon_d, Upsilon_b, D, i)
   для всех 131 галактик SPARC с целью точного определения глобальных a0 для:
     - MOND-MLS
     - MOND-Simp
     - EFE-env (фиксированный каталог Tully 2015, eN_tg_050)
     - EFE-env-scaled (совместная сетка по (log10 a0, log10 beta), где eN' = beta * eN_tg_050)
   а также проверка зависимости глобального a0 от f_D (метода расстояния) и Q.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import integrate, special

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import models as M

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _eval_one_synth_gal(args):
    g, a0_true, grid, seed = args
    rng = np.random.default_rng(seed)
    ud_t = rng.normal(M.LOG_UPS_DISK_MU, M.LOG_UPS_SIGMA)
    ub_t = rng.normal(M.LOG_UPS_BUL_MU, M.LOG_UPS_SIGMA) if g.has_bulge else 0.0
    d_t = float(np.clip(rng.normal(1.0, g.e_D / g.D0), 0.3, 2.5))
    i_t = float(np.clip(rng.normal(g.inc0_deg, g.e_inc_deg), 15.0, 89.0))
    th = np.array([ud_t] + ([ub_t] if g.has_bulge else []) + [d_t, i_t])
    v_true, _ = M.predict_velocity(th, g, "MOND-MLS", a0_fixed=a0_true)
    v_obs_syn = v_true + rng.normal(0.0, g.e_Vobs0)
    gs = M.GalaxyData(**{**g.__dict__, "Vobs0": v_obs_syn})
    # Используем гладкий профиль logp_map(a0) по всей сетке LOG10_A0_BOUNDS для ВСЕХ 131 галактик,
    # чтобы исключить случайные NaN гессиана Лапласа на границе наклонения (напр. IC4202, i=90°).
    lpms = np.full(len(grid), -np.inf)
    for k, la in enumerate(grid):
        _, lpm = M.fit_map(gs, "MOND-MLS", a0_fixed=10.0 ** la)
        lpms[k] = lpm
    if not np.all(np.isfinite(lpms)):
        return None
    w_a = np.exp(lpms - np.max(lpms))
    w_a /= np.sum(w_a)
    mu_a = float(np.sum(w_a * grid))
    sd_a = float(np.sqrt(np.sum(w_a * (grid - mu_a) ** 2)))
    return mu_a, sd_a


def _synth_checks(n_workers: int = 8) -> dict:
    """[SYNTHETIC] Проверка точности Student-t IS evidence и отсутствие смещения при восстановлении a0."""
    rng = np.random.default_rng(12345)
    out = {}

    # 1) [SYNTHETIC] Проверка Student-t IS на точном 4D коррелированном гауссиане (аналитический Z = 1 -> ln Z = 0)
    d = 4
    A = rng.normal(size=(d, d))
    cov_true = 0.05 * (A @ A.T + 0.5 * np.eye(d))
    mu_true = np.array([0.2, -0.3, 1.0, 0.5])
    # Имитируем "первую половину MCMC-цепочки"
    fake_chain = rng.multivariate_normal(mu_true, cov_true, size=1600)
    fit_s = fake_chain[:800]
    mu_hat = np.mean(fit_s, axis=0)
    cov_hat = np.cov(fit_s, rowvar=False)
    n_draws = 4000
    n1 = int(0.8 * n_draws); n2 = n_draws - n1
    x1 = mu_hat + rng.multivariate_normal(np.zeros(d), cov_hat, size=n1) / np.sqrt(rng.chisquare(5.0, n1)[:, None] / 5.0)
    x2 = mu_hat + rng.multivariate_normal(np.zeros(d), 2.5 * cov_hat, size=n2) / np.sqrt(rng.chisquare(3.0, n2)[:, None] / 3.0)
    X = np.vstack([x1, x2])
    log_q = np.logaddexp(
        np.log(0.8) + M._mvt_logpdf(X, mu_hat, cov_hat, 5.0),
        np.log(0.2) + M._mvt_logpdf(X, mu_hat, 2.5 * cov_hat, 3.0),
    )
    _, ld = np.linalg.slogdet(cov_true)
    diff = X - mu_true
    maha = np.sum(diff * np.linalg.solve(cov_true, diff.T).T, axis=1)
    log_p = -0.5 * (d * np.log(2.0 * np.pi) + ld + maha)
    lw = log_p - log_q
    mlw = np.max(lw)
    w = np.exp(lw - mlw)
    ln_Z_est = float(mlw + np.log(np.mean(w)))
    ess = float(np.sum(w) ** 2 / np.sum(w ** 2))
    out["synthetic_gaussian_4d"] = {
        "tag": "[SYNTHETIC]",
        "ln_Z_true": 0.0,
        "ln_Z_est": ln_Z_est,
        "abs_error": abs(ln_Z_est),
        "ess": ess,
        "n_draws": n_draws,
    }

    # 2) [SYNTHETIC] Восстановление универсального a0 на ВСЕХ 131 реальных геометриях SPARC
    #    и на ПОЛНОМ диапазоне приора LOG10_A0_BOUNDS = [-11.5, -8.5] (устранена узкая сетка [-10.35, -9.50]!).
    gals = M.load_sparc_sample()
    a0_true = 1.2e-10
    grid = np.linspace(M.LOG10_A0_BOUNDS[0], M.LOG10_A0_BOUNDS[1], 49)
    tasks = [(g, a0_true, grid, 50000 + i * 37) for i, g in enumerate(gals)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_eval_one_synth_gal, tasks))
    res = [r for r in res if r is not None]
    sa = np.array([r[0] for r in res])
    se = np.array([r[1] for r in res])
    ivw = 1.0 / np.maximum(se ** 2, 1e-6)
    mu_ivw = float(np.sum(ivw * sa) / np.sum(ivw))
    se_ivw = float(1.0 / np.sqrt(np.sum(ivw)))
    z_scores = (sa - np.log10(a0_true)) / se
    out["synthetic_universal_a0_recovery"] = {
        "tag": "[SYNTHETIC]",
        "n_galaxies": len(sa),
        "grid_bounds": [float(M.LOG10_A0_BOUNDS[0]), float(M.LOG10_A0_BOUNDS[1])],
        "log10_a0_true": float(np.log10(a0_true)),
        "log10_a0_ivw": mu_ivw,
        "log10_a0_ivw_se": se_ivw,
        "bias_dex": mu_ivw - float(np.log10(a0_true)),
        "raw_std_dex": float(np.std(sa, ddof=1)),
        "median_err_dex": float(np.median(se)),
        "reduced_chi2_around_true": float(np.mean(z_scores ** 2)),
        "pulls_std": float(np.std(z_scores, ddof=1)),
        "per_gal_log10_a0": sa.tolist(),
        "per_gal_err": se.tolist(),
    }
    return out


def _eval_galaxy_grid(args):
    from scipy import optimize
    g, model_name, log10_a0_grid, eN_scale = args
    bounds = M.get_bounds(g, model_name)
    lzs = np.full(len(log10_a0_grid), np.nan)
    lpms = np.empty(len(log10_a0_grid))
    chi2s = np.empty(len(log10_a0_grid))
    prev_x = None
    for k, la in enumerate(log10_a0_grid):
        a0 = 10.0 ** la
        if prev_x is None:
            tm, lpm = M.fit_map(g, model_name, a0_fixed=a0, eN_scale=eN_scale)
        else:
            def neg_lp(x: np.ndarray) -> float:
                val = M.log_posterior(x, g, model_name, a0_fixed=a0, eN_scale=eN_scale)
                return -val if np.isfinite(val) else 1e30
            res = optimize.minimize(neg_lp, prev_x, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
            if res.success and np.isfinite(res.fun):
                tm, lpm = res.x.copy(), -float(res.fun)
            else:
                tm, lpm = M.fit_map(g, model_name, a0_fixed=a0, eN_scale=eN_scale)
        prev_x = tm
        lz = M.laplace_log_evidence(tm, lpm, g, model_name, a0_fixed=a0, eN_scale=eN_scale)
        # БЕЗ fallback на сырой lpm (иначе возникают скачки +2.5..+9.5 нат)!
        lzs[k] = lz if np.isfinite(lz) else np.nan
        lpms[k] = lpm
        chi2s[k] = M.chi2_data(tm, g, model_name, a0_fixed=a0, eN_scale=eN_scale)
    return g.name, lzs, lpms, chi2s


def _summarize_1d_posterior(grid: np.ndarray, log_post: np.ndarray) -> dict:
    lp = log_post - np.max(log_post)
    p = np.exp(lp)
    norm = integrate.trapezoid(p, grid)
    p /= norm
    cdf = integrate.cumulative_trapezoid(p, grid, initial=0.0)
    q16, q50, q84 = np.interp([0.16, 0.50, 0.84], cdf, grid)
    mu = float(integrate.trapezoid(grid * p, grid))
    sd = float(np.sqrt(integrate.trapezoid(((grid - mu) ** 2) * p, grid)))
    idx_max = int(np.argmax(log_post))
    return {
        "log10_a0_map": float(grid[idx_max]),
        "a0_map": float(10.0 ** grid[idx_max]),
        "log10_a0_med": float(q50),
        "log10_a0_p16": float(q16),
        "log10_a0_p84": float(q84),
        "log10_a0_mean": mu,
        "log10_a0_std": sd,
        "a0_med": float(10.0 ** q50),
        "logZ_total_at_map": float(log_post[idx_max]),
        "logZ_marginal_over_a0": float(np.max(log_post) + np.log(norm) - np.log(grid[-1] - grid[0])),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_workers = min(8, max(2, __import__("os").cpu_count() or 4))
    print("=== Running [SYNTHETIC] calibration tests ===")
    synth = _synth_checks(n_workers=n_workers)
    print("4D Gaussian IS test:", json.dumps(synth["synthetic_gaussian_4d"], indent=2))
    rec = synth["synthetic_universal_a0_recovery"]
    print(f"Universal a0 recovery [SYNTHETIC]: n={rec['n_galaxies']}, true={rec['log10_a0_true']:.4f}, "
          f"ivw={rec['log10_a0_ivw']:.4f}+/-{rec['log10_a0_ivw_se']:.4f}, "
          f"raw_std={rec['raw_std_dex']:.4f}, med_err={rec['median_err_dex']:.4f}, "
          f"chi2_red={rec['reduced_chi2_around_true']:.3f}")
    (RESULTS_DIR / "synthetic_validation.json").write_text(json.dumps(synth, indent=2), encoding="utf-8")

    gals = M.load_sparc_sample()
    print(f"\n=== Global marginalized a0 inference on {len(gals)} real SPARC galaxies ===")
    grid_a0 = np.linspace(-10.15, -9.70, 37)  # step 0.0125 dex

    global_out = {"n_galaxies": len(gals), "n_pts": int(sum(g.npts for g in gals)), "grid_log10_a0": grid_a0.tolist(), "models": {}}

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for mname, e_scale in [("MOND-MLS", 1.0), ("MOND-Simp", 1.0), ("EFE-env", 1.0)]:
            ts = time.time()
            tasks = [(g, mname, grid_a0, e_scale) for g in gals]
            res_list = list(ex.map(_eval_galaxy_grid, tasks))
            mat_lz = np.vstack([r[1] for r in res_list])
            mat_chi2 = np.vstack([r[3] for r in res_list])
            # Используем общее пересечение галактик с валидным гессианом на ВСЕЙ сетке a0 (без fallback!)
            common_ok = np.all(np.isfinite(mat_lz), axis=1)
            sum_lz = np.sum(mat_lz[common_ok], axis=0)
            sum_chi2 = np.sum(mat_chi2, axis=0)
            summ = _summarize_1d_posterior(grid_a0, sum_lz)
            summ["n_common_valid_lap"] = int(np.sum(common_ok))
            summ["n_dropped_lap_nan"] = int(np.sum(~common_ok))
            summ["chi2_data_at_map"] = float(sum_chi2[int(np.argmax(sum_lz))])
            summ["chi2_min_all131"] = float(np.min(sum_chi2))
            summ["a0_at_min_chi2_all131"] = float(10.0 ** grid_a0[int(np.argmin(sum_chi2))])
            summ["sum_logZ_curve"] = sum_lz.tolist()
            summ["sum_chi2_curve"] = sum_chi2.tolist()
            # Проверка стабильности по подвыборкам Q=1 vs Q=2 и f_D (только валидные по Лапласу!)
            q_flags = np.array([g.Q for g in gals])
            fd_flags = np.array([g.f_D for g in gals])
            sub_checks = {}
            for label, mask in [
                ("Q1", (q_flags == 1) & common_ok),
                ("Q2", (q_flags == 2) & common_ok),
                ("fD_Hubble(1)", (fd_flags == 1) & common_ok),
                ("fD_TRGB_Ceph_SN(2,3,5)", np.isin(fd_flags, [2, 3, 5]) & common_ok),
                ("fD_UMa(4)", (fd_flags == 4) & common_ok),
            ]:
                if np.sum(mask) >= 3:
                    sc = _summarize_1d_posterior(grid_a0, np.sum(mat_lz[mask], axis=0))
                    sub_checks[label] = {
                        "n": int(np.sum(mask)),
                        "a0_med_1e10": sc["a0_med"] * 1e10,
                        "log10_a0_med": sc["log10_a0_med"],
                        "log10_a0_std": sc["log10_a0_std"],
                    }
            summ["subsample_checks"] = sub_checks
            global_out["models"][mname] = summ
            print(f"[{mname:10s}] a0_med = {summ['a0_med']*1e10:.4f}e-10 m/s^2 "
                  f"(log10={summ['log10_a0_med']:.4f} [{summ['log10_a0_p16']:.4f}, {summ['log10_a0_p84']:.4f}]), "
                  f"chi2_all={summ['chi2_data_at_map']:.1f}, lnZ_marg={summ['logZ_marginal_over_a0']:.2f} "
                  f"(valid_lap={summ['n_common_valid_lap']}/{len(gals)}, {time.time()-ts:.1f}s)")
            for k, v in sub_checks.items():
                print(f"    {k:24s} (n={v['n']:3d}): a0={v['a0_med_1e10']:.3f}e-10 (sd={v['log10_a0_std']:.4f} dex)")

        # === Проверка масштабирования барионного EFE: eN' = beta * eN_tg_050 ===
        # Считаем все beta на одном и том же множестве галактик с валидным гессианом!
        ts = time.time()
        beta_grid = np.array([0.0, 0.3, 1.0, 3.0, 10.0, 25.0, 50.0, 100.0, 200.0])
        a0_coarse = np.linspace(-10.05, -9.75, 19)
        beta_mats_lz = []
        beta_mats_lpm = []
        beta_mats_c2 = []
        for beta in beta_grid:
            tasks = [(g, "EFE-env-scaled", a0_coarse, float(beta)) for g in gals]
            res_list = list(ex.map(_eval_galaxy_grid, tasks))
            beta_mats_lz.append(np.vstack([r[1] for r in res_list]))
            beta_mats_lpm.append(np.vstack([r[2] for r in res_list]))
            beta_mats_c2.append(np.vstack([r[3] for r in res_list]))
        # Пересекаем валидные по Лапласу галактики только по физическому диапазону beta <= 10,
        # чтобы экстремальные beta=50..200 не выкидывали хорошие спирали (вкл. NGC5055)!
        common_beta_ok = np.ones(len(gals), dtype=bool)
        for beta, mat in zip(beta_grid, beta_mats_lz):
            if beta <= 10.0:
                common_beta_ok &= np.all(np.isfinite(mat), axis=1)
        efe_scale_res = []
        best_lnz = -np.inf
        best_beta = 0.0
        best_a0 = 1.2e-10
        for beta, mat_lz, mat_lpm, mat_chi2 in zip(beta_grid, beta_mats_lz, beta_mats_lpm, beta_mats_c2):
            sum_lz = np.sum(mat_lz[common_beta_ok], axis=0)
            sum_lpm_all = np.sum(mat_lpm, axis=0)
            sum_chi2 = np.sum(mat_chi2, axis=0)
            idx_m = int(np.argmax(sum_lz))
            idx_lpm = int(np.argmax(sum_lpm_all))
            sc = _summarize_1d_posterior(a0_coarse, sum_lz)
            efe_scale_res.append({
                "beta": float(beta),
                "median_e_mond": float(np.median(M.eN_to_e_simple(np.array([g.eN_tg_050 for g in gals]) * beta * (1.2e-10 / sc["a0_med"])))),
                "log10_a0_map": sc["log10_a0_map"],
                "a0_map_1e10": sc["a0_map"] * 1e10,
                "max_sum_lnZ": float(sum_lz[idx_m]),
                "lnZ_marg_over_a0": sc["logZ_marginal_over_a0"],
                "max_sum_lpm_all131": float(sum_lpm_all[idx_lpm]),
                "a0_at_max_lpm_1e10": float((10.0 ** a0_coarse[idx_lpm]) * 1e10),
                "chi2_data_at_map": float(sum_chi2[idx_m]),
                "chi2_min_all131": float(np.min(sum_chi2)),
                "a0_at_min_chi2_1e10": float((10.0 ** a0_coarse[int(np.argmin(sum_chi2))]) * 1e10),
            })
            if beta <= 10.0 and sc["logZ_marginal_over_a0"] > best_lnz:
                best_lnz = sc["logZ_marginal_over_a0"]
                best_beta = float(beta)
                best_a0 = sc["a0_map"]
            print(f"  EFE beta={beta:5.1f} (med_e={efe_scale_res[-1]['median_e_mond']:.4f}): "
                  f"a0_lap={sc['a0_map']*1e10:.3f}e-10, lpm131={efe_scale_res[-1]['max_sum_lpm_all131']:.1f}, "
                  f"chi2_min131={efe_scale_res[-1]['chi2_min_all131']:.1f}, "
                  f"lnZ_marg={sc['logZ_marginal_over_a0']:.2f} (common={int(common_beta_ok.sum())}/{len(gals)})")
        # Точный штраф Оккама за параметр beta (равномерный приор по log10 beta на [0.3, 200];
        # точки с невалидным Лапласом при экстремальных beta>=25 имеют lpm ниже пика на >170 нат -> вклад 0).
        log_b = np.log10(beta_grid[1:])
        lnz_b = np.array([r["lnZ_marg_over_a0"] for r in efe_scale_res[1:]])
        ok_b = np.isfinite(lnz_b)
        norm_b = integrate.trapezoid(np.exp(lnz_b[ok_b] - np.max(lnz_b[ok_b])), log_b[ok_b])
        occam_beta_nats = float(np.log(norm_b) - np.log(log_b[-1] - log_b[0]))
        global_out["efe_beta_scan"] = {
            "n_common_valid_lap": int(np.sum(common_beta_ok)),
            "rows": efe_scale_res,
            "best_beta": best_beta,
            "best_a0_at_best_beta": best_a0,
            "delta_lnZ_vs_beta0": float(best_lnz - efe_scale_res[0]["lnZ_marg_over_a0"]),
            "occam_beta_nats": occam_beta_nats,
        }
        print(f"EFE beta scan finished in {time.time()-ts:.1f}s. Best beta={best_beta}, "
              f"dlnZ vs beta=0 = {global_out['efe_beta_scan']['delta_lnZ_vs_beta0']:+.2f}, "
              f"occam_beta_nats = {occam_beta_nats:+.3f}")

    (RESULTS_DIR / "global_a0_fits.json").write_text(json.dumps(global_out, indent=2), encoding="utf-8")
    print(f"\nSaved results/global_a0_fits.json (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
