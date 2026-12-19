#!/usr/bin/env python3
"""Этап C: Статистический анализ универсальности a0, эффекта внешнего поля (EFE),
зависимости остатков от морфологии / поверхностной яркости и реестр провалов гипотезы.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import integrate, stats

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import models as M

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def hierarchical_normal_fit(
    x: np.ndarray,
    sig: np.ndarray,
    sig_lo: np.ndarray | None = None,
    sig_hi: np.ndarray | None = None,
) -> dict:
    """2D-апостериорная оценка (mu, sigma_int) для y_j ~ N(mu, sig_j^2 + sigma_int^2).
    При передаче sig_lo, sig_hi дополнительно оценивается асимметричная split-normal версия
    (учитывает скошенность апостериоров вблизи границ приора).
    """
    mu_grid = np.linspace(np.median(x) - 0.35, np.median(x) + 0.35, 161)
    si_grid = np.linspace(0.0, 0.80, 161)
    MM, SS = np.meshgrid(mu_grid, si_grid, indexing="ij")
    if sig_lo is not None and sig_hi is not None:
        # Для y_j наблюдаемого: если mu < x_j, используем нижний хвост sig_lo, иначе верхний sig_hi
        eff_sig = np.where(MM[:, :, None] < x[None, None, :], sig_lo[None, None, :], sig_hi[None, None, :])
        var = eff_sig ** 2 + SS[:, :, None] ** 2
    else:
        var = sig[None, None, :] ** 2 + SS[:, :, None] ** 2
    ll = -0.5 * np.sum(((x[None, None, :] - MM[:, :, None]) ** 2) / var + np.log(2.0 * np.pi * var), axis=2)

    ll0 = ll[:, 0]  # sigma_int = 0
    lp = ll - np.max(ll)
    post = np.exp(lp)
    # Маргинал по sigma_int
    p_si = integrate.trapezoid(post, mu_grid, axis=0)
    p_si /= integrate.trapezoid(p_si, si_grid)
    cdf_si = integrate.cumulative_trapezoid(p_si, si_grid, initial=0.0)
    si16, si50, si84, si95 = np.interp([0.16, 0.50, 0.84, 0.95], cdf_si, si_grid)

    # Маргинал по mu
    p_mu = integrate.trapezoid(post, si_grid, axis=1)
    p_mu /= integrate.trapezoid(p_mu, mu_grid)
    cdf_mu = integrate.cumulative_trapezoid(p_mu, mu_grid, initial=0.0)
    mu16, mu50, mu84 = np.interp([0.16, 0.50, 0.84], cdf_mu, mu_grid)

    # Отношение правдоподобий H0: sigma_int=0 vs H1: sigma_int>0 (сравнение с максимумом и байес-фактор)
    idx_mu0 = int(np.argmax(ll0))
    lrt = float(2.0 * (np.max(ll) - ll0[idx_mu0]))
    # Байес-фактор при плоском приоре si in [0, 0.80]: ln Z(H1) - ln Z(H0)
    z1 = float(integrate.trapezoid(integrate.trapezoid(np.exp(ll - np.max(ll)), mu_grid, axis=0), si_grid) / 0.80)
    z0 = float(integrate.trapezoid(np.exp(ll0 - np.max(ll)), mu_grid))
    lnB_scatter_vs_univ = float(np.log(z1 / max(z0, 1e-300)))

    # IVW (sigma_int=0) chi2 вокруг взвешенного среднего
    w = 1.0 / (sig ** 2)
    mu_ivw = float(np.sum(w * x) / np.sum(w))
    se_ivw = float(1.0 / np.sqrt(np.sum(w)))
    chi2_univ = float(np.sum(((x - mu_ivw) / sig) ** 2))
    dof_univ = len(x) - 1

    return {
        "n_gal": int(len(x)),
        "mu_med": float(mu50),
        "mu_p16": float(mu16),
        "mu_p84": float(mu84),
        "a0_mu_med_1e10": float(10.0 ** mu50 * 1e10),
        "sigma_int_med": float(si50),
        "sigma_int_p16": float(si16),
        "sigma_int_p84": float(si84),
        "sigma_int_p95": float(si95),
        "raw_std_dex": float(np.std(x, ddof=1)),
        "mad_sigma_dex": float(1.4826 * np.median(np.abs(x - np.median(x)))),
        "median_stat_err_dex": float(np.median(sig)),
        "mu_ivw": mu_ivw,
        "se_ivw": se_ivw,
        "chi2_univ": chi2_univ,
        "dof_univ": dof_univ,
        "chi2_red_univ": chi2_univ / dof_univ,
        "LRT_2dlnL": lrt,
        "lnB_H1_scatter_vs_H0_univ": lnB_scatter_vs_univ,
        "p_si_grid": si_grid.tolist(),
        "p_si_pdf": p_si.tolist(),
    }


def _corr_row(x: np.ndarray, y: np.ndarray, label_x: str, label_y: str) -> dict:
    m = np.isfinite(x) & np.isfinite(y)
    if np.sum(m) < 5:
        return {"x": label_x, "y": label_y, "n": int(np.sum(m)), "spearman_rho": np.nan, "spearman_p": np.nan}
    rho, p_sp = stats.spearmanr(x[m], y[m])
    r, p_pe = stats.pearsonr(x[m], y[m])
    return {
        "x": label_x,
        "y": label_y,
        "n": int(np.sum(m)),
        "spearman_rho": float(rho),
        "spearman_p": float(p_sp),
        "pearson_r": float(r),
        "pearson_p": float(p_pe),
    }


def main() -> None:
    df = pd.read_csv(RESULTS_DIR / "mcmc_galaxy_fits.csv")
    rdf = pd.read_csv(RESULTS_DIR / "mcmc_point_residuals.csv")
    sdf = pd.read_csv(RESULTS_DIR / "model_comparison_summary.csv")
    ga = json.loads((RESULTS_DIR / "global_a0_fits.json").read_text(encoding="utf-8"))
    env = pd.read_csv(ROOT / "data" / "sparc_environment.csv")

    report: dict = {}

    # 1. Глобальные штрафы Оккама за фиксированное глобальное a0 (и вычисленный интеграл по beta!)
    occam_adj = {}
    for mname in ["MOND-MLS", "MOND-Simp", "EFE-env"]:
        gm = ga["models"][mname]
        occam_adj[mname] = float(gm["logZ_marginal_over_a0"] - gm["logZ_total_at_map"])
    # Заменён хардкод -1.5: используем точный 1D-интеграл по log10(beta) из global_a0_fits.json
    if "occam_beta_nats" in ga.get("efe_beta_scan", {}):
        occam_beta = float(ga["efe_beta_scan"]["occam_beta_nats"])
    else:
        rows_b = ga["efe_beta_scan"]["rows"][1:]  # beta > 0
        log_b = np.log10([r["beta"] for r in rows_b])
        lnz_b = np.array([r["lnZ_marg_over_a0"] for r in rows_b])
        norm_b = integrate.trapezoid(np.exp(lnz_b - np.max(lnz_b)), log_b)
        occam_beta = float(np.log(norm_b) - np.log(log_b[-1] - log_b[0]))
    occam_adj["EFE-env-scaled"] = float(occam_adj["EFE-env"] + occam_beta)
    report["global_occam_penalties_nats"] = occam_adj
    report["occam_beta_nats"] = occam_beta

    # 2. Проверка пересечения валидных lnZ_IS (гарантируем сравнение на одинаковом наборе галактик!)
    models_all = sdf["model"].tolist()
    valid_sets = {}
    for mn in models_all:
        sub = df[df["model"] == mn]
        valid_sets[mn] = set(sub.loc[np.isfinite(sub["lnZ_IS"]), "Galaxy"])
    common_is_gals = sorted(set.intersection(*valid_sets.values()))
    report["common_valid_IS_galaxies"] = len(common_is_gals)
    report["total_galaxies"] = int(df["Galaxy"].nunique())
    print(f"Common valid lnZ_IS galaxies across ALL 10 models: {len(common_is_gals)} / {df['Galaxy'].nunique()}")

    # Пересчитаем парные байесовские факторы строго на общих галактиках (+ Occam для глобальных параметров)
    ref_gals = common_is_gals
    lnz_common = {}
    for mn in models_all:
        sub = df[(df["model"] == mn) & (df["Galaxy"].isin(ref_gals))]
        lnz_common[mn] = float(sub["lnZ_IS"].sum()) + occam_adj.get(mn, 0.0)
    report["lnZ_total_common_with_global_occam"] = lnz_common

    # 3. Тест универсальности a0
    univ_out = {}
    for mn in ["MOND-MLS-free-a0", "MOND-Simp-free-a0"]:
        sub = df[df["model"] == mn].merge(env[["Galaxy", "eN_2m_050", "e_dyn_tg_050"]], on="Galaxy", how="left")
        x = sub["log10_a0_med"].values
        sig_lo = np.maximum(x - sub["log10_a0_p16"].values, 1e-4)
        sig_hi = np.maximum(sub["log10_a0_p84"].values - x, 1e-4)
        sig = 0.5 * (sig_lo + sig_hi)
        hfit = hierarchical_normal_fit(x, sig)
        hfit_asym = hierarchical_normal_fit(x, sig, sig_lo=sig_lo, sig_hi=sig_hi)
        hfit["sigma_int_asym_med"] = hfit_asym["sigma_int_med"]
        hfit["sigma_int_asym_p16"] = hfit_asym["sigma_int_p16"]
        hfit["sigma_int_asym_p84"] = hfit_asym["sigma_int_p84"]
        # Проверка устойчивости: обрезка 10% худших по chi2/dof(base), без границ приора, чистая подвыборка
        base_mn = "MOND-MLS" if "MLS" in mn else "MOND-Simp"
        base_c2r = df[df["model"] == base_mn].set_index("Galaxy")
        sub["base_chi2_red"] = sub["Galaxy"].map(base_c2r["chi2_med"] / base_c2r["dof"])
        trim_checks = {}
        for tlbl, tmask in [
            ("trim10_chi2r", sub["base_chi2_red"] <= np.percentile(sub["base_chi2_red"], 90)),
            ("good_chi2r_lt2", sub["base_chi2_red"] < 2.0),
            ("excl_bounds_m113_m87", (x > -11.3) & (x < -8.7)),
            ("ultraclean_Q1_nobul_i40_80_c2lt2", (sub["Q"] == 1) & (~sub["has_bulge"]) & (sub["inc0"] >= 40) & (sub["inc0"] <= 80) & (sub["base_chi2_red"] < 2.0)),
        ]:
            sm = sub[tmask]
            if len(sm) >= 8:
                hf_t = hierarchical_normal_fit(sm["log10_a0_med"].values, 0.5 * (sm["log10_a0_p84"].values - sm["log10_a0_p16"].values))
                r_sb, p_sb = stats.spearmanr(np.log10(np.maximum(sm["SBeff"].values, 1e-3)), sm["log10_a0_med"].values)
                r_t, p_t = stats.spearmanr(sm["T"].values, sm["log10_a0_med"].values)
                trim_checks[tlbl] = {
                    "n": int(len(sm)),
                    "sigma_int_med": hf_t["sigma_int_med"],
                    "sigma_int_p16": hf_t["sigma_int_p16"],
                    "sigma_int_p84": hf_t["sigma_int_p84"],
                    "rho_SBeff": float(r_sb), "p_SBeff": float(p_sb),
                    "rho_T": float(r_t), "p_T": float(p_t),
                }
        hfit["trimmed_checks"] = trim_checks
        corrs = [
            _corr_row(sub["T"].values.astype(float), x, "Hubble_T", "log10_a0"),
            _corr_row(np.log10(np.maximum(sub["SBeff"].values, 1e-3)), x, "log10_SBeff", "log10_a0"),
            _corr_row(np.log10(np.maximum(sub["SBdisk"].values, 1e-3)), x, "log10_SBdisk", "log10_a0"),
            _corr_row(np.log10(sub["D0"].values), x, "log10_D0", "log10_a0"),
            _corr_row(sub["inc0"].values, x, "Inc_deg", "log10_a0"),
            _corr_row(np.log10(np.maximum(sub["L36"].values, 1e-5)), x, "log10_L36", "log10_a0"),
            _corr_row(np.log10(np.maximum(sub["eN_tg_050"].values, 1e-8)), x, "log10_eN_tg_050", "log10_a0"),
            _corr_row(np.log10(np.maximum(sub["eN_2m_050"].values, 1e-8)), x, "log10_eN_2m_050", "log10_a0"),
            _corr_row(sub["chi2_med"].values / sub["dof"].values, x, "chi2_red", "log10_a0"),
        ]
        # Проверка по методу расстояния f_D (Kruskal-Wallis)
        groups_fd = [sub.loc[sub["f_D"] == fd, "log10_a0_med"].values for fd in sorted(sub["f_D"].unique()) if (sub["f_D"] == fd).sum() >= 3]
        kw_stat, kw_p = stats.kruskal(*groups_fd) if len(groups_fd) >= 2 else (np.nan, np.nan)
        fd_summary = {}
        for fd in sorted(sub["f_D"].unique()):
            sf = sub[sub["f_D"] == fd]
            fd_summary[int(fd)] = {
                "n": int(len(sf)),
                "med_log10_a0": float(np.median(sf["log10_a0_med"])),
                "iqr_log10_a0": float(np.percentile(sf["log10_a0_med"], 75) - np.percentile(sf["log10_a0_med"], 25)),
                "med_a0_1e10": float(10.0 ** np.median(sf["log10_a0_med"]) * 1e10),
            }
        # Q=1 vs Q=2 Mann-Whitney
        q1 = sub.loc[sub["Q"] == 1, "log10_a0_med"].values
        q2 = sub.loc[sub["Q"] == 2, "log10_a0_med"].values
        mw_q, p_q = stats.mannwhitneyu(q1, q2)

        univ_out[mn] = {
            "hierarchical_fit": hfit,
            "correlations": corrs,
            "fD_kruskal_H": float(kw_stat),
            "fD_kruskal_p": float(kw_p),
            "fD_breakdown": fd_summary,
            "Q1_vs_Q2_mannwhitney_p": float(p_q),
            "Q1_med_a0_1e10": float(10.0 ** np.median(q1) * 1e10),
            "Q2_med_a0_1e10": float(10.0 ** np.median(q2) * 1e10),
        }
        print(f"\n[{mn}] Universality test:")
        print(f"  mu = {hfit['mu_med']:.4f} [{hfit['mu_p16']:.4f}, {hfit['mu_p84']:.4f}] "
              f"(a0={hfit['a0_mu_med_1e10']:.3f}e-10)")
        print(f"  sigma_int = {hfit['sigma_int_med']:.4f} [{hfit['sigma_int_p16']:.4f}, {hfit['sigma_int_p84']:.4f}] "
              f"(95% upper={hfit['sigma_int_p95']:.4f} dex)")
        print(f"  raw_std={hfit['raw_std_dex']:.4f}, med_stat_err={hfit['median_stat_err_dex']:.4f}, "
              f"chi2_red_univ={hfit['chi2_red_univ']:.2f}, LRT={hfit['LRT_2dlnL']:.1f}, "
              f"lnB(scatter vs univ)={hfit['lnB_H1_scatter_vs_H0_univ']:+.2f}")
        print(f"  Kruskal(f_D): H={kw_stat:.2f}, p={kw_p:.4f}; Mann-Whitney(Q1 vs Q2): p={p_q:.4f}")
        for c in corrs:
            if abs(c["spearman_rho"]) >= 0.15 or c["spearman_p"] < 0.05:
                print(f"    CORR {c['x']:16s} vs log10_a0: rho={c['spearman_rho']:+.3f} (p={c['spearman_p']:.2e})")
    report["a0_universality"] = univ_out

    # 4. Анализ EFE (EFE-free vs MOND-Simp и корреляция с каталогом окружения!)
    efe_f = df[df["model"] == "EFE-free"].merge(
        env[["Galaxy", "eN_2m_050", "n_groups_5Mpc", "n_rich_proj"]], on="Galaxy", how="left"
    )
    simp_f = df[df["model"] == "MOND-Simp"].set_index("Galaxy")
    efe_f["dchi2_vs_simp"] = efe_f["Galaxy"].map(simp_f["chi2_med"]) - efe_f["chi2_med"]
    efe_f["dlnZ_vs_simp"] = efe_f["lnZ_IS"] - efe_f["Galaxy"].map(simp_f["lnZ_IS"])
    efe_f["log10_eN_tg"] = np.log10(np.maximum(efe_f["eN_tg_050"], 1e-8))
    efe_f["log10_eN_2m"] = np.log10(np.maximum(efe_f["eN_2m_050"], 1e-8))
    efe_f["log10_e_env_mond"] = np.log10(np.maximum(M.eN_to_e_simple(efe_f["eN_tg_050"].values), 1e-8))

    efe_corrs = [
        _corr_row(efe_f["log10_eN_tg"].values, efe_f["log10_e_med"].values, "log10_eN_tg_050", "log10_e_fit"),
        _corr_row(efe_f["log10_eN_2m"].values, efe_f["log10_e_med"].values, "log10_eN_2m_050", "log10_e_fit"),
        _corr_row(np.log10(np.maximum(efe_f["e_dyn_tg_050"].values, 1e-8)), efe_f["log10_e_med"].values, "log10_e_dyn_tg", "log10_e_fit"),
        _corr_row(efe_f["T"].values.astype(float), efe_f["log10_e_med"].values, "Hubble_T", "log10_e_fit"),
        _corr_row(np.log10(np.maximum(efe_f["SBeff"].values, 1e-3)), efe_f["log10_e_med"].values, "log10_SBeff", "log10_e_fit"),
        _corr_row(np.log10(np.maximum(efe_f["L36"].values, 1e-5)), efe_f["log10_e_med"].values, "log10_L36", "log10_e_fit"),
        _corr_row(efe_f["log10_eN_tg"].values, efe_f["dchi2_vs_simp"].values, "log10_eN_tg_050", "dchi2_Simp_minus_EFEfree"),
        _corr_row(efe_f["log10_eN_tg"].values, efe_f["dlnZ_vs_simp"].values, "log10_eN_tg_050", "dlnZ_EFEfree_vs_Simp"),
    ]
    # Тест нижний vs верхний терциль окружения
    q33, q67 = np.percentile(efe_f["eN_tg_050"], [33.3, 66.7])
    iso = efe_f[efe_f["eN_tg_050"] <= q33]
    dense = efe_f[efe_f["eN_tg_050"] >= q67]
    mw_e, p_e = stats.mannwhitneyu(iso["log10_e_med"], dense["log10_e_med"])

    # Диагностика остатков внешнего RAR (Chae+2020-стиль: log10(g_obs/g_pred) при g_bar < 10^-10.3 м/с^2)
    r_mls = rdf[rdf["model"] == "MOND-MLS"].copy()
    r_low = r_mls[(r_mls["g_bar"] > 0) & (r_mls["g_bar"] < 10.0 ** -10.3) & np.isfinite(r_mls["resid_logg"])]
    low_iso = r_low[r_low["eN_tg_050"] <= q33]["resid_logg"].values
    low_dense = r_low[r_low["eN_tg_050"] >= q67]["resid_logg"].values
    mw_rar, p_rar = stats.mannwhitneyu(low_iso, low_dense)

    r_out = r_mls[(r_mls["R_over_Reff"] >= 2.0) & np.isfinite(r_mls["resid_logg"])]
    out_iso = r_out[r_out["eN_tg_050"] <= q33]["resid_logg"].values
    out_dense = r_out[r_out["eN_tg_050"] >= q67]["resid_logg"].values
    mw_out, p_out = stats.mannwhitneyu(out_iso, out_dense)

    report["efe_analysis"] = {
        "n_gal": int(len(efe_f)),
        "med_log10_e_fit": float(np.median(efe_f["log10_e_med"])),
        "iqr_log10_e_fit": [float(np.percentile(efe_f["log10_e_med"], 25)), float(np.percentile(efe_f["log10_e_med"], 75))],
        "med_e_fit": float(10.0 ** np.median(efe_f["log10_e_med"])),
        "med_e_env_mond": float(np.median(10.0 ** efe_f["log10_e_env_mond"])),
        "frac_dlnZ_gt_2": float(np.mean(efe_f["dlnZ_vs_simp"] > 2.0)),
        "n_dlnZ_gt_2": int(np.sum(efe_f["dlnZ_vs_simp"] > 2.0)),
        "n_dlnZ_lt_m2": int(np.sum(efe_f["dlnZ_vs_simp"] < -2.0)),
        "correlations": efe_corrs,
        "tercile_iso_vs_dense_log10_e_fit": {
            "eN_q33": float(q33),
            "eN_q67": float(q67),
            "iso_med_log10_e": float(np.median(iso["log10_e_med"])),
            "dense_med_log10_e": float(np.median(dense["log10_e_med"])),
            "mannwhitney_p": float(p_e),
        },
        "outer_RAR_downturn_test_MLS": {
            "low_gbar_n_iso": int(len(low_iso)),
            "low_gbar_n_dense": int(len(low_dense)),
            "low_gbar_iso_med_dlogg": float(np.median(low_iso)),
            "low_gbar_dense_med_dlogg": float(np.median(low_dense)),
            "low_gbar_iso_mean_dlogg": float(np.mean(low_iso)),
            "low_gbar_dense_mean_dlogg": float(np.mean(low_dense)),
            "low_gbar_diff_dense_minus_iso": float(np.mean(low_dense) - np.mean(low_iso)),
            "low_gbar_mannwhitney_p": float(p_rar),
            "outer_2Reff_n_iso": int(len(out_iso)),
            "outer_2Reff_n_dense": int(len(out_dense)),
            "outer_2Reff_iso_mean_dlogg": float(np.mean(out_iso)),
            "outer_2Reff_dense_mean_dlogg": float(np.mean(out_dense)),
            "outer_2Reff_diff_dense_minus_iso": float(np.mean(out_dense) - np.mean(out_iso)),
            "outer_2Reff_mannwhitney_p": float(p_out),
        },
    }
    print("\n[EFE-free] vs [MOND-Simp] & Environment:")
    print(f"  med e_fit = {report['efe_analysis']['med_e_fit']:.4f} vs med e_env(Tully15) = {report['efe_analysis']['med_e_env_mond']:.4f}")
    print(f"  dlnZ > +2: {report['efe_analysis']['n_dlnZ_gt_2']}, dlnZ < -2: {report['efe_analysis']['n_dlnZ_lt_m2']}")
    print(f"  iso vs dense log10_e_fit: {np.median(iso['log10_e_med']):.3f} vs {np.median(dense['log10_e_med']):.3f} (p={p_e:.4f})")
    print(f"  RAR low-gbar dlogg: iso={np.mean(low_iso):+.4f} vs dense={np.mean(low_dense):+.4f} (p={p_rar:.4f})")
    print(f"  RAR R>2Reff dlogg:  iso={np.mean(out_iso):+.4f} vs dense={np.mean(out_dense):+.4f} (p={p_out:.4f})")
    for c in efe_corrs:
        print(f"    CORR {c['x']:18s} vs {c['y']:24s}: rho={c['spearman_rho']:+.3f} (p={c['spearman_p']:.2e})")

    # 4b. Разложение EFE-сигнала (dlogL vs dprior, сдвиг a0 vs чистый EFE) для исключения неверной атрибуции
    # Берём точные a0_fixed из mcmc_galaxy_fits.csv для строгой согласованности с MCMC-таблицей!
    a0_simp_g = float(df.loc[df["model"] == "MOND-Simp", "a0_fixed"].iloc[0])
    a0_efe_g = float(df.loc[df["model"] == "EFE-env", "a0_fixed"].iloc[0])
    gmap_all = {g.name: g for g in M.load_sparc_sample()}
    efe_decomp = []
    for gn in ["NGC5055", "IC2574", "NGC5033", "NGC2403", "NGC3198", "NGC1003", "F571-8"]:
        g = gmap_all[gn]
        tm_s, lpm_s = M.fit_map(g, "MOND-Simp", a0_fixed=a0_simp_g)
        tm_s2, lpm_s2 = M.fit_map(g, "MOND-Simp", a0_fixed=a0_efe_g)
        tm_e, lpm_e = M.fit_map(g, "EFE-env", a0_fixed=a0_efe_g)
        ll_s = M.log_likelihood(tm_s, g, "MOND-Simp", a0_fixed=a0_simp_g)
        ll_s2 = M.log_likelihood(tm_s2, g, "MOND-Simp", a0_fixed=a0_efe_g)
        ll_e = M.log_likelihood(tm_e, g, "EFE-env", a0_fixed=a0_efe_g)
        lp_s = M.log_prior(tm_s, g, "MOND-Simp")
        lp_e = M.log_prior(tm_e, g, "EFE-env")
        efe_decomp.append({
            "Galaxy": gn,
            "dlogL_total": float(ll_e - ll_s),
            "dprior_total": float(lp_e - lp_s),
            "dlogp_a0_shift": float(lpm_s2 - lpm_s),
            "dlogp_pure_EFE": float(lpm_e - lpm_s2),
            "Yd_Simp": float(np.exp(tm_s[0])),
            "Yd_EFE": float(np.exp(tm_e[0])),
        })
    report["efe_signal_decomposition"] = efe_decomp

    # 5. Зависимость остатков от морфологии и поверхностной яркости
    resid_tests = {}
    for mn in ["NFW-DM14", "Burkert", "MOND-MLS", "MOND-Simp", "EFE-env"]:
        sub_p = rdf[(rdf["model"] == mn) & np.isfinite(rdf["resid_logg"])].copy()
        sub_g = df[df["model"] == mn].copy()
        sub_g["chi2_red"] = sub_g["chi2_med"] / sub_g["dof"]
        corrs_p = [
            _corr_row(sub_p["T"].values.astype(float), sub_p["resid_logg"].values, "Hubble_T", "resid_logg"),
            _corr_row(np.log10(np.maximum(sub_p["SBeff"].values, 1e-3)), sub_p["resid_logg"].values, "log10_SBeff", "resid_logg"),
            _corr_row(np.log10(np.maximum(sub_p["SBdisk_r"].values, 1e-3)), sub_p["resid_logg"].values, "log10_SBdisk_local", "resid_logg"),
            _corr_row(np.log10(np.maximum(sub_p["R_over_Reff"].values, 1e-3)), sub_p["resid_logg"].values, "log10_R_over_Reff", "resid_logg"),
            _corr_row(np.log10(np.maximum(sub_p["g_bar"].values, 1e-15)), sub_p["resid_logg"].values, "log10_g_bar", "resid_logg"),
            _corr_row(np.log10(np.maximum(sub_p["eN_tg_050"].values, 1e-8)), sub_p["resid_logg"].values, "log10_eN_tg_050", "resid_logg"),
            _corr_row(sub_g["T"].values.astype(float), sub_g["chi2_red"].values, "Hubble_T", "gal_chi2_red"),
            _corr_row(np.log10(np.maximum(sub_g["SBeff"].values, 1e-3)), sub_g["chi2_red"].values, "log10_SBeff", "gal_chi2_red"),
        ]
        # Биннирование по морфологии и поверхностной яркости
        bins = {}
        for lbl, m in [
            ("Early (T<=3)", sub_p["T"] <= 3),
            ("Mid (4<=T<=6)", (sub_p["T"] >= 4) & (sub_p["T"] <= 6)),
            ("Late (T>=7)", sub_p["T"] >= 7),
            ("LSB (SBeff<50)", sub_p["SBeff"] < 50),
            ("ISB (50<=SBeff<300)", (sub_p["SBeff"] >= 50) & (sub_p["SBeff"] < 300)),
            ("HSB (SBeff>=300)", sub_p["SBeff"] >= 300),
        ]:
            v = sub_p.loc[m, "resid_logg"].values
            vs = sub_p.loc[m, "resid_sigma"].values
            bins[lbl] = {
                "n_pts": int(len(v)),
                "med_dlogg": float(np.median(v)),
                "std_dlogg": float(np.std(v, ddof=1)),
                "rms_resid_sigma": float(np.sqrt(np.mean(vs ** 2))),
            }
        # Общий RMS разброс RAR (в dex)
        pos = sub_p["g_bar"] > 0
        resid_tests[mn] = {
            "rms_dlogg_dex": float(np.sqrt(np.mean(sub_p.loc[pos, "resid_logg"] ** 2))),
            "std_dlogg_dex": float(np.std(sub_p.loc[pos, "resid_logg"], ddof=1)),
            "mad_dlogg_dex": float(1.4826 * np.median(np.abs(sub_p.loc[pos, "resid_logg"]))),
            "rms_resid_kms": float(np.sqrt(np.mean(sub_p["resid_kms"] ** 2))),
            "correlations": corrs_p,
            "bins": bins,
        }
    report["residual_diagnostics"] = resid_tests

    # 6. Парные сравнения побед/поражений по галактикам (ln B)
    pairs = [
        ("MOND-MLS", "NFW-DM14"),
        ("MOND-MLS", "Burkert"),
        ("EFE-free", "MOND-Simp"),
        ("EFE-env", "MOND-Simp"),
        ("NFW-free", "NFW-DM14"),
        ("MOND-MLS-free-a0", "MOND-MLS"),
    ]
    h2h = {}
    for a, b in pairs:
        sa = df[df["model"] == a].set_index("Galaxy")
        sb = df[df["model"] == b].set_index("Galaxy")
        common = sa.index.intersection(sb.index)
        dlnz = (sa.loc[common, "lnZ_IS"] - sb.loc[common, "lnZ_IS"]).dropna()
        dchi2 = sb.loc[common, "chi2_med"] - sa.loc[common, "chi2_med"]  # >0 means A has lower chi2
        h2h[f"{a}_vs_{b}"] = {
            "n_gal": int(len(dlnz)),
            "a_wins_gt2": int((dlnz > 2.0).sum()),
            "a_strong_gt5": int((dlnz > 5.0).sum()),
            "b_wins_gt2": int((dlnz < -2.0).sum()),
            "b_strong_gt5": int((dlnz < -5.0).sum()),
            "tie_abs_lt2": int((dlnz.abs() <= 2.0).sum()),
            "median_dlnZ_a_minus_b": float(dlnz.median()),
            "sum_dlnZ_a_minus_b_raw": float(dlnz.sum()),
            "median_dchi2_b_minus_a": float(dchi2.median()),
        }
    report["head_to_head"] = h2h
    print("\n=== Head-to-head Bayes factor (ln B = ln Z_A - ln Z_B, raw per-galaxy) ===")
    for k, v in h2h.items():
        print(f"  {k:32s}: A>2={v['a_wins_gt2']:3d} (A>5={v['a_strong_gt5']:2d}), "
              f"tie={v['tie_abs_lt2']:3d}, B>2={v['b_wins_gt2']:3d} (B>5={v['b_strong_gt5']:2d}), "
              f"med={v['median_dlnZ_a_minus_b']:+.2f}, sum={v['sum_dlnZ_a_minus_b_raw']:+.1f}")

    # 7. Реестр провалов гипотезы MOND-MLS (топ-15 худших галактик + галактики, где NFW-DM14 >> MOND-MLS)
    mls = df[df["model"] == "MOND-MLS"].copy().set_index("Galaxy")
    nfw = df[df["model"] == "NFW-DM14"].copy().set_index("Galaxy")
    bur = df[df["model"] == "Burkert"].copy().set_index("Galaxy")
    efr = df[df["model"] == "EFE-free"].copy().set_index("Galaxy")
    mls["chi2_red"] = mls["chi2_med"] / mls["dof"]
    mls["dlnZ_NFW_minus_MLS"] = nfw["lnZ_IS"] - mls["lnZ_IS"]
    mls["dlnZ_Bur_minus_MLS"] = bur["lnZ_IS"] - mls["lnZ_IS"]
    mls["dlnZ_EFE_minus_MLS"] = efr["lnZ_IS"] - mls["lnZ_IS"]
    mls["chi2_red_NFW"] = nfw["chi2_med"] / nfw["dof"]
    mls["chi2_red_EFE"] = efr["chi2_med"] / efr["dof"]
    mls["e_fit_EFE"] = 10.0 ** efr["log10_e_med"]
    mls["D_pull_sigma"] = (mls["delta_D_med"] - 1.0) / (mls["e_D"] / mls["D0"])
    mls["inc_pull_sigma"] = (mls["inc_deg_med"] - mls["inc0"]) / mls["e_inc"]

    worst_cols = [
        "T", "Q", "f_D", "npts", "has_bulge", "SBeff", "Vflat",
        "chi2_med", "dof", "chi2_red", "chi2_red_NFW", "chi2_red_EFE",
        "dlnZ_NFW_minus_MLS", "dlnZ_Bur_minus_MLS", "dlnZ_EFE_minus_MLS",
        "Yd_med", "D_pull_sigma", "inc_pull_sigma", "e_fit_EFE", "eN_tg_050",
    ]
    worst_chi2 = mls.sort_values("chi2_red", ascending=False).head(15)[worst_cols].reset_index()
    worst_lnz = mls.sort_values("dlnZ_NFW_minus_MLS", ascending=False).head(15)[worst_cols].reset_index()
    worst_chi2.to_csv(RESULTS_DIR / "mond_failures_by_chi2.csv", index=False)
    worst_lnz.to_csv(RESULTS_DIR / "mond_failures_by_bayes_factor.csv", index=False)
    print("\n=== Top 10 worst MOND-MLS galaxies by chi2/dof ===")
    print(worst_chi2[["Galaxy", "T", "Q", "has_bulge", "chi2_red", "chi2_red_NFW", "dlnZ_NFW_minus_MLS", "Yd_med", "D_pull_sigma", "inc_pull_sigma"]].head(10).to_string(index=False))

    # 8. Проверка устойчивости: расширенная выборка Q=1,2, i>=30, N>=6 (147 галактик) и исключенные Q=3 (12 галактик) — MAP
    a0_mls = ga["models"]["MOND-MLS"]["a0_med"]
    sens_out = {}
    for label, q_al, min_i, min_n in [
        ("Q12_i30_N6", (1, 2), 30.0, 6),
        ("Q3_excluded", (3,), 0.0, 5),
        ("Q1_only_i30_N8", (1,), 30.0, 8),
    ]:
        gs = M.load_sparc_sample(quality_allowed=q_al, min_inc_deg=min_i, min_npts=min_n)
        c_mls, c_nfw, n_pts_s = 0.0, 0.0, 0
        for g in gs:
            tm_m, _ = M.fit_map(g, "MOND-MLS", a0_fixed=a0_mls)
            tm_n, _ = M.fit_map(g, "NFW-DM14")
            c_mls += M.chi2_data(tm_m, g, "MOND-MLS", a0_fixed=a0_mls)
            c_nfw += M.chi2_data(tm_n, g, "NFW-DM14")
            n_pts_s += g.npts
        k_nu = sum(4 if g.has_bulge else 3 for g in gs)
        sens_out[label] = {
            "n_gal": len(gs),
            "n_pts": n_pts_s,
            "chi2_map_MLS": float(c_mls),
            "chi2_red_MLS": float(c_mls / max(n_pts_s - k_nu - 1, 1)),
            "chi2_map_NFW_DM14": float(c_nfw),
            "chi2_red_NFW_DM14": float(c_nfw / max(n_pts_s - k_nu - 2 * len(gs), 1)),
        }
    report["sensitivity_samples_MAP"] = sens_out
    print("\n=== Sensitivity samples (MAP chi2) ===")
    for k, v in sens_out.items():
        print(f"  {k:16s}: n_gal={v['n_gal']:3d}, n_pts={v['n_pts']:4d}, "
              f"MLS chi2_red={v['chi2_red_MLS']:.2f}, NFW-DM14 chi2_red={v['chi2_red_NFW_DM14']:.2f}")

    (RESULTS_DIR / "analysis_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved results/analysis_summary.json, mond_failures_by_chi2.csv, mond_failures_by_bayes_factor.csv")


if __name__ == "__main__":
    main()
