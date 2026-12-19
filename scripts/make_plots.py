#!/usr/bin/env python3
"""Построение публикационных графиков в plots/ по результатам MCMC-анализа SPARC."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import corner

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import models as M

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CHAINS_DIR = RESULTS_DIR / "chains"
PLOTS_DIR = ROOT / "plots"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "NFW-DM14": "#1f77b4",
    "NFW-free": "#6baed6",
    "Burkert": "#9467bd",
    "MOND-MLS": "#d62728",
    "MOND-Simp": "#ff7f0e",
    "EFE-env": "#2ca02c",
    "EFE-env-scaled": "#17becf",
    "EFE-free": "#1b7837",
}


def plot_01_global_a0(ga: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    grid = np.array(ga["grid_log10_a0"])
    a0_vals = 10.0 ** grid * 1e10

    ax = axes[0]
    for mn in ["MOND-MLS", "MOND-Simp", "EFE-env"]:
        lz = np.array(ga["models"][mn]["sum_logZ_curve"])
        dlz = lz - np.max(lz)
        p = np.exp(dlz)
        p /= np.trapezoid(p, a0_vals)
        med = ga["models"][mn]["a0_med"] * 1e10
        ax.plot(a0_vals, p, lw=2.0, color=COLORS[mn], label=f"{mn}: {med:.3f}")
    ax.axvline(1.2, color="k", ls="--", lw=1.0, alpha=0.6, label=r"$1.2\times 10^{-10}$ (MLS16)")
    ax.set_xlabel(r"$a_0\ [10^{-10}\ \mathrm{м/с^2}]$")
    ax.set_ylabel("Апостериорная плотность")
    ax.set_title(r"Глобальное $a_0$ (маргинализация по 131 гал.)")
    ax.set_xlim(0.85, 1.55)
    ax.legend(frameon=False)

    ax = axes[1]
    rows = ga["efe_beta_scan"]["rows"]
    betas = [r["beta"] for r in rows]
    dlnz = [r["lnZ_marg_over_a0"] - rows[0]["lnZ_marg_over_a0"] for r in rows]
    chi2s = [r["chi2_data_at_map"] for r in rows]
    x_pos = np.arange(len(betas))
    ax.plot(x_pos, dlnz, "o-", color=COLORS["EFE-env"], lw=2.0, ms=6)
    ax.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{b:g}" for b in betas], rotation=35)
    ax.set_xlabel(r"Множитель барионного EFE $\beta$ ($e'_N = \beta e_{N,\mathrm{Tully15}}$)")
    ax.set_ylabel(r"$\Delta \ln Z$ относительно $\beta=0$ (Simple)")
    ax.set_title("Тест масштабирования каталожного EFE")

    ax = axes[2]
    ax.plot(x_pos, chi2s, "s-", color="#444444", lw=2.0, ms=5.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{b:g}" for b in betas], rotation=35)
    ax.set_xlabel(r"Множитель барионного EFE $\beta$")
    ax.set_ylabel(r"Суммарный $\chi^2_{\mathrm{data}}$ (MAP)")
    ax.set_title(r"Изменение $\chi^2_{\mathrm{data}}$ от силы внешнего поля")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_global_a0_posterior.png", bbox_inches="tight")
    plt.close(fig)


def _plot_rc_grid(gnames: list[str], df: pd.DataFrame, gals_map: dict, out_path: Path, title: str, ncols: int = 3) -> None:
    nrows = int(np.ceil(len(gnames) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.7 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, gn in zip(axes, gnames):
        g = gals_map[gn]
        ax.errorbar(g.R0, g.Vobs0, yerr=g.e_Vobs0, fmt="o", color="k", ms=3.5, lw=1.0, capsize=2, label="SPARC данные", zorder=5)
        # Барионный профиль (из MOND-MLS медианы)
        row_mls = df[(df["Galaxy"] == gn) & (df["model"] == "MOND-MLS")].iloc[0]
        th_mls = np.array([row_mls[f"{p}_med"] for p in M.get_param_names(g, "MOND-MLS")])
        vm_mls, vb_mls = M.predict_velocity(th_mls, g, "MOND-MLS", a0_fixed=row_mls["a0_fixed"])
        ax.plot(g.R0, np.abs(vb_mls), ls=":", color="gray", lw=1.6, label="Барионы")
        ax.plot(g.R0, vm_mls, color=COLORS["MOND-MLS"], lw=2.0, label=f"MOND-MLS ($\\chi^2_r$={row_mls['chi2_med']/row_mls['dof']:.2f})")

        row_nfw = df[(df["Galaxy"] == gn) & (df["model"] == "NFW-DM14")].iloc[0]
        th_nfw = np.array([row_nfw[f"{p}_med"] for p in M.get_param_names(g, "NFW-DM14")])
        vm_nfw, _ = M.predict_velocity(th_nfw, g, "NFW-DM14")
        ax.plot(g.R0, vm_nfw, color=COLORS["NFW-DM14"], lw=1.9, ls="--", label=f"NFW-DM14 ($\\chi^2_r$={row_nfw['chi2_med']/row_nfw['dof']:.2f})")

        row_efe = df[(df["Galaxy"] == gn) & (df["model"] == "EFE-free")].iloc[0]
        th_efe = np.array([row_efe[f"{p}_med"] for p in M.get_param_names(g, "EFE-free")])
        vm_efe, _ = M.predict_velocity(th_efe, g, "EFE-free", a0_fixed=row_efe["a0_fixed"])
        ax.plot(g.R0, vm_efe, color=COLORS["EFE-free"], lw=1.8, ls="-.", label=f"EFE-free (e={10**row_efe['log10_e_med']:.3f})")

        ax.set_title(f"{gn} (T={g.T}, Q={g.Q}, i={g.inc0_deg:.0f}°)")
        ax.set_xlabel("R [кпк]")
        ax.set_ylabel("V [км/с]")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=True, facecolor="white", framealpha=0.82, edgecolor="none", fontsize=7.2, loc="lower right")
    for ax in axes[len(gnames):]:
        ax.axis("off")
    fig.suptitle(title, y=1.01, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_03_rar(rdf: pd.DataFrame, ga: dict) -> None:
    sub = rdf[(rdf["model"] == "MOND-MLS") & (rdf["g_bar"] > 0) & (rdf["g_obs"] > 0)].copy()
    q33, q67 = np.percentile(sub["eN_tg_050"].values, [33.3, 66.7])
    iso = sub["eN_tg_050"] <= q33
    dense = sub["eN_tg_050"] >= q67
    a0_mls = ga["models"]["MOND-MLS"]["a0_med"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 7.6), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True)
    ax1.hexbin(np.log10(sub["g_bar"]), np.log10(sub["g_obs"]), gridsize=45, cmap="Greys", mincnt=1, bins="log", alpha=0.85)
    gb_line = np.logspace(-13.0, -8.3, 200)
    gp_line = gb_line * M.nu_mls(gb_line / a0_mls)
    ax1.plot(np.log10(gb_line), np.log10(gp_line), color=COLORS["MOND-MLS"], lw=2.2, label=f"MOND-MLS ($a_0$={a0_mls*1e10:.3f}×10⁻¹⁰ м/с²)")
    ax1.plot([-13, -8.3], [-13, -8.3], "k--", lw=1.1, alpha=0.7, label="1:1 (Ньютон, без ТМ)")
    ax1.set_ylabel(r"$\log_{10} g_{\mathrm{obs}}\ [\mathrm{м/с^2}]$")
    ax1.set_title("Радиальное соотношение ускорений (RAR) на 131 галактике SPARC (апост. медианы)")
    ax1.set_xlim(-12.7, -8.5)
    ax1.set_ylim(-12.2, -8.5)
    ax1.legend(frameon=False, loc="upper left")

    # Остатки в бинах по log10 g_bar: изолированные vs плотное окружение
    bins = np.linspace(-12.3, -8.8, 12)
    bc = 0.5 * (bins[:-1] + bins[1:])
    for mask, lbl, col in [(iso, "Изолированные (нижний терциль Tully15)", "#1f77b4"),
                           (dense, "Плотное окружение (верхний терциль)", "#d62728")]:
        meds, errs = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            vals = sub.loc[mask & (np.log10(sub["g_bar"]) >= lo) & (np.log10(sub["g_bar"]) < hi), "resid_logg"].dropna().values
            if len(vals) >= 8:
                meds.append(np.mean(vals))
                errs.append(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            else:
                meds.append(np.nan); errs.append(np.nan)
        ax2.errorbar(bc, meds, yerr=errs, fmt="o-", color=col, lw=1.6, ms=4.5, capsize=2.5, label=lbl)
    ax2.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.7)
    ax2.set_xlabel(r"$\log_{10} g_{\mathrm{bar}}\ [\mathrm{м/с^2}]$")
    ax2.set_ylabel(r"$\Delta \log_{10} g$")
    ax2.set_ylim(-0.22, 0.22)
    ax2.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_radial_acceleration_relation.png", bbox_inches="tight")
    plt.close(fig)


def plot_04_a0_universality(df: pd.DataFrame, analysis: dict, synth: dict, ga: dict) -> None:
    sub = df[df["model"] == "MOND-MLS-free-a0"].copy()
    hf = analysis["a0_universality"]["MOND-MLS-free-a0"]["hierarchical_fit"]
    a0_glob = ga["models"]["MOND-MLS"]["log10_a0_med"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

    # (a) Гистограмма log10(a0) vs [SYNTHETIC] universal a0
    ax = axes[0, 0]
    syn_a0 = np.array(synth["synthetic_universal_a0_recovery"]["per_gal_log10_a0"])
    bins = np.linspace(-10.8, -9.0, 28)
    ax.hist(sub["log10_a0_med"], bins=bins, density=True, alpha=0.65, color=COLORS["MOND-MLS"],
            edgecolor="white", label=f"SPARC реальные (std={hf['raw_std_dex']:.3f} dex)")
    ax.hist(syn_a0, bins=bins, density=True, alpha=0.45, color="#1f77b4",
            edgecolor="white", label=f"[SYNTHETIC] унив. $a_0$ (std={np.std(syn_a0, ddof=1):.3f} dex)")
    ax.axvline(a0_glob, color="k", ls="--", lw=1.4, label=f"Глоб. $a_0$: {a0_glob:.3f}")
    ax.set_xlabel(r"$\log_{10}(a_{0,j}\ [\mathrm{м/с^2}])$")
    ax.set_ylabel("Плотность")
    ax.set_ylim(0, 5.8)
    ax.set_title(rf"Разброс $a_0$ ($\sigma_{{\mathrm{{int}}}}={hf['sigma_int_med']:.3f}_{{-{hf['sigma_int_med']-hf['sigma_int_p16']:.3f}}}^{{+{hf['sigma_int_p84']-hf['sigma_int_med']:.3f}}}$ dex)")
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    # (b) log10(a0) vs SBeff (HSB vs LSB)
    ax = axes[0, 1]
    err = 0.5 * (sub["log10_a0_p84"] - sub["log10_a0_p16"])
    ax.errorbar(np.log10(sub["SBeff"]), sub["log10_a0_med"], yerr=err, fmt="o", ms=3.5, alpha=0.65, color="#444444", ecolor="#aaaaaa", lw=0.8)
    ax.axhline(a0_glob, color=COLORS["MOND-MLS"], ls="--", lw=1.4)
    c_sb = [c for c in analysis["a0_universality"]["MOND-MLS-free-a0"]["correlations"] if c["x"] == "log10_SBeff"][0]
    ax.set_xlabel(r"$\log_{10}(\Sigma_{\mathrm{eff}}\ [L_\odot/\mathrm{пк}^2])$")
    ax.set_ylabel(r"$\log_{10}(a_{0,j}\ [\mathrm{м/с^2}])$")
    ax.set_title(rf"Зависимость от $\Sigma_{{\mathrm{{eff}}}}$ ($\rho={c_sb['spearman_rho']:+.3f},\ p={c_sb['spearman_p']:.2g}$)")

    # (c) log10(a0) vs Hubble T
    ax = axes[1, 0]
    ax.errorbar(sub["T"], sub["log10_a0_med"], yerr=err, fmt="o", ms=3.5, alpha=0.65, color="#2ca02c", ecolor="#a6dba0", lw=0.8)
    ax.axhline(a0_glob, color=COLORS["MOND-MLS"], ls="--", lw=1.4)
    c_t = [c for c in analysis["a0_universality"]["MOND-MLS-free-a0"]["correlations"] if c["x"] == "Hubble_T"][0]
    ax.set_xlabel("Морфологический тип Хаббла T (0=S0 .. 11=BCD)")
    ax.set_ylabel(r"$\log_{10}(a_{0,j}\ [\mathrm{м/с^2}])$")
    ax.set_title(rf"Зависимость от морфологии ($\rho={c_t['spearman_rho']:+.3f},\ p={c_t['spearman_p']:.2g}$)")

    # (d) log10(a0) по методам расстояния f_D
    ax = axes[1, 1]
    labels_fd = {1: "Hubble\n(f=1)", 2: "TRGB\n(f=2)", 3: "Ceph\n(f=3)", 4: "UMa\n(f=4)", 5: "SN\n(f=5)"}
    fds = [f for f in [1, 2, 3, 4, 5] if (sub["f_D"] == f).sum() > 0]
    data_box = [sub.loc[sub["f_D"] == f, "log10_a0_med"].values for f in fds]
    ax.boxplot(data_box, tick_labels=[f"{labels_fd[f]}\n(n={len(d)})" for f, d in zip(fds, data_box)], showfliers=True)
    ax.axhline(a0_glob, color=COLORS["MOND-MLS"], ls="--", lw=1.4)
    kw_p = analysis["a0_universality"]["MOND-MLS-free-a0"]["fD_kruskal_p"]
    ax.set_ylabel(r"$\log_{10}(a_{0,j}\ [\mathrm{м/с^2}])$")
    ax.set_title(f"Разброс по методам расстояния (Kruskal p={kw_p:.3f})")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_a0_universality_test.png", bbox_inches="tight")
    plt.close(fig)


def plot_05_efe_and_residuals(df: pd.DataFrame, rdf: pd.DataFrame, analysis: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

    # (a) fitted e vs catalog e_env (Tully15)
    ax = axes[0, 0]
    efr = df[df["model"] == "EFE-free"].copy()
    simp = df[df["model"] == "MOND-Simp"].set_index("Galaxy")
    efr["dlnZ_vs_simp"] = efr["lnZ_IS"] - efr["Galaxy"].map(simp["lnZ_IS"])
    e_env = M.eN_to_e_simple(efr["eN_tg_050"].values)
    err_e = 0.5 * (efr["log10_e_p84"] - efr["log10_e_p16"])
    ax.errorbar(np.log10(np.maximum(e_env, 1e-6)), efr["log10_e_med"], yerr=err_e,
                fmt="o", ms=3.5, alpha=0.65, color=COLORS["EFE-free"], ecolor="#a6dba0", lw=0.8)
    ax.plot([-2.5, -1.5], [-2.5, -1.5], "k--", lw=1.1, alpha=0.6, label=r"$e_{\mathrm{fit}} = e_{\mathrm{env,Tully15}}$")
    c_e = [c for c in analysis["efe_analysis"]["correlations"] if c["x"] == "log10_eN_tg_050" and c["y"] == "log10_e_fit"][0]
    ax.set_xlabel(r"$\log_{10} e_{\mathrm{env}}$ (Tully 2015, барионный)")
    ax.set_ylabel(r"$\log_{10} e_{\mathrm{fit}}$ (MCMC, EFE-free)")
    ax.set_title(rf"Сравнение $e_{{\mathrm{{fit}}}}$ и окружения ($\rho={c_e['spearman_rho']:+.3f},\ p={c_e['spearman_p']:.2g}$)")
    ax.legend(frameon=False)

    # (b) Распределение ln B (EFE-free vs MOND-Simp)
    ax = axes[0, 1]
    dlnz = efr["dlnZ_vs_simp"].dropna().values
    ax.hist(np.clip(dlnz, -10, 40), bins=25, color=COLORS["EFE-env"], alpha=0.75, edgecolor="white")
    ax.axvline(0.0, color="k", ls="--", lw=1.2)
    ax.axvline(2.0, color="k", ls=":", lw=1.0, label=r"$\ln B = \pm 2$")
    ax.axvline(-2.0, color="k", ls=":", lw=1.0)
    ax.set_xlabel(r"$\ln B = \ln Z_{\mathrm{EFE\text{-}free}} - \ln Z_{\mathrm{MOND\text{-}Simp}}$ (clip [-10, 40])")
    ax.set_ylabel("Число галактик")
    ax.set_title(f"Поддержка EFE по галактикам (>2: {(dlnz>2).sum()}, <-2: {(dlnz<-2).sum()})")
    ax.legend(frameon=False)

    # (c) Остатки log10(g_obs/g_pred) по морфологическим бинам
    ax = axes[1, 0]
    t_bins = ["Early (T<=3)", "Mid (4<=T<=6)", "Late (T>=7)"]
    x = np.arange(len(t_bins))
    w = 0.25
    for idx, mn in enumerate(["NFW-DM14", "MOND-MLS", "EFE-env"]):
        vals = [analysis["residual_diagnostics"][mn]["bins"][b]["med_dlogg"] for b in t_bins]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=COLORS[mn], alpha=0.85, label=mn)
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Ранние\n(T≤3)", "Промеж.\n(4≤T≤6)", "Поздние\n(T≥7)"])
    ax.set_ylabel(r"Медиана $\Delta \log_{10} g$ [dex]")
    ax.set_title("Остатки по морфологическому типу")
    ax.legend(frameon=False)

    # (d) Остатки log10(g_obs/g_pred) по поверхностной яркости
    ax = axes[1, 1]
    sb_bins = ["LSB (SBeff<50)", "ISB (50<=SBeff<300)", "HSB (SBeff>=300)"]
    for idx, mn in enumerate(["NFW-DM14", "MOND-MLS", "EFE-env"]):
        vals = [analysis["residual_diagnostics"][mn]["bins"][b]["med_dlogg"] for b in sb_bins]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=COLORS[mn], alpha=0.85, label=mn)
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["LSB\n(<50)", "ISB\n(50–300)", "HSB\n(≥300)"])
    ax.set_ylabel(r"Медиана $\Delta \log_{10} g$ [dex]")
    ax.set_title(r"Остатки по поверхностной яркости $\Sigma_{\mathrm{eff}}$")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_efe_and_residuals.png", bbox_inches="tight")
    plt.close(fig)


def plot_06_model_comparison(sdf: pd.DataFrame, analysis: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    order = sdf["model"].tolist()
    y = np.arange(len(order))
    cols = [COLORS.get(m, "#7f7f7f") for m in order]

    # (a) chi2/dof (общий и медиана по галактикам)
    ax = axes[0]
    ax.barh(y, sdf["chi2_red_med"].values, color=cols, alpha=0.85, height=0.65)
    ax.axvline(1.0, color="k", ls="--", lw=1.0)
    ax.set_yticks(y); ax.set_yticklabels(order)
    ax.set_xlabel(r"Общий $\chi^2_{\mathrm{med}} / \mathrm{dof}$ (3,034 точки)")
    ax.set_title("Качество подгонки (без штрафа за $k$)")
    ax.invert_yaxis()

    # (b) dAIC и dBIC относительно MOND-MLS
    ax = axes[1]
    ax.barh(y - 0.16, sdf["dAIC_vs_MLS"].values, height=0.32, color="#1f77b4", alpha=0.85, label=r"$\Delta$AIC vs MLS")
    ax.barh(y + 0.16, sdf["dBIC_vs_MLS"].values, height=0.32, color="#d62728", alpha=0.8, label=r"$\Delta$BIC vs MLS")
    ax.axvline(0.0, color="k", ls="--", lw=1.0)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlabel(r"$\Delta$AIC / $\Delta$BIC (меньше = лучше)")
    ax.set_title("Информационные критерии (vs MOND-MLS)")
    ax.legend(frameon=False, loc="best")
    ax.invert_yaxis()

    # (c) Полный байесовский фактор ln Z_common - ln Z_MLS (с поправкой Оккама на глоб. параметры)
    ax = axes[2]
    lzc = analysis["lnZ_total_common_with_global_occam"]
    ref = lzc["MOND-MLS"]
    dlnz = [lzc[m] - ref for m in order]
    ax.barh(y, dlnz, color=cols, alpha=0.85, height=0.65)
    ax.axvline(0.0, color="k", ls="--", lw=1.0)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlabel(r"$\Delta \ln Z$ vs MOND-MLS (больше = лучше)")
    ax.set_title(f"Байесовский фактор ({analysis['common_valid_IS_galaxies']} общих гал.)")
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "06_model_comparison_metrics.png", bbox_inches="tight")
    plt.close(fig)


def plot_07_corners() -> None:
    targets = [
        ("NGC3198_NFW-DM14.npz", "07a_corner_NGC3198_NFW_DM14.png", "NGC 3198 — NFW-DM14 (MCMC emcee)"),
        ("NGC3198_EFE-free.npz", "07b_corner_NGC3198_EFE_free.png", "NGC 3198 — EFE-free (MCMC emcee)"),
        ("DDO154_MOND-MLS-free-a0.npz", "07c_corner_DDO154_MOND_free_a0.png", "DDO 154 — MOND-MLS (free a0, MCMC)"),
    ]
    label_map = {
        "ln_Yd": r"$\ln \Upsilon_d$",
        "ln_Yb": r"$\ln \Upsilon_b$",
        "delta_D": r"$D / D_0$",
        "inc_deg": r"$i\ [^\circ]$",
        "log10_M200": r"$\log_{10} M_{200}$",
        "log10_c200": r"$\log_{10} c_{200}$",
        "log10_a0": r"$\log_{10} a_0$",
        "log10_e": r"$\log_{10} e$",
    }
    for fname, out_name, title in targets:
        p = CHAINS_DIR / fname
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        pn = [label_map.get(str(x), str(x)) for x in z["param_names"]]
        s = z["samples"]
        fig = corner.corner(s, labels=pn, quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt=".3f")
        fig.suptitle(title, y=1.02, fontsize=12)
        fig.savefig(PLOTS_DIR / out_name, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ga = json.loads((RESULTS_DIR / "global_a0_fits.json").read_text(encoding="utf-8"))
    synth = json.loads((RESULTS_DIR / "synthetic_validation.json").read_text(encoding="utf-8"))
    analysis = json.loads((RESULTS_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(RESULTS_DIR / "mcmc_galaxy_fits.csv")
    rdf = pd.read_csv(RESULTS_DIR / "mcmc_point_residuals.csv")
    sdf = pd.read_csv(RESULTS_DIR / "model_comparison_summary.csv")
    gals_map = {g.name: g for g in M.load_sparc_sample()}

    plot_01_global_a0(ga)
    print("Saved 01_global_a0_posterior.png")

    showcase = ["NGC3198", "NGC2403", "DDO154", "UGC02885", "NGC5055", "NGC6195"]
    showcase = [g for g in showcase if g in gals_map]
    _plot_rc_grid(showcase, df, gals_map, PLOTS_DIR / "02_showcase_rotation_curves.png",
                  "Примеры кривых вращения SPARC: NFW-DM14, MOND-MLS, EFE-free", ncols=3)
    print("Saved 02_showcase_rotation_curves.png")

    worst_df = pd.read_csv(RESULTS_DIR / "mond_failures_by_bayes_factor.csv")
    failures = [g for g in worst_df["Galaxy"].head(6).tolist() if g in gals_map]
    _plot_rc_grid(failures, df, gals_map, PLOTS_DIR / "08_failure_cases_rotation_curves.png",
                  "Топ-6 галактик, где NFW-DM14 сильнее всего превосходит MOND-MLS (по Δln Z)", ncols=3)
    print("Saved 08_failure_cases_rotation_curves.png")

    plot_03_rar(rdf, ga)
    print("Saved 03_radial_acceleration_relation.png")

    plot_04_a0_universality(df, analysis, synth, ga)
    print("Saved 04_a0_universality_test.png")

    plot_05_efe_and_residuals(df, rdf, analysis)
    print("Saved 05_efe_and_residuals.png")

    plot_06_model_comparison(sdf, analysis)
    print("Saved 06_model_comparison_metrics.png")

    plot_07_corners()
    print("Saved corner plots")


if __name__ == "__main__":
    main()
