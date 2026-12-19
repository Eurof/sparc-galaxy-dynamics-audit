#!/usr/bin/env python3
"""Построение независимой каталожной оценки внешнего гравитационного поля (EFE)
и плотности окружения для 175 галактик SPARC на основе реальных открытых каталогов:
  - VizieR J/AJ/152/157 (координаты SPARC, Lelli et al. 2016)
  - VizieR J/ApJS/199/26 (2MRS, Huchra et al. 2012; 44,599 галактик с K_t и cz)
  - VizieR J/AJ/149/171 (группы галактик 2MASS, Tully 2015; 25,474 групп)

Ограничения (честно документируются в отчете):
  - Пекулярные скорости (~100-500 км/с) вносят ошибку ~1.5-7 Мпк в радиальные
    расстояния из закона Хаббла (H0 = 73 км/с/Мпк для согласованности с SPARC).
  - Каталог 2MRS ограничен по потоку (K_s <= 11.75 mag), поэтому слабые карликовые
    соседи, несвязанный газ/ICM и крупномасштабная структура за пределом z ~ 0.05
    не учитываются полностью (в отличие от полной реконструкции 2M++/CF3 в Chae+2021).
  - Вычисляется как барионная оценка g_{Ne,bar} (из L_K с Upsilon_K = 0.6 Msun/Lsun),
    так и полная динамическая прокси-оценка g_{env,dyn} (из Mlum Tully 2015) для
    ранжирования галактик на изолированные / промежуточные / плотное окружение.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.constants import G as G_CONST, M_sun
from astropy.coordinates import SkyCoord

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

H0_KM_S_MPC = 73.0
M_K_SUN = 3.28
UPSILON_K_BAR = 0.6  # Msun / Lsun (барионная оценка для Ks-диапазона, без темной материи)
A0_REF = 1.2e-10     # m/s^2, реперный масштаб для нормировки e_N = g_{Ne} / a0
G_MPC_MSUN = (G_CONST * M_sun / (u.Mpc ** 2)).to(u.m / u.s ** 2).value  # ускорение (m/s^2) от 1 Msun на 1 Mpc


def parse_vizier_tsv(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = None
    for i, l in enumerate(lines):
        if l.strip() and not l.startswith("#"):
            header_idx = i
            break
    cols = [c.strip() for c in lines[header_idx].split("\t")]
    rows = []
    for l in lines[header_idx + 3:]:
        if not l.strip():
            continue
        parts = [p.strip() for p in l.split("\t")]
        if len(parts) == len(cols):
            rows.append(parts)
    df = pd.DataFrame(rows, columns=cols)
    for c in cols:
        if c != "Name":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def radec_dist_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray, d_mpc: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([d_mpc * cd * np.cos(ra), d_mpc * cd * np.sin(ra), d_mpc * np.sin(dec)])


def main() -> None:
    sparc = pd.read_csv(DATA_DIR / "sparc_table1_parsed.csv")
    tmrs = parse_vizier_tsv(DATA_DIR / "2mrs.tsv").dropna(subset=["RAJ2000", "DEJ2000", "Ktmag", "cz"]).copy()
    tully_g = parse_vizier_tsv(DATA_DIR / "tully2015_groups.tsv").dropna(
        subset=["_RA.icrs", "_DE.icrs", "DM", "Mlum", "logLK"]
    ).copy()
    tully_m = parse_vizier_tsv(DATA_DIR / "tully2015_members.tsv").dropna(
        subset=["_RA.icrs", "_DE.icrs", "Nest"]
    ).copy()

    # Декартовы координаты SPARC
    sparc_xyz = radec_dist_to_xyz(sparc["_RAJ2000"].values, sparc["_DEJ2000"].values, sparc["D"].values)
    sparc_sky = SkyCoord(ra=sparc["_RAJ2000"].values * u.deg, dec=sparc["_DEJ2000"].values * u.deg)

    # 2MRS: только объекты с cz > 100 км/с (ближе — доминируют пекулярные скорости, и они есть в Tully2015/группах)
    tmrs = tmrs[tmrs["cz"] > 100.0].copy()
    tmrs["D_mpc"] = tmrs["cz"] / H0_KM_S_MPC
    tmrs = tmrs[tmrs["D_mpc"] <= 160.0].copy()  # SPARC простирается примерно до ~128 Мпк
    M_abs_K = tmrs["Ktmag"].values - 5.0 * np.log10(tmrs["D_mpc"].values) - 25.0
    tmrs["L_K"] = 10.0 ** (-0.4 * (M_abs_K - M_K_SUN))
    tmrs["M_bar"] = UPSILON_K_BAR * tmrs["L_K"]
    tmrs_xyz = radec_dist_to_xyz(tmrs["RAJ2000"].values, tmrs["DEJ2000"].values, tmrs["D_mpc"].values)
    tmrs_ra = tmrs["RAJ2000"].values
    tmrs_dec = tmrs["DEJ2000"].values
    tmrs_d = tmrs["D_mpc"].values
    tmrs_mbar = tmrs["M_bar"].values

    # Tully 2015 группы: расстояние из модуля расстояния DM (Mpc = 10^((DM-25)/5))
    tully_g["D_mpc"] = 10.0 ** ((tully_g["DM"].values - 25.0) / 5.0)
    tully_g = tully_g[tully_g["D_mpc"] <= 160.0].copy()
    tully_g["M_bar"] = UPSILON_K_BAR * (10.0 ** tully_g["logLK"].values)
    tg_xyz = radec_dist_to_xyz(tully_g["_RA.icrs"].values, tully_g["_DE.icrs"].values, tully_g["D_mpc"].values)
    tg_mbar = tully_g["M_bar"].values
    tg_mlum = tully_g["Mlum"].values
    tg_nmb = tully_g["Nmb"].values
    tg_nest = tully_g["Nest"].values
    tg_d = tully_g["D_mpc"].values
    tg_sky = SkyCoord(ra=tully_g["_RA.icrs"].values * u.deg, dec=tully_g["_DE.icrs"].values * u.deg)

    # Привязка каждой галактики SPARC к возможному членству в группе Tully 2015 (по координатам и расстоянию)
    tm_sky = SkyCoord(ra=tully_m["_RA.icrs"].values * u.deg, dec=tully_m["_DE.icrs"].values * u.deg)
    idx_m, sep_m, _ = sparc_sky.match_to_catalog_sky(tm_sky)
    nest_lookup = tully_g.set_index("Nest")[["Nmb", "D_mpc", "Mlum", "M_bar", "sigP", "R2t"]].to_dict("index")

    out_rows = []
    # Массивное тело типа Девы (Virgo, Nest=100002) и др. автоматически входят в tully_g!
    # Вычислим также гравитационное поле с двумя сглаживаниями eps = 0.2 Мпк и 0.5 Мпк
    for i, row in sparc.iterrows():
        r0 = sparc_xyz[i]
        d0 = row["D"]
        sc0 = sparc_sky[i]

        # Определим, входит ли галактика в группу Tully 2015 (sep < 2 arcmin и |D_group - D_sparc| < max(3 Mpc, 0.3*D))
        matched_nest = -1
        host_nmb = 1
        host_mlum = np.nan
        host_r2t = np.nan
        host_sep_mpc = np.nan
        if sep_m[i].arcmin < 2.0:
            cand_nest = int(tully_m.iloc[idx_m[i]]["Nest"])
            if cand_nest in nest_lookup:
                ginfo = nest_lookup[cand_nest]
                if abs(ginfo["D_mpc"] - d0) < max(3.5, 0.35 * d0):
                    matched_nest = cand_nest
                    host_nmb = int(ginfo["Nmb"])
                    host_mlum = float(ginfo["Mlum"])
                    host_r2t = float(ginfo["R2t"]) if np.isfinite(ginfo["R2t"]) else np.nan

        # 1) Внешнее поле из Tully 2015 групп (векторное и скалярное, исключаем всю собственную группу
        #    при совпадении matched_nest независимо от Nmb, чтобы не вносить самополе/смещение центра
        #    группы — например, у UGC08286 и UGC07399; внутригрупповой вклад спутников не моделируется).
        dr_tg = tg_xyz - r0[None, :]
        dist2_tg = np.sum(dr_tg ** 2, axis=1)
        dist_tg = np.sqrt(dist2_tg)
        # Исключаем собственную группу целиком (matched_nest >= 0) и объекты ближе 0.05 Мпк
        mask_tg = (dist_tg > 0.05) & ((matched_nest < 0) | (tg_nest != matched_nest))
        if matched_nest in nest_lookup:
            sel = np.where(tg_nest == matched_nest)[0]
            if len(sel):
                host_sep_mpc = float(dist_tg[sel[0]])

        # Векторное суммирование барионного поля (eps = 0.25 и 0.50 Mpc для проверки устойчивости)
        def vec_field(dr, dist2, mass, eps):
            inv_r3 = (dist2 + eps ** 2) ** (-1.5)
            gvec = G_MPC_MSUN * np.sum((mass * inv_r3)[:, None] * dr, axis=0)
            return float(np.linalg.norm(gvec))

        g_tg_bar_vec_025 = vec_field(dr_tg[mask_tg], dist2_tg[mask_tg], tg_mbar[mask_tg], 0.25)
        g_tg_bar_vec_050 = vec_field(dr_tg[mask_tg], dist2_tg[mask_tg], tg_mbar[mask_tg], 0.50)
        g_tg_dyn_vec_050 = vec_field(dr_tg[mask_tg], dist2_tg[mask_tg], tg_mlum[mask_tg], 0.50)
        # Максимальный вклад одного соседа/группы (показывает, доминирует ли один массивный сосед)
        g_tg_bar_max = float(np.max(G_MPC_MSUN * tg_mbar[mask_tg] / (dist2_tg[mask_tg] + 0.25 ** 2)))
        g_tg_dyn_max = float(np.max(G_MPC_MSUN * tg_mlum[mask_tg] / (dist2_tg[mask_tg] + 0.25 ** 2)))
        # Скалярная сумма (верхняя граница без векторной компенсации)
        g_tg_bar_sum_050 = float(np.sum(G_MPC_MSUN * tg_mbar[mask_tg] / (dist2_tg[mask_tg] + 0.50 ** 2)))

        # Количество групп-соседей и богатых групп в 3D сфере 5 Мпк и в проекции 1 Мпк (|dD| < 5 Мпк)
        n_groups_5mpc = int(np.sum(mask_tg & (dist_tg <= 5.0)))
        ang_deg_tg = sc0.separation(tg_sky).deg
        r_proj_tg = d0 * np.deg2rad(ang_deg_tg)
        n_rich_proj = int(np.sum(mask_tg & (r_proj_tg <= 2.0) & (np.abs(tg_d - d0) <= 6.0) & (tg_nmb >= 5)))

        # Расстояние до ближайшей массивной группы (Mlum > 1e13 Msun)
        massive_mask = mask_tg & (tg_mlum >= 1e13)
        d_nearest_massive = float(np.min(dist_tg[massive_mask])) if massive_mask.any() else np.nan

        # 2) Внешнее поле из 2MRS (барионная масса по Ktmag; исключаем саму галактику: sep < 2 arcmin ИЛИ dist < 0.05 Mpc)
        dr_2m = tmrs_xyz - r0[None, :]
        dist2_2m = np.sum(dr_2m ** 2, axis=1)
        dist_2m = np.sqrt(dist2_2m)
        # Простая быстрая угловая отсечка (для близких по 3D точек)
        cos_ang = np.clip(
            np.sin(np.deg2rad(row["_DEJ2000"])) * np.sin(np.deg2rad(tmrs_dec))
            + np.cos(np.deg2rad(row["_DEJ2000"])) * np.cos(np.deg2rad(tmrs_dec))
            * np.cos(np.deg2rad(tmrs_ra - row["_RAJ2000"])),
            -1.0, 1.0,
        )
        ang_arcmin = np.rad2deg(np.arccos(cos_ang)) * 60.0
        mask_2m = ~((ang_arcmin < 2.0) & (np.abs(tmrs_d - d0) < max(3.5, 0.35 * d0))) & (dist_2m > 0.05)

        g_2m_bar_vec_025 = vec_field(dr_2m[mask_2m], dist2_2m[mask_2m], tmrs_mbar[mask_2m], 0.25)
        g_2m_bar_vec_050 = vec_field(dr_2m[mask_2m], dist2_2m[mask_2m], tmrs_mbar[mask_2m], 0.50)
        g_2m_bar_max = float(np.max(G_MPC_MSUN * tmrs_mbar[mask_2m] / (dist2_2m[mask_2m] + 0.25 ** 2)))

        # Проекционная плотность в цилиндре r_proj < 1.5 Mpc, |dD| < 5 Mpc (2MRS)
        r_proj_2m = d0 * np.deg2rad(ang_arcmin / 60.0)
        n_2m_cyl = int(np.sum(mask_2m & (r_proj_2m <= 1.5) & (np.abs(tmrs_d - d0) <= 5.0)))

        # Комбинированная барионная оценка внешнего ньютоновского поля (Tully 2015 groups vector sum, т.к. DM точнее cz!)
        # и перевод в e_N = g_{Ne} / a0, а также e_MOND через Simple mu(e) = e/(1+e) -> e*mu(e)=e_N
        eN_tg_025 = g_tg_bar_vec_025 / A0_REF
        eN_tg_050 = g_tg_bar_vec_050 / A0_REF
        eN_2m_050 = g_2m_bar_vec_050 / A0_REF
        eN_tg_max = g_tg_bar_max / A0_REF
        # Динамическая прокси-оценка (Mlum — включает темную материю, используется как индекс плотности окружения / верхняя граница)
        e_dyn_tg_050 = g_tg_dyn_vec_050 / A0_REF
        e_dyn_tg_max = g_tg_dyn_max / A0_REF

        # Добавим классификацию окружения для UMa (f_D==4) и Tully2015
        is_uma = bool(row["f_D"] == 4)

        out_rows.append({
            "Galaxy": row["Galaxy"],
            "Tully_Nest": matched_nest,
            "host_Nmb": host_nmb,
            "host_log10_Mlum": np.log10(host_mlum) if np.isfinite(host_mlum) and host_mlum > 0 else np.nan,
            "host_R2t_Mpc": host_r2t,
            "host_sep_Mpc": host_sep_mpc,
            "is_UMa": is_uma,
            "g_tg_bar_vec_025": g_tg_bar_vec_025,
            "g_tg_bar_vec_050": g_tg_bar_vec_050,
            "g_tg_bar_sum_050": g_tg_bar_sum_050,
            "g_tg_bar_max": g_tg_bar_max,
            "g_tg_dyn_vec_050": g_tg_dyn_vec_050,
            "g_tg_dyn_max": g_tg_dyn_max,
            "g_2m_bar_vec_025": g_2m_bar_vec_025,
            "g_2m_bar_vec_050": g_2m_bar_vec_050,
            "g_2m_bar_max": g_2m_bar_max,
            "eN_tg_025": eN_tg_025,
            "eN_tg_050": eN_tg_050,
            "eN_2m_050": eN_2m_050,
            "eN_tg_max": eN_tg_max,
            "e_dyn_tg_050": e_dyn_tg_050,
            "e_dyn_tg_max": e_dyn_tg_max,
            "n_groups_5Mpc": n_groups_5mpc,
            "n_rich_proj": n_rich_proj,
            "n_2m_cyl": n_2m_cyl,
            "d_nearest_massive_Mpc": d_nearest_massive,
        })

    env_df = pd.DataFrame(out_rows)
    # Сохраним сводную таблицу
    env_df.to_csv(DATA_DIR / "sparc_environment.csv", index=False)

    print(f"Saved data/sparc_environment.csv for {len(env_df)} galaxies.")
    print(f"Matched to Tully2015 groups: {(env_df['Tully_Nest'] > 0).sum()} "
          f"(with Nmb>=2: {(env_df['host_Nmb'] >= 2).sum()}, Nmb>=5: {(env_df['host_Nmb'] >= 5).sum()})")
    print(f"UMa cluster (f_D=4): {env_df['is_UMa'].sum()}")
    for col in ["eN_tg_025", "eN_tg_050", "eN_2m_050", "eN_tg_max", "e_dyn_tg_050", "e_dyn_tg_max"]:
        v = env_df[col].values
        q = np.percentile(v, [5, 25, 50, 75, 95])
        print(f"  {col:14s}: p5={q[0]:.4f}, p25={q[1]:.4f}, med={q[2]:.4f}, p75={q[3]:.4f}, p95={q[4]:.4f}")
    # Проверка корреляции между Tully2015 и 2MRS оценками внешнего поля
    from scipy.stats import spearmanr
    rho, p = spearmanr(env_df["eN_tg_050"], env_df["eN_2m_050"])
    print(f"Spearman(eN_tg_050, eN_2m_050) = {rho:.3f} (p={p:.2e})")
    rho2, p2 = spearmanr(env_df["eN_tg_050"], env_df["e_dyn_tg_050"])
    print(f"Spearman(eN_tg_050, e_dyn_tg_050) = {rho2:.3f} (p={p2:.2e})")


if __name__ == "__main__":
    main()
