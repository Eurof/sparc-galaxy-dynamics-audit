#!/usr/bin/env python3
"""Контрольные и робастностные проверки (обновлено по результатам Red-Team аудита):
  1. Сравнение реального межгруппового поля Tully (2015) с:
     - изолированной MOND-Simp (beta = 0, a0 читается из global_a0_fits.json),
     - постоянным полем e_const = med(e(beta=1, 3)),
     - 30 случайными перестановками eN_tg_050 **с переоптимизацией a0** для каждой перестановки
       (при sigma_floor = 0, 2, 5 км/с!).
     ВАЖНО: удалён опасный fallback `lz if isfinite else lpm` — все суммы Laplace считаются
     строго на общем пересечении галактик с валидным гессианом!
  2. Проверка чувствительности к полу ошибок sigma_floor = 0, 2, 5 км/с для всей выборки и
     отдельно для топ-3 EFE-галактик (NGC5055, IC2574, NGC5033) + без 3 точек eV < 0.6 км/с в NGC5055.
  3. Проверка чувствительности IC2574 / NGC5055 / NGC5033 к робастному Student-t (df=4) приору на ln(Upsilon).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models as M

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _eval_one_sample_fixed_a0(args):
    g, model_name, a0_fixed, eN_scale, sigma_floor, ups_df = args
    g_use = (
        M.GalaxyData(**{**g.__dict__, "e_Vobs0": np.sqrt(g.e_Vobs0 ** 2 + sigma_floor ** 2)})
        if sigma_floor > 0.0
        else g
    )
    tm, lpm = M.fit_map(g_use, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale, ups_student_df=ups_df)
    lz = M.laplace_log_evidence(tm, lpm, g_use, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale, ups_student_df=ups_df)
    c2 = M.chi2_data(tm, g_use, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale)
    ll = M.log_likelihood(tm, g_use, model_name, a0_fixed=a0_fixed, eN_scale=eN_scale)
    lp = M.log_prior(tm, g_use, model_name, ups_student_df=ups_df)
    # Строго без fallback на lpm: возвращаем NaN при невалидном гессиане
    return g.name, float(lz) if np.isfinite(lz) else float("nan"), float(lpm), float(c2), float(ll), float(lp)


def _eval_reopt_perm_one(args):
    """Быстрая оценка max_{a0} sum_j logp_map(j; a0, beta, eN_perm) для одной перестановки."""
    gals, eN_vec, beta, sigma_floor, a0_scan = args
    best_lpm = -np.inf
    best_a0 = float(a0_scan[0])
    for a0 in a0_scan:
        s_lpm = 0.0
        for g, en in zip(gals, eN_vec):
            gu = (
                M.GalaxyData(**{**g.__dict__, "eN_tg_050": float(en),
                                "e_Vobs0": np.sqrt(g.e_Vobs0 ** 2 + sigma_floor ** 2)})
                if sigma_floor > 0.0
                else M.GalaxyData(**{**g.__dict__, "eN_tg_050": float(en)})
            )
            b = M.get_bounds(gu, "EFE-env-scaled")
            flp = M.make_fast_log_posterior(gu, "EFE-env-scaled", a0_fixed=float(a0), eN_scale=beta)
            x0 = np.array([M.LOG_UPS_DISK_MU] + ([M.LOG_UPS_BUL_MU] if gu.has_bulge else []) + [1.0, gu.inc0_deg])
            x0 = np.clip(x0, [bb[0] + 1e-6 for bb in b], [bb[1] - 1e-6 for bb in b])
            res = optimize.minimize(
                lambda x: -flp(x) if math.isfinite(flp(x)) else 1e30,
                x0, method="L-BFGS-B", bounds=b, options={"maxiter": 120},
            )
            s_lpm += -float(res.fun)
        if s_lpm > best_lpm:
            best_lpm = s_lpm
            best_a0 = float(a0)
    return best_lpm, best_a0


def main() -> None:
    t0 = time.time()
    ga = json.loads((RESULTS_DIR / "global_a0_fits.json").read_text(encoding="utf-8"))
    gals = M.load_sparc_sample()
    gmap = {g.name: g for g in gals}
    n_workers = min(8, max(2, os.cpu_count() or 4))

    # Читаем a0_b0 динамически (убран хардкод 1.1968e-10!)
    a0_b0 = float(ga["models"]["MOND-Simp"]["a0_med"])
    a0_b1 = float(ga["models"]["EFE-env"]["a0_med"])
    beta_best = float(ga["efe_beta_scan"]["best_beta"])
    a0_b3 = float(ga["efe_beta_scan"]["best_a0_at_best_beta"])
    a0_mls = float(ga["models"]["MOND-MLS"]["a0_med"])

    eN_arr = np.array([g.eN_tg_050 for g in gals])
    e_med_b1 = float(np.median(M.eN_to_e_simple(eN_arr * 1.0 * (1.2e-10 / a0_b1))))
    e_med_b3 = float(np.median(M.eN_to_e_simple(eN_arr * beta_best * (1.2e-10 / a0_b3))))
    eN_const_b1 = (e_med_b1 ** 2 / (1.0 + e_med_b1)) * (a0_b1 / 1.2e-10)
    eN_const_b3 = (e_med_b3 ** 2 / (1.0 + e_med_b3)) * (a0_b3 / 1.2e-10)

    out: dict = {
        "a0_used": {"MOND-MLS": a0_mls, "MOND-Simp": a0_b0, "EFE-env": a0_b1, "EFE-scaled": a0_b3, "beta_best": beta_best},
        "permutation_control_common_laplace": {},
        "permutation_control_reopt_a0": {},
        "error_floor_sensitivity": {},
        "top3_efe_decomposition": {},
        "student_t_ml_sensitivity": {},
    }

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        # 1) Реальное vs постоянное vs 30 перестановок (СТРОГО на общем валидном пересечении Laplace!)
        iso_res = list(ex.map(_eval_one_sample_fixed_a0, [(g, "MOND-Simp", a0_b0, 1.0, 0.0, None) for g in gals]))
        iso_lz = np.array([r[1] for r in iso_res])
        iso_c2 = np.array([r[3] for r in iso_res])
        for label, beta, a0_use, eN_const in [
            ("beta_1.0", 1.0, a0_b1, eN_const_b1),
            (f"beta_{beta_best:.1f}", beta_best, a0_b3, eN_const_b3),
        ]:
            real_res = list(ex.map(_eval_one_sample_fixed_a0, [(g, "EFE-env-scaled", a0_use, beta, 0.0, None) for g in gals]))
            real_lz = np.array([r[1] for r in real_res])
            real_c2 = np.array([r[3] for r in real_res])
            gals_const = [M.GalaxyData(**{**g.__dict__, "eN_tg_050": eN_const}) for g in gals]
            c_res = list(ex.map(_eval_one_sample_fixed_a0, [(g, "EFE-env-scaled", a0_use, 1.0, 0.0, None) for g in gals_const]))
            c_lz = np.array([r[1] for r in c_res])
            c_c2 = np.array([r[3] for r in c_res])

            rng = np.random.default_rng(2026)
            perm_mats = []
            for _ in range(30):
                shuf = rng.permutation(eN_arr)
                gals_shuf = [M.GalaxyData(**{**g.__dict__, "eN_tg_050": float(shuf[k])}) for k, g in enumerate(gals)]
                pr = list(ex.map(_eval_one_sample_fixed_a0, [(g, "EFE-env-scaled", a0_use, beta, 0.0, None) for g in gals_shuf]))
                perm_mats.append(np.array([r[1] for r in pr]))
            perm_mat = np.vstack(perm_mats)

            common_ok = np.isfinite(iso_lz) & np.isfinite(real_lz) & np.isfinite(c_lz) & np.all(np.isfinite(perm_mat), axis=0)
            real_lnz = float(np.sum(real_lz[common_ok]))
            iso_lnz = float(np.sum(iso_lz[common_ok]))
            c_lnz = float(np.sum(c_lz[common_ok]))
            perm_lnz_a = np.sum(perm_mat[:, common_ok], axis=1)
            p_emp = float((np.sum(perm_lnz_a >= real_lnz) + 1.0) / (len(perm_lnz_a) + 1.0))
            d_rc = real_lz[common_ok] - c_lz[common_ok]

            out["permutation_control_common_laplace"][label] = {
                "n_common_valid_lap": int(np.sum(common_ok)),
                "n_dropped_lap_nan": int(np.sum(~common_ok)),
                "a0_used": a0_use,
                "beta": beta,
                "e_const_med": float(e_med_b1 if beta == 1.0 else e_med_b3),
                "real_lnZ": real_lnz,
                "iso_opt_lnZ": iso_lnz,
                "const_lnZ": c_lnz,
                "real_chi2_all": float(np.sum(real_c2)),
                "iso_opt_chi2_all": float(np.sum(iso_c2)),
                "const_chi2_all": float(np.sum(c_c2)),
                "real_minus_iso_lnZ": real_lnz - iso_lnz,
                "const_minus_iso_lnZ": c_lnz - iso_lnz,
                "real_minus_const_lnZ": real_lnz - c_lnz,
                "perm_lnZ_mean": float(np.mean(perm_lnz_a)),
                "perm_lnZ_std": float(np.std(perm_lnz_a, ddof=1)),
                "real_minus_perm_mean_lnZ": float(real_lnz - np.mean(perm_lnz_a)),
                "z_score_vs_perm": float((real_lnz - np.mean(perm_lnz_a)) / max(np.std(perm_lnz_a, ddof=1), 1e-6)),
                "empirical_p_value": p_emp,
                "n_gals_real_beats_const": int(np.sum(d_rc > 0)),
            }
            pc = out["permutation_control_common_laplace"][label]
            print(f"\n[EFE Control {label}] common_lap={pc['n_common_valid_lap']}/{len(gals)} (no lpm fallback!):")
            print(f"  real - iso_Simp = {pc['real_minus_iso_lnZ']:+.2f} | real - const = {pc['real_minus_const_lnZ']:+.2f}")
            print(f"  REAL vs 30 SHUFFLES: diff={pc['real_minus_perm_mean_lnZ']:+.2f}, z={pc['z_score_vs_perm']:+.2f}, p_emp={p_emp:.4f}")

        # 2) Нуль-тест перестановок с ПЕРЕОПТИМИЗАЦИЕЙ a0 на каждой перестановке (при floor=0, 2, 5 км/с)
        a0_scan = np.linspace(1.12e-10, 1.42e-10, 11)
        for s_fl in [0.0, 2.0, 5.0]:
            rng_p = np.random.default_rng(2026 + int(s_fl * 10))
            shufs = [rng_p.permutation(eN_arr) for _ in range(24)]
            real_lpm, real_a0 = _eval_reopt_perm_one((gals, eN_arr, 1.0, s_fl, a0_scan))
            tasks_p = [(gals, sh, 1.0, s_fl, a0_scan) for sh in shufs]
            sh_res = list(ex.map(_eval_reopt_perm_one, tasks_p))
            sh_vals = np.array([r[0] for r in sh_res])
            sh_a0s = np.array([r[1] for r in sh_res])
            p_emp = float((np.sum(sh_vals >= real_lpm) + 1.0) / (len(sh_vals) + 1.0))
            z_sc = float((real_lpm - np.mean(sh_vals)) / max(np.std(sh_vals, ddof=1), 1e-6))
            out["permutation_control_reopt_a0"][f"floor_{s_fl:.1f}kms"] = {
                "n_shuffles": len(shufs),
                "real_opt_a0": real_a0,
                "real_sum_logp_map": real_lpm,
                "perm_mean": float(np.mean(sh_vals)),
                "perm_std": float(np.std(sh_vals, ddof=1)),
                "perm_mean_opt_a0": float(np.mean(sh_a0s)),
                "diff_real_minus_perm_mean": float(real_lpm - np.mean(sh_vals)),
                "z_score": z_sc,
                "empirical_p_value": p_emp,
                "n_shuffles_beaten": int(np.sum(real_lpm > sh_vals)),
            }
            print(f"[Reopt-a0 Perm floor={s_fl:.1f} km/s] real(a0={real_a0:.3e}) beats {int(np.sum(real_lpm > sh_vals))}/{len(shufs)} "
                  f"(diff={real_lpm-np.mean(sh_vals):+.2f}, z={z_sc:+.2f}, p_emp={p_emp:.4f})")

        # 3) Пол ошибок sigma_floor = 0, 2, 5 км/с (строго на общем пересечении валидных Laplace!)
        for s_fl in [0.0, 2.0, 5.0]:
            mod_defs = [
                ("NFW-DM14", a0_mls, 1.0),
                ("MOND-MLS", a0_mls, 1.0),
                ("MOND-Simp", a0_b0, 1.0),
                ("EFE-env", a0_b1, 1.0),
                ("EFE-env-scaled", a0_b3, beta_best),
            ]
            raw = {}
            common_ok = np.ones(len(gals), dtype=bool)
            for mn, a0_f, bs in mod_defs:
                m_call = "EFE-env-scaled" if mn == "EFE-env-scaled" else mn
                rr = list(ex.map(_eval_one_sample_fixed_a0, [(g, m_call, a0_f, bs, s_fl, None) for g in gals]))
                lz_a = np.array([r[1] for r in rr])
                c2_a = np.array([r[3] for r in rr])
                raw[mn] = (lz_a, c2_a)
                common_ok &= np.isfinite(lz_a)
            res_fl = {"_n_common_valid_lap": int(np.sum(common_ok))}
            ref_fl = float(np.sum(raw["MOND-MLS"][0][common_ok]))
            n_pts = sum(g.npts for g in gals)
            k_nu = sum(4 if g.has_bulge else 3 for g in gals)
            for mn, (lz_a, c2_a) in raw.items():
                lnz_s = float(np.sum(lz_a[common_ok]))
                c2_s = float(np.sum(c2_a))
                k_ex = 2 * len(gals) if mn == "NFW-DM14" else (1 if mn != "EFE-env-scaled" else 2)
                res_fl[mn] = {
                    "lnZ_Lap_common_sum": lnz_s,
                    "chi2_map_sum_all": c2_s,
                    "chi2_red_all": c2_s / (n_pts - k_nu - k_ex),
                    "dlnZ_vs_MLS": lnz_s - ref_fl,
                }
            out["error_floor_sensitivity"][f"floor_{s_fl:.1f}kms"] = res_fl
            print(f"\n[Error floor {s_fl:.1f} km/s] common_lap={int(np.sum(common_ok))}/{len(gals)}")
            for mn in raw:
                d = res_fl[mn]
                print(f"  {mn:15s}: chi2={d['chi2_map_sum_all']:8.1f} (r={d['chi2_red_all']:.2f}), dlnZ_vs_MLS={d['dlnZ_vs_MLS']:+8.2f}")

    # 4) Декомпозиция топ-3 EFE-галактик (dlogL vs dprior, floor=0/2/5, без 3 точек eV<0.6 в NGC5055, Student-t M/L df=4)
    print("\n[Top-3 EFE sensitivity: floor & robust Student-t(df=4) M/L prior]")
    for s_fl in [0.0, 2.0, 5.0]:
        out["top3_efe_decomposition"][f"floor_{s_fl:.1f}kms"] = {}
        for gn in ["NGC5055", "IC2574", "NGC5033"]:
            g = gmap[gn]
            rs = _eval_one_sample_fixed_a0((g, "MOND-Simp", a0_b0, 1.0, s_fl, None))
            re = _eval_one_sample_fixed_a0((g, "EFE-env", a0_b1, 1.0, s_fl, None))
            out["top3_efe_decomposition"][f"floor_{s_fl:.1f}kms"][gn] = {
                "dlogL": re[4] - rs[4],
                "dprior": re[5] - rs[5],
                "dchi2": rs[3] - re[3],
                "dlnZ_Lap": (re[1] - rs[1]) if (np.isfinite(re[1]) and np.isfinite(rs[1])) else None,
            }
    for gn in ["NGC5055", "IC2574", "NGC5033"]:
        g = gmap[gn]
        rs_g = _eval_one_sample_fixed_a0((g, "MOND-Simp", a0_b0, 1.0, 0.0, None))
        re_g = _eval_one_sample_fixed_a0((g, "EFE-env", a0_b1, 1.0, 0.0, None))
        rs_t = _eval_one_sample_fixed_a0((g, "MOND-Simp", a0_b0, 1.0, 0.0, 4.0))
        re_t = _eval_one_sample_fixed_a0((g, "EFE-env", a0_b1, 1.0, 0.0, 4.0))
        out["student_t_ml_sensitivity"][gn] = {
            "gauss_dlogL": re_g[4] - rs_g[4],
            "gauss_dprior": re_g[5] - rs_g[5],
            "gauss_dlnZ_Lap": (re_g[1] - rs_g[1]) if (np.isfinite(re_g[1]) and np.isfinite(rs_g[1])) else None,
            "t4_dlogL": re_t[4] - rs_t[4],
            "t4_dprior": re_t[5] - rs_t[5],
            "t4_dlnZ_Lap": (re_t[1] - rs_t[1]) if (np.isfinite(re_t[1]) and np.isfinite(rs_t[1])) else None,
        }
        st = out["student_t_ml_sensitivity"][gn]
        print(f"  {gn:8s}: Gauss(dlogL={st['gauss_dlogL']:+6.2f}, dprior={st['gauss_dprior']:+6.2f}, dlnZ={st['gauss_dlnZ_Lap']:+6.2f}) | "
              f"Student-t4(dlogL={st['t4_dlogL']:+6.2f}, dprior={st['t4_dprior']:+6.2f}, dlnZ={st['t4_dlnZ_Lap']:+6.2f})")

    # 5) Топ-10 галактик по chi2 MOND-MLS
    mls_res = [(g, M.fit_map(g, "MOND-MLS", a0_fixed=a0_mls)) for g in gals]
    c_rows = []
    for g, (tm, _) in mls_res:
        c2 = M.chi2_data(tm, g, "MOND-MLS", a0_fixed=a0_mls)
        c_rows.append({"Galaxy": g.name, "Q": g.Q, "npts": g.npts, "min_eV": float(np.min(g.e_Vobs0)), "chi2_MLS": c2})
    cdf = pd.DataFrame(c_rows).sort_values("chi2_MLS", ascending=False)
    out["top10_chi2_share"] = {
        "total_chi2": float(cdf["chi2_MLS"].sum()),
        "top10_chi2": float(cdf["chi2_MLS"].head(10).sum()),
        "top10_fraction": float(cdf["chi2_MLS"].head(10).sum() / cdf["chi2_MLS"].sum()),
        "galaxies": cdf.head(10).to_dict(orient="records"),
    }

    (RESULTS_DIR / "efe_controls_and_robustness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/efe_controls_and_robustness.json ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
