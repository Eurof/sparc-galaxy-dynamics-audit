#!/usr/bin/env python3
"""Проверка целостности и согласованности загруженных реальных каталогов SPARC,
а также первичный анализ выборки и построение независимого каталога оценок
внешнего ньютоновского поля e_N из 2MRS и Tully (2015).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ROTMOD_DIR = DATA_DIR / "rotmod"


def parse_sparc_table1(path: Path) -> pd.DataFrame:
    """Фиксированно-ширинный парсер SPARC_Lelli2016c.mrt согласно byte-by-byte описанию."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Данные начинаются после последней разделительной строки '---' перед записями (CamB)
    start = 0
    for idx, line in enumerate(lines):
        if line.strip().startswith("CamB "):
            start = idx
            break
    rows = []
    for line in lines[start:]:
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 19:
            raise ValueError(f"Expected 19 columns in SPARC Table1, got {len(parts)}: {line!r}")
        rows.append({
            "Galaxy": parts[0],
            "T": int(parts[1]),
            "D": float(parts[2]),
            "e_D": float(parts[3]),
            "f_D": int(parts[4]),
            "Inc": float(parts[5]),
            "e_Inc": float(parts[6]),
            "L36": float(parts[7]),
            "e_L36": float(parts[8]),
            "Reff": float(parts[9]),
            "SBeff": float(parts[10]),
            "Rdisk": float(parts[11]),
            "SBdisk": float(parts[12]),
            "MHI": float(parts[13]),
            "RHI": float(parts[14]),
            "Vflat": float(parts[15]),
            "e_Vflat": float(parts[16]),
            "Q": int(parts[17]),
            "Ref": parts[18],
        })
    return pd.DataFrame(rows)


def parse_mass_models(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = 0
    for idx, line in enumerate(lines):
        if line.strip().startswith("CamB "):
            start = idx
            break
    rows = []
    for line in lines[start:]:
        if not line.strip():
            continue
        rows.append({
            "Galaxy": line[0:11].strip(),
            "D": float(line[12:18].strip()),
            "R": float(line[19:25].strip()),
            "Vobs": float(line[26:32].strip()),
            "e_Vobs": float(line[33:38].strip()),
            "Vgas": float(line[39:45].strip()),
            "Vdisk": float(line[46:52].strip()),
            "Vbul": float(line[53:59].strip()),
            "SBdisk": float(line[60:67].strip()),
            "SBbul": float(line[68:76].strip()),
        })
    return pd.DataFrame(rows)


def parse_rotmod_file(path: Path) -> tuple[float, pd.DataFrame]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    dist = np.nan
    rows = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            if "Distance" in s:
                parts = s.split("=")
                if len(parts) > 1:
                    dist = float(parts[1].strip().split()[0])
            continue
        vals = s.split()
        rows.append([float(x) for x in vals[:8]])
    df = pd.DataFrame(rows, columns=["R", "Vobs", "e_Vobs", "Vgas", "Vdisk", "Vbul", "SBdisk", "SBbul"])
    return dist, df


def parse_vizier_tsv(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = None
    for i, l in enumerate(lines):
        if l.strip() and not l.startswith("#"):
            header_idx = i
            break
    cols = [c.strip() for c in lines[header_idx].split("\t")]
    # Skip units row and dashes row
    data_lines = lines[header_idx + 3:]
    rows = []
    for l in data_lines:
        if not l.strip():
            continue
        parts = [p.strip() for p in l.split("\t")]
        if len(parts) == len(cols):
            rows.append(parts)
    df = pd.DataFrame(rows, columns=cols)
    for c in cols:
        if c not in ("Name",):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main() -> None:
    t1 = parse_sparc_table1(DATA_DIR / "SPARC_Lelli2016c.mrt")
    mm = parse_mass_models(DATA_DIR / "MassModels_Lelli2016c.mrt")
    coords = parse_vizier_tsv(DATA_DIR / "sparc_coords.tsv")

    print(f"SPARC Table 1 galaxies: {len(t1)}")
    print(f"MassModels rows: {len(mm)}, unique galaxies: {mm['Galaxy'].nunique()}")
    print(f"sparc_coords rows: {len(coords)}")

    # Сверка rotmod/*.dat и MassModels_Lelli2016c.mrt
    rot_files = sorted(ROTMOD_DIR.glob("*_rotmod.dat"))
    print(f"rotmod files: {len(rot_files)}")
    mismatches = 0
    total_pts = 0
    npts_map = {}
    has_bulge = {}
    for rf in rot_files:
        gal = rf.name.replace("_rotmod.dat", "")
        d_rot, rdf = parse_rotmod_file(rf)
        npts_map[gal] = len(rdf)
        has_bulge[gal] = bool((np.abs(rdf["Vbul"]) > 0).any())
        total_pts += len(rdf)
        mdf = mm[mm["Galaxy"] == gal].reset_index(drop=True)
        if len(mdf) != len(rdf):
            print(f"  COUNT MISMATCH {gal}: rotmod={len(rdf)} vs MM={len(mdf)}")
            mismatches += 1
            continue
        max_dv = np.max(np.abs(rdf["Vobs"].values - mdf["Vobs"].values))
        max_dr = np.max(np.abs(rdf["R"].values - mdf["R"].values))
        if max_dv > 0.02 or max_dr > 0.02:
            print(f"  VALUE MISMATCH {gal}: max_dV={max_dv:.4f}, max_dR={max_dr:.4f}")
            mismatches += 1
    print(f"Total rotmod points: {total_pts}, mismatches vs MassModels: {mismatches}")

    # Проверка известных контрольных галактик (NGC3198, DDO154, NGC2403)
    for g in ["NGC3198", "DDO154", "NGC2403", "UGC02885", "NGC5055"]:
        row = t1[t1["Galaxy"] == g]
        if len(row):
            r = row.iloc[0]
            print(f"  Check {g:10s}: T={r['T']:2d}, D={r['D']:5.2f}+/-{r['e_D']:4.2f} (f_D={r['f_D']}), "
                  f"i={r['Inc']:4.1f}+/-{r['e_Inc']:3.1f}, L36={r['L36']:7.3f}, SBeff={r['SBeff']:7.2f}, "
                  f"Vflat={r['Vflat']:5.1f}, Q={r['Q']}, Npts={npts_map.get(g,0)}, bulge={has_bulge.get(g,False)}")

    # Воронка отбора качества
    t1["Npts"] = t1["Galaxy"].map(npts_map).fillna(0).astype(int)
    t1["has_bulge"] = t1["Galaxy"].map(has_bulge).fillna(False)
    t1["zero_err_pts"] = t1["Galaxy"].map(
        lambda g: int((mm.loc[mm["Galaxy"] == g, "e_Vobs"] <= 0).sum())
    )
    print("\nQuality flag distribution:")
    print(t1["Q"].value_counts().sort_index().to_dict())
    print("Distance method distribution (f_D):")
    print(t1["f_D"].value_counts().sort_index().to_dict())

    c_q = t1["Q"].isin([1, 2])
    c_i = t1["Inc"] >= 30.0
    c_n6 = t1["Npts"] >= 6
    c_n8 = t1["Npts"] >= 8
    c_n10 = t1["Npts"] >= 10
    print("\nSelection funnel:")
    print(f"  All SPARC:                     {len(t1)} galaxies, {t1['Npts'].sum()} pts")
    print(f"  Q in {{1,2}}:                    {c_q.sum()} galaxies, {t1.loc[c_q, 'Npts'].sum()} pts")
    print(f"  Q in {{1,2}} & Inc>=30:          {(c_q & c_i).sum()} galaxies, {t1.loc[c_q & c_i, 'Npts'].sum()} pts")
    print(f"  Q in {{1,2}} & Inc>=30 & N>=6:   {(c_q & c_i & c_n6).sum()} galaxies, {t1.loc[c_q & c_i & c_n6, 'Npts'].sum()} pts")
    print(f"  Q in {{1,2}} & Inc>=30 & N>=8:   {(c_q & c_i & c_n8).sum()} galaxies, {t1.loc[c_q & c_i & c_n8, 'Npts'].sum()} pts")
    print(f"  Q in {{1,2}} & Inc>=30 & N>=10:  {(c_q & c_i & c_n10).sum()} galaxies, {t1.loc[c_q & c_i & c_n10, 'Npts'].sum()} pts")
    print(f"  Galaxies with zero e_Vobs pts: {(t1['zero_err_pts'] > 0).sum()}")
    print(f"  Galaxies with bulge (in Q12, i>=30, N>=8): {(c_q & c_i & c_n8 & t1['has_bulge']).sum()}")
    print(f"  Galaxies with e_D == 0:        {(t1['e_D'] <= 0).sum()}")
    print(f"  Galaxies with e_Inc == 0:      {(t1['e_Inc'] <= 0).sum()}")

    # Сверка координат
    merged = t1.merge(coords, left_on="Galaxy", right_on="Name", how="left")
    missing_coords = merged[merged["_RAJ2000"].isna()]["Galaxy"].tolist()
    print(f"Missing coordinates: {len(missing_coords)} {missing_coords[:10]}")

    # Проверка 2MRS и Tully 2015
    tmrs = parse_vizier_tsv(DATA_DIR / "2mrs.tsv")
    tully_g = parse_vizier_tsv(DATA_DIR / "tully2015_groups.tsv")
    tully_m = parse_vizier_tsv(DATA_DIR / "tully2015_members.tsv")
    print(f"2MRS galaxies loaded: {len(tmrs)}, finite cz & Ktmag: {tmrs[['RAJ2000','DEJ2000','Ktmag','cz']].notna().all(axis=1).sum()}")
    print(f"Tully2015 groups loaded: {len(tully_g)}, finite DM & Mlum: {tully_g[['_RA.icrs','_DE.icrs','DM','Mlum']].notna().all(axis=1).sum()}")
    print(f"Tully2015 members loaded: {len(tully_m)}")

    # Сохраним чистую мета-таблицу галактик
    merged.drop(columns=["Name"], inplace=True)
    merged.to_csv(DATA_DIR / "sparc_table1_parsed.csv", index=False)
    print("Saved data/sparc_table1_parsed.csv")


if __name__ == "__main__":
    main()
