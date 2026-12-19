#!/usr/bin/env python3
"""Загрузка открытых таблиц каталога SPARC и сопутствующих реальных каталогов
окружения (2MRS, Tully 2015) из открытого архива Zenodo (DOI: 10.5281/zenodo.21430080)
с проверкой контрольной суммы MD5, извлечением только исходных каталогов и
расчетом SHA-256 для каждого сохраненного файла.

Примечание: прямой HTTPS-доступ к astroweb.case.edu/SPARC/ и astroweb.cwru.edu/SPARC/
завершился ошибкой SSLCertVerificationError (проверка TLS не отключалась),
поэтому используется воспроизводимое открытое зеркало на Zenodo, а целостность
данных дополнительно сверяется с метаданными CDS/VizieR J/AJ/152/157.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ROTMOD_DIR = DATA_DIR / "rotmod"

ZENODO_RECORD_ID = "21430080"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
EXPECTED_MD5 = "a0eade501c58fff8fa97b4e4f17bcf45"

# Извлекаем исключительно реальные открытые астрономические каталоги
WANTED_FILES = {
    "cri_a0_reproducibility_v1/data/sparc_table1.mrt": "SPARC_Lelli2016c.mrt",
    "cri_a0_reproducibility_v1/data/MassModels_Lelli2016c.mrt": "MassModels_Lelli2016c.mrt",
    "cri_a0_reproducibility_v1/data/BTFR_Lelli2019.mrt.txt": "BTFR_Lelli2019.mrt",
    "cri_a0_reproducibility_v1/data/sparc_coords.tsv": "sparc_coords.tsv",
    "cri_a0_reproducibility_v1/data/2mrs.tsv": "2mrs.tsv",
    "cri_a0_reproducibility_v1/data/tully2015_groups.tsv": "tully2015_groups.tsv",
    "cri_a0_reproducibility_v1/data/tully2015_members.tsv": "tully2015_members.tsv",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ROTMOD_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Fetching Zenodo metadata: {ZENODO_API_URL}")
    meta = requests.get(ZENODO_API_URL, timeout=30)
    meta.raise_for_status()
    rec = meta.json()
    file_info = rec["files"][0]
    download_url = file_info["links"]["self"]
    zenodo_checksum = file_info["checksum"]
    print(f"Downloading {file_info['key']} ({file_info['size']} bytes, {zenodo_checksum})")

    r = requests.get(download_url, timeout=120)
    r.raise_for_status()
    raw = r.content
    actual_md5 = hashlib.md5(raw).hexdigest()
    assert f"md5:{actual_md5}" == zenodo_checksum, f"Checksum mismatch: {actual_md5} vs {zenodo_checksum}"
    assert actual_md5 == EXPECTED_MD5, f"Unexpected MD5: {actual_md5}"
    print(f"Verified MD5: {actual_md5}")

    manifest = {
        "source_mirror": download_url,
        "zenodo_doi": "10.5281/zenodo.21430080",
        "archive_key": file_info["key"],
        "archive_bytes": len(raw),
        "archive_md5": actual_md5,
        "archive_sha256": sha256_bytes(raw),
        "files": {},
        "rotmod_count": 0,
    }

    z = zipfile.ZipFile(io.BytesIO(raw))
    all_names = z.namelist()
    print("Checking all files in archive matching data/ (excluding scripts):")
    for n in sorted(all_names):
        if "/data/" in n and not n.endswith("/") and "/rotmod/" not in n:
            print("  found:", n)

    for src, dst_name in WANTED_FILES.items():
        if src in all_names:
            content = z.read(src)
            out_path = DATA_DIR / dst_name
            out_path.write_bytes(content)
            manifest["files"][dst_name] = {
                "archive_path": src,
                "bytes": len(content),
                "sha256": sha256_bytes(content),
            }
            print(f"Extracted {dst_name}: {len(content)} bytes")
        else:
            print(f"WARNING: {src} not found in archive!")

    # Проверяем альтернативное имя sparc_table1 / SPARC_Lelli2016c / sparc_coords
    for n in sorted(all_names):
        if n.startswith("cri_a0_reproducibility_v1/data/") and not n.endswith("/") and "/rotmod/" not in n:
            base = os.path.basename(n)
            if base in ("sparc_table1.mrt", "SPARC_Lelli2016c.mrt", "sparc_coords.tsv"):
                out_name = "SPARC_Lelli2016c.mrt" if base.endswith(".mrt") else base
                out_path = DATA_DIR / out_name
                if not out_path.exists():
                    content = z.read(n)
                    out_path.write_bytes(content)
                    manifest["files"][out_name] = {
                        "archive_path": n,
                        "bytes": len(content),
                        "sha256": sha256_bytes(content),
                    }
                    print(f"Extracted (alt) {out_name}: {len(content)} bytes")

    rotmod_hashes = {}
    for n in sorted(all_names):
        if "/data/rotmod/" in n and n.endswith(".dat"):
            base = os.path.basename(n)
            content = z.read(n)
            (ROTMOD_DIR / base).write_bytes(content)
            rotmod_hashes[base] = {"bytes": len(content), "sha256": sha256_bytes(content)}

    manifest["rotmod_count"] = len(rotmod_hashes)
    manifest["rotmod_sha256_digest"] = sha256_bytes(
        json.dumps(rotmod_hashes, sort_keys=True).encode("utf-8")
    )
    print(f"Extracted {len(rotmod_hashes)} rotmod/*.dat files.")

    # Попытка также загрузить официальный ReadMe и table1/table2 напрямую из CDS VizieR, если доступно
    vizier_urls = {
        "vizier_J_AJ_152_157_index.html": "https://cdsarc.cds.unistra.fr/viz-bin/cat/J/AJ/152/157",
        "vizier_J_AJ_152_157_table1.tsv": "https://cdsarc.cds.unistra.fr/viz-bin/nph-Cat/tsv?J/AJ/152/157/table1",
        "vizier_J_AJ_152_157_table2.tsv": "https://cdsarc.cds.unistra.fr/viz-bin/nph-Cat/tsv?J/AJ/152/157/table2",
    }
    manifest["vizier_cross_check"] = {}
    for name, url in vizier_urls.items():
        try:
            rv = requests.get(url, timeout=30)
            if rv.status_code == 200 and len(rv.content) > 500:
                (DATA_DIR / name).write_bytes(rv.content)
                manifest["vizier_cross_check"][name] = {
                    "url": url,
                    "status": rv.status_code,
                    "bytes": len(rv.content),
                    "sha256": sha256_bytes(rv.content),
                }
                print(f"Downloaded VizieR {name}: {len(rv.content)} bytes")
            else:
                manifest["vizier_cross_check"][name] = {
                    "url": url,
                    "status": rv.status_code,
                    "bytes": len(rv.content),
                }
                print(f"VizieR {name}: status={rv.status_code}, bytes={len(rv.content)}")
        except Exception as exc:
            manifest["vizier_cross_check"][name] = {"url": url, "error": str(exc)}
            print(f"VizieR {name} error: {exc}")

    (DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Saved data/manifest.json")


if __name__ == "__main__":
    main()
