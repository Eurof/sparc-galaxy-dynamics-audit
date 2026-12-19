# Источники данных (`data/DATA_SOURCES.md`)

Все анализы в проекте выполняются исключительно на **реальных открытых астрофизических каталогах**. Любые проверочные прогоны на искусственно сгенерированных кривых вращения явно помечаются тегом `[SYNTHETIC]` и хранятся отдельно от наблюдательных результатов.

## 1. Первичные источники (официальные публикации)

| Каталог | Ссылка на публикацию | Первичный URL / VizieR ID |
|---|---|---|
| **SPARC** (Table 1, Mass Models, `Rotmod_LTG`) | Lelli, F., McGaugh, S. S., & Schombert, J. M. 2016, *AJ*, 152, 157 (`2016AJ....152..157L`) | `https://astroweb.case.edu/SPARC/`, VizieR `J/AJ/152/157` |
| **BTFR** | Lelli, F., McGaugh, S. S., Schombert, J. M., Desmond, H., & Katz, H. 2019, *MNRAS*, 484, 3267 | `https://astroweb.case.edu/SPARC/BTFR_Lelli2019.mrt` |
| **2MRS** (2MASS Redshift Survey) | Huchra, J. P. et al. 2012, *ApJS*, 199, 26 (`2012ApJS..199...26H`) | VizieR `J/ApJS/199/26/table3` |
| **2MASS Galaxy Groups** | Tully, R. B. 2015, *AJ*, 149, 171 (`2015AJ....149..171T`) | VizieR `J/AJ/149/171/table3`, `table4` |

## 2. Воспроизводимое зеркало загрузки и контрольные суммы

При запуске `scripts/download_data.py` (2026-12-19):
- Прямые запросы к `https://astroweb.case.edu/SPARC/` и `https://astroweb.cwru.edu/SPARC/` завершились ошибкой `SSLCertVerificationError` (проверка TLS **не** отключалась по соображениям безопасности), а HTTP `http://astroweb.cwru.edu/SPARC/` вернул пустой ответ (`curl: 52`).
- Поэтому исходные немодифицированные копии публичных каталогов загружены с открытого архива **Zenodo** (проверенный TLS + MD5):
  - **DOI:** `10.5281/zenodo.21430080`
  - **URL архива:** `https://zenodo.org/api/records/21430080/files/cri_a0_reproducibility_v1%20(1).zip/content`
  - **Файл:** `cri_a0_reproducibility_v1 (1).zip` (`2,724,844` байт)
  - **MD5:** `a0eade501c58fff8fa97b4e4f17bcf45` (совпадает с метаданными Zenodo)
  - **SHA-256:** `381bd44b5eb238b1f069cde946f15a5d88f18490714511c2752535fb8f3c1f65`
- Из архива извлечены **исключительно** исходные астрономические таблицы (никакой чужой код и производные результаты не используются):

| Локальный файл | Путь в архиве | Размер (байт) | SHA-256 | Записи / описание |
|---|---|---:|---|---|
| `data/SPARC_Lelli2016c.mrt` | `cri_a0_reproducibility_v1/data/sparc_table1.mrt` | 28,259 | `5aa0501f6b0d881fa579030e315e7b5b6ef561a5bd3a07472f9929c7e5728243` | 175 галактик (D, e_D, f_D, Inc, e_Inc, L36, Reff, SBeff, Rdisk, SBdisk, MHI, Vflat, Q) |
| `data/MassModels_Lelli2016c.mrt` | `cri_a0_reproducibility_v1/data/MassModels_Lelli2016c.mrt` | 269,518 | `9108994b12cc401b94a1768beca61c53ec354779385c9c9cc571049f3043244c` | 3,391 радиальная точка (175 галактик) |
| `data/rotmod/*.dat` | `cri_a0_reproducibility_v1/data/rotmod/*.dat` | 175 файлов | digest `26798a1c30b5b6ed7bd1db1d19d4c01d83fb1c9c97a997d8fcc58d7dba427020` | Индивидуальные профили R, Vobs, e_Vobs, Vgas, Vdisk, Vbul, SBdisk, SBbul |
| `data/BTFR_Lelli2019.mrt` | `cri_a0_reproducibility_v1/data/BTFR_Lelli2019.mrt.txt` | 20,360 | `a9b5776f6812398abcec32c21c6c53e5d0bd88c22a708c9f875e49bd12a3a66f` | Таблица BTFR (Lelli et al. 2019) |
| `data/sparc_coords.tsv` | `cri_a0_reproducibility_v1/data/sparc_coords.tsv` | 7,983 | `f2c97f2e8b686c6a84d08cd57bc11ea4fd5d1d60bc9d5b2f0fc02885eedacdac` | 175 записей RA/Dec из VizieR `J/AJ/152/157/table1` |
| `data/2mrs.tsv` | `cri_a0_reproducibility_v1/data/2mrs.tsv` | 1,468,539 | `1d99666e1087f436695b73d26193f94829483521797aa051cd43e58175fcd814` | 44,599 галактик (43,533 с валидными cz и Ktmag), VizieR `J/ApJS/199/26/table3` |
| `data/tully2015_groups.tsv` | `cri_a0_reproducibility_v1/data/tully2015_groups.tsv` | 1,888,140 | `5849ef16fc2a8404313d75e549d0cfe5ca3bb24cb1a28f3fdafc26b14ef6f1e0` | 25,474 групп галактик, VizieR `J/AJ/149/171/table3` |
| `data/tully2015_members.tsv` | `cri_a0_reproducibility_v1/data/tully2015_members.tsv` | 1,939,127 | `c7b71d6730ddb1d2b7886f58fa49ce4e19322b29707731e15820a9212e8bc714` | 43,038 членов групп, VizieR `J/AJ/149/171/table4` |

Дополнительно сохранен ответ метаданных `data/vizier_J_AJ_152_157_index.html` (`https://cdsarc.cds.unistra.fr/viz-bin/cat/J/AJ/152/157`, HTTP 200). Эндпоинты прямого экспорта `nph-Cat/tsv` вернули HTTP 404.

## 3. Проверки согласованности данных

- `scripts/verify_data.py` подтвердил:
  - 175 галактик в `SPARC_Lelli2016c.mrt`, `MassModels_Lelli2016c.mrt`, `sparc_coords.tsv` и `rotmod/*.dat`.
  - **0 расхождений** между `rotmod/*.dat` и `MassModels_Lelli2016c.mrt` (все 3,391 точки совпадают в пределах `< 0.02 км/с` и `< 0.02 кпк`).
  - **0 точек** с `e_Vobs <= 0`; **0 галактик** с `e_D <= 0` или `e_Inc <= 0`.
  - Сверка известных галактик с Lelli et al. (2016): `NGC3198` (D=13.80±1.40 Мпк, i=73.0±3.0°, Vflat=150.1 км/с, Q=1), `DDO154` (D=4.04±0.20 Мпк, i=64.0±3.0°, Vflat=47.0 км/с, Q=2), `NGC2403` (D=3.16±0.16 Мпк, i=63.0±3.0°, Vflat=131.2 км/с, Q=1).
- Производные локальные таблицы:
  - `data/sparc_table1_parsed.csv` — распарсенная объединенная таблица метаданных и координат.
  - `data/sparc_environment.csv` — независимая оценка внешнего гравитационного поля `eN_tg_050`, `eN_2m_050`, `e_dyn_tg_050` и индексов окружения из реальных каталогов `tully2015_groups.tsv`, `tully2015_members.tsv` и `2mrs.tsv` (`scripts/build_environment.py`).

## 4. Теоретические формулы, сверенные с первоисточниками

- **Chae et al. (2020), *ApJ*, 904, 51** (сверено напрямую с `https://ar5iv.labs.arxiv.org/html/2009.11525`, ур. 5–6):
  $$\nu_e(z) = \frac{1}{2} - \frac{A_e}{z} + \sqrt{\left(\frac{1}{2} - \frac{A_e}{z}\right)^2 + \frac{B_e}{z}}, \qquad A_e = \frac{e(1+e/2)}{1+e}, \quad B_e = 1+e, \quad e = \frac{g_{\rm ext}}{g_\dagger}.$$
- **McGaugh, Lelli, & Schombert (2016), *PRL*, 117, 201101** (RAR-функция интерполяции):
  $$\nu_{\rm MLS}(z) = \frac{1}{1 - e^{-\sqrt{z}}}.$$
- **Dutton & Macciò (2014), *MNRAS*, 441, 3359** (космологическое соотношение масса–концентрация NFW для Planck $\Lambda$CDM, $h=0.671$):
  $$\log_{10} c_{200} = 0.905 - 0.101 \log_{10}\!\left(\frac{M_{200}}{10^{12} h^{-1} M_\odot}\right), \qquad \sigma(\log_{10} c_{200}) = 0.11\ \mathrm{dex}.$$
- **Schombert et al. (2019) / Lelli et al. (2016) / Li et al. (2018)** (априорные распределения отношения масса/светимость на 3.6 мкм):
  $\Upsilon_{\rm disk} \sim \mathrm{LogNormal}(\ln 0.5, 0.1\ \mathrm{dex})$, $\Upsilon_{\rm bul} \sim \mathrm{LogNormal}(\ln 0.7, 0.1\ \mathrm{dex})$.
