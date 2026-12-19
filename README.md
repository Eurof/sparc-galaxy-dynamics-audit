# SPARC MOND / EFE vs ΛCDM Bayesian Benchmark

Независимое воспроизводимое исследование кривых вращения **131 галактики SPARC (3 034 точки)** с байесовским сравнением CDM-гало (`NFW-DM14`, `NFW-free`, `Burkert`), изолированной MOND (`MOND-MLS`, `MOND-Simp` и версий со свободным `a₀`) и 1D Simple-приближения эффекта внешнего поля (**EFE**, Chae et al. 2020) по реальным каталогам окружения **Tully (2015)** и **2MRS (Huchra et al. 2012)**.

Репозиторий прошёл независимый Red-Team аудит ([AUDIT_REPORT.md](AUDIT_REPORT.md)), все выявленные баги и перегибы исправлены в скриптах и отражены в [report.md](report.md).

## Ключевые результаты

| Модель | `k_tot` (`k_eff`) | Мед. `χ²/dof` | `ΔAIC` vs MLS | `ΔBIC_pg` vs MLS | `Δln Z_full` vs MLS | `Σ ΔOOS_5f` (10 сложных гал.) |
|---|---:|---:|---:|---:|---:|---:|
| **`Burkert`** | 685 (685) | **1.09** | −4 835.1 | **−4 592.9** | **+2 356.3** | **+1 093.0** |
| **`NFW-free`** | 685 (685) | 1.94 | −2 035.9 | −1 793.6 | +1 235.9 | +299.6 |
| **`NFW-DM14`** | 685 (**554**) | 1.94 | −1 708.0 | **−1 465.7** | +1 009.9 | +220.1 *(−198.4 без edge-on)* |
| **`MOND-MLS-free-a0`** | 554 (554) | 2.02 | −937.7 | −819.5 | +543.0 | +294.9 *(outer 20%: −76.0)* |
| **`EFE-free`** | 555 (555) | 2.09 | −492.6 | −368.5 | +370.4 | +102.1 |
| **`MOND-MLS`** | 424 (424) | 2.22 | 0.0 | 0.0 | 0.0 | 0.0 |
| **`EFE-env` (β=1)** | 424 (424) | 2.30 | +32.5 | +32.5 | −2.5 | +22.2 |
| **`MOND-Simp`** | 424 (424) | 2.19 | +84.9 | +84.9 | −46.0 | −44.3 |

- **Строгая универсальная MOND проигрывает CDM-гало** на полной выборке по всем метрикам (`AIC`, `BIC`, `lnZ`, `5-fold CV`), при этом `NFW-DM14` страдает от проблемы **cusp–core** на карликовых галактиках (`IC2574`, `DDO154`).
- **Разброс `a₀`:** `σ_int(log₁₀ a₀) = 0.459 dex` (`0.424 dex` после обрезки 10% худших по `χ²/dof`; `0.233 dex` на ультрачистой безбалджевой выборке `N=28`, `χ²_r(MLS)<2`) против `0.194 dex` в исправленном `[SYNTHETIC]`-тесте на всех 131 геометриях.
- **Сигнал EFE не является надёжным обнаружением:** выигрыш базового прогона (`EFE-env − Simp`) сосредоточен в `NGC5055` (хрупкий к 3 точкам с `e_V < 0.6 км/с` и HI-варпу) и `IC2574` (`+7.22` нат из хвоста `−8.5σ` гауссовского приора `Υ_d`, исчезает при `Student-t(df=4)` → `−0.30` нат). При `σ_floor = 2` и `5 км/с` (без `lpm`-fallback) `EFE-env` уступает `MOND-Simp` (`−5.9` и `−4.0` нат), хотя в тесте перестановок с переоптимизацией `a₀` сохраняется слабая пространственная корреляция (`24/24`, `z = +3.2..+3.8`).

## Структура проекта

```text
cosmology-lab/
├── data/                    # Каталоги SPARC, 2MRS, Tully (2015), DATA_SOURCES.md
├── scripts/
│   ├── download_data.py     # Загрузка и проверка контрольных сумм
│   ├── verify_data.py       # Сверка таблиц и воронка отбора качества
│   ├── build_environment.py # Межгрупповое внешнее поле (без самополя собственной группы)
│   ├── models.py            # Модели, приоры (Gauss / Student-t), IS & Laplace evidence
│   ├── fit_global_and_profile.py # [SYNTHETIC]-калибровка, глобальное a0, скан beta
│   ├── run_mcmc_sparc.py    # Полный MCMC-прогон (emcee) и сводные метрики
│   ├── analyze_universality_and_efe.py # Универсальность a0, RAR, декомпозиция EFE
│   ├── efe_controls_and_robustness.py  # Перестановки, σ_floor, Student-t тест
│   └── make_plots.py        # Генерация графиков в plots/
├── results/                 # CSV/JSON таблицы и сохранённые MCMC-цепочки витрины
├── plots/                   # Иллюстрации (01–08)
├── audit_verify.py          # Независимый аудит формул в СИ, 5-fold CV, варп NGC5055
├── audit_followup.py        # Декомпозиция dlogL/dprior и проверка точек 0.4 км/с
├── report.md                # Полный научный отчёт (обновлён после аудита)
├── AUDIT_REPORT.md          # Подробный Red-Team отчёт аудита
├── experiments_log.md       # Журнал экспериментов
├── requirements.txt         # Зафиксированные зависимости Python 3.12
└── LICENSE                  # MIT License
```

## Быстрый старт и воспроизведение

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Быстрая проверка физики, констант и единиц
python scripts\models.py

# 2. Пересборка окружения (без самополя собственной группы Tully 2015)
python scripts\build_environment.py

# 3. Глобальное a0, скан beta и [SYNTHETIC]-калибровка (~2.5 мин)
python scripts\fit_global_and_profile.py

# 4. Пересчёт сводной таблицы из готовых MCMC-результатов (или полный прогон ~5.5 мин без флага)
python scripts\run_mcmc_sparc.py --summary-only

# 5. Анализ универсальности a0, RAR и декомпозиция EFE
python scripts\analyze_universality_and_efe.py

# 6. Контроль перестановок, пол ошибок и Student-t тест (~4 мин)
python scripts\efe_controls_and_robustness.py

# 7. Независимый Red-Team аудит в чистых единицах СИ и 5-fold CV (~1 мин)
python audit_verify.py
```

## Источники данных и цитирование

- **SPARC:** Lelli, F., McGaugh, S. S., & Schombert, J. M. (2016), *AJ*, 152, 157 (см. `data/DATA_SOURCES.md`).
- **2MRS:** Huchra, J. P. et al. (2012), *ApJS*, 199, 26.
- **2MASS Galaxy Groups:** Tully, R. B. (2015), *AJ*, 149, 171.
- **RAR / MOND / EFE / DM14:** McGaugh et al. (2016), *PRL*, 117, 201101; Chae et al. (2020), *ApJ*, 904, 51; Dutton & Macciò (2014), *MNRAS*, 441, 3359.

## Лицензия

Код распространяется под лицензией [MIT](LICENSE). Права на астрономические каталоги принадлежат авторам оригинальных публикаций.
