# Proyecciones FIIS-UNI — Ciclo de Nivelación Verano 2026-3

Pipeline modular en **Python** para ingestar, limpiar, validar y modelar la demanda de matrícula por curso del ciclo de nivelación académica (**Verano 26-3**) de la Facultad de Ingeniería Industrial y de Sistemas (UNI), cubriendo las especialidades `I1` (Industrial), `I2` (Sistemas), `I3` (Software) e `I4` (Inteligencia Artificial).

> **Documentación técnica en `docs/`:**
> - [`docs/mapeo_datos_proyeccion_26-3.md`](docs/mapeo_datos_proyeccion_26-3.md) — Mapeo maestro de datos, reglas de limpieza y los 6 arquetipos (`A..F`).
> - [`docs/cambios_curriculares_no_documentados.md`](docs/cambios_curriculares_no_documentados.md) — Registro `CND-001` (`SW601` eliminado) y `CND-002` (`SW401 → SI405`).
> - [`docs/mapa_renombrado_fuentes.md`](docs/mapa_renombrado_fuentes.md) — Equivalencia 1-a-1 de archivos originales → estructura normalizada (`54` archivos únicos).

---

## Estructura del Proyecto

```text
tefiis-proyecciones/
├── run_etl.py                     # 1. Pipeline ETL principal (limpieza + validación QA 20/20)
├── validate_backtest_25_3.py      # 2. Validación temporal (backtest libre de fuga 25-3)
├── estimate_actas_26_2.py         # 3. Clasificación docente + GBDT residual + estimado 26-2 + features 26-3
├── config.py                      # Rutas normalizadas, parámetros de modelos, CND y arquetipos A..F
├── pyproject.toml / uv.lock       # Dependencias gestionadas con uv
├── docs/                          # Documentación técnica, cambios curriculares y mapa de fuentes
│   ├── mapeo_datos_proyeccion_26-3.md
│   ├── cambios_curriculares_no_documentados.md
│   └── mapa_renombrado_fuentes.md
├── src/
│   ├── utils_normalize.py         # Normalización CODCUR, periodos, especialidades, docentes, DNI, OCR
│   ├── ingest_dirce.py            # Parser unificado de actas DIRCE (.xls/.xlsx) 22-2..26-1 (+ futuro 26-2)
│   ├── ingest_vacantes.py         # Parser de vacantes y cargas (25-2, 25-3, 26-2 consolidado desduplicado)
│   ├── ingest_docentes.py         # Ingesta de cargas_horarias/ (24-1..26-2) e identidad docente
│   ├── ingest_planes.py           # Parser de planes PDF oficiales (I1..I4), equivalencias y CND
│   ├── ingest_verano_25_3.py      # Parser del embudo 25-3 (Forms, Prioridad, Matriculados, Sondeo SW)
│   ├── ingest_mallas.py           # Catálogo maestro dim_cursos (368 cursos) con planes PDF y equivalencias
│   ├── ingest_futuros.py          # Detección automática de sondeos/pre-matrículas 26-3
│   ├── model_docentes.py          # Two-Way Fixed Effects Huber-IRLS + GBDT Residual regularizado
│   ├── models_verano.py           # Motor estructural de predicción por arquetipo (A..F)
│   └── validate_qa.py             # 20 checks automáticos de integridad, colisiones y CND
├── inputs_futuros/                # Carpeta para colocar futuros sondeos / censos de 26-3
├── data/
│   ├── raw/                       # 54 archivos fuente únicos normalizados (snake_case)
│   │   ├── actas_dirce/           # 22-2 .. 26-1 (+ futuro 26-2/)
│   │   ├── cargas_horarias/       # 24-1 .. 26-2 (docentes y secciones)
│   │   ├── vacantes_matriculados/ # 25-2, 25-3 snapshot, 26-2 inicial y consolidado
│   │   ├── verano_procesos/       # 25-3 (Forms, prioridad, sondeo SW, SIGA-OERA)
│   │   ├── planes_estudio/        # PDFs oficiales 2026 (I1..I4) + CSV transcrito I4
│   │   ├── proyecciones_historicas/ # Proyecciones Excel 24-2 y 25-2 (mallas fallback)
│   │   └── inventario_fuentes.csv # Trazabilidad SHA256 original → normalizado
│   ├── silver/                    # [Generado] Tablas limpias (.parquet y csv/)
│   ├── gold/                      # [Generado] base_cursos_26_3 y features_verano_26_3_base
│   └── qa/                        # [Generado] qa_report.json, qa_summary.md y limpieza_nuevos_archivos.md
└── outputs/                       # [Generado] backtest_25_3/, docentes/ y estimado_26_2/
```

---

## Requisitos

- **Python** `>= 3.11` (probado en `3.13`)
- **[`uv`](https://docs.astral.sh/uv/)** (recomendado) o `pip`

Principales librerías: `pandas`, `pyarrow`, `openpyxl`, `xlrd`, `pypdf`, `numpy`.

---

## Instalación y Ejecución Rápida

### 1. Instalar dependencias

Con `uv`:
```bash
uv sync
```

O con `pip`:
```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
pip install pandas pyarrow openpyxl xlrd pypdf numpy
```

### 2. Ejecutar el pipeline completo

```bash
# Paso 1: Limpieza, normalización y QA (genera data/silver, data/gold y data/qa — 20/20 PASS)
uv run python run_etl.py

# Paso 2: Clasificación docente + GBDT residual + estimación 2026-2 (outputs/docentes/ y outputs/estimado_26_2/)
uv run python estimate_actas_26_2.py

# Paso 3: Backtest de validación sobre Verano 2025-3 (outputs/backtest_25_3/)
uv run python validate_backtest_25_3.py
```

*(En Windows sin `uv run`, puedes reemplazar `uv run python` por `.venv\Scripts\python.exe`.)*

---

## Salidas Generadas y Métricas Clave

> Las tablas principales en `outputs/estimado_26_2/` y `outputs/backtest_25_3/` están ordenadas con **identificación + matriculados + resultados estimados finales primero**, seguidos de bandas `P10–P90` y parámetros de cálculo.

| Script | Salidas principales | Resumen de resultados |
|---|---|---|
| `run_etl.py` | `data/silver/*.parquet` + `csv/` | `dim_cursos` (368), `dim_planes_estudio` (347 filas `I1..I4`), `dim_equivalencias` (20 filas / 19 pares incl. `SW401→SI405`), `fact_carga_docentes` (1,750 secc.), `fact_docente_seccion_actas` (1,361 cruces), actas `22-2..26-1`, vacantes `26-2` (`377` secc. únicas / `1,854` alumnos). |
| `run_etl.py` | `data/qa/qa_summary.md`, `limpieza_nuevos_archivos.md` | **`20/20 PASS`** (`Estado=FASE_1_BASE`), `0` colisiones en planes, `0` artefactos OCR. |
| `estimate_actas_26_2.py` | `outputs/docentes/resumen_docentes.md`, `perfil_*.csv` | **184 docentes** + dificultad intrínseca de cursos (**Two-Way Huber-IRLS + `β_j` equitativo por curso (Alt 4) + GBDT Residual**). Backtest `<=25-2 → 26-1`: `MAE % desa` `11.05 →` **`8.09 pp`**, **`R² 0.2294 → 0.5705`** (`# desap R² = 0.6050`). |
| `estimate_actas_26_2.py` | `outputs/estimado_26_2/estimado_actas_2026_2*.csv` | **154 cursos / 377 secc. / 11,505 matrículas `26-2`:** Aprobados P50 **`9,368` (`81.4%`)**, Desaprobados P50 **`1,724` (`15.0%`)**, Retiros P50 **`413` (`3.6%`)**. Error contable = `0`. |
| `estimate_actas_26_2.py` | `data/gold/csv/features_verano_26_3_base.csv` | `departamento`: **0/154 nulos**; incluye `ciclo_i1..i4` (con `SI501.ciclo_i3=6` y `SI405.ciclo_i3=4`), `creditos`, `prereq_1/2`, efecto docente y columnas hook `censo_26_3_*`. |
| `validate_backtest_25_3.py` | `outputs/backtest_25_3/prediccion_verano_25_3.csv` | Ciego vs Actas: `WAPE 18.46%` (`R² = 0.4654`); **con Forms `25-3`: `MAE = 3.55`, `WAPE = 8.05%`, `R² = 0.9284`**, apertura `F1 = 1.00`. |

---

## Cómo Incorporar Nuevos Datos de `2026-2` y `2026-3`

1. **Actas finales de `2026-2`** (`.xls` o `.xlsx` por especialidad `I1..I4`):  
   Colocarlas en `data/raw/actas_dirce/26-2/` (formato sugerido: `actas_2026-2_i1.xls`, etc.).
2. **Censo / Sondeo de intención de matrícula `2026-3`** (general, Software o IA):  
   Colocarlo en `inputs_futuros/` con `26-3` en el nombre del archivo (ver [`inputs_futuros/README.md`](inputs_futuros/README.md)).
3. Re-ejecutar `uv run python run_etl.py` y `uv run python estimate_actas_26_2.py`.

---

## Aviso de Privacidad (Datos Personales)

> **Importante antes de hacer `git push`:** algunos archivos fuente dentro de `data/raw/` contienen datos personales de estudiantes (nombres, códigos UNI, correos `@uni.pe`, teléfonos, enlaces a Google Drive) y DNIs de docentes.
>
> - Si el repositorio es **privado**, mantén acceso restringido únicamente al equipo autorizado.
> - Si el repositorio es **público**, descomenta la sección `data/raw/` al final de [`.gitignore`](.gitignore) para **no publicar datos personales**.
