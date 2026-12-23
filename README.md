# Proyecciones FIIS-UNI — Ciclo de Nivelación Verano 2026-3

Pipeline modular en **Python** para ingestar, limpiar, validar y modelar la demanda de matrícula por curso del ciclo de nivelación académica (**Verano 26-3**) de la Facultad de Ingeniería Industrial y de Sistemas (UNI), cubriendo las especialidades `I1` (Industrial), `I2` (Sistemas), `I3` (Software) e `I4` (Inteligencia Artificial).

> **Documentación técnica completa:** consulta [`MAPEO_DATOS_PROYECCION_26-3.md`](MAPEO_DATOS_PROYECCION_26-3.md) para el inventario de los **56 archivos base**, reglas de limpieza, equivalencias, efecto docente y los 6 arquetipos de modelado (`A..F`).

---

## Estructura del Proyecto

```text
tefiis-proyecciones/
├── run_etl.py                     # 1. Pipeline ETL principal (limpieza + validación QA 16/16)
├── validate_backtest_25_3.py      # 2. Validación temporal (backtest libre de fuga 25-3)
├── estimate_actas_26_2.py         # 3. Clasificación docente + estimación actas 26-2 + features 26-3
├── config.py                      # Rutas, parámetros operativos, docentes y arquetipos por curso
├── pyproject.toml / uv.lock       # Dependencias gestionadas con uv
├── MAPEO_DATOS_PROYECCION_26-3.md # Mapeo maestro de datos y diseño de modelos
├── src/
│   ├── utils_normalize.py         # Normalización de CODCUR, periodos, especialidades, docentes, DNI, notas y horas
│   ├── ingest_dirce.py            # Parser unificado de actas DIRCE (.xls / .xlsx) 22-2..26-1 (+ futuro 26-2)
│   ├── ingest_vacantes.py         # Parser de vacantes y cargas (25-2, 25-3, 26-2 consolidado desduplicado)
│   ├── ingest_docentes.py         # Ingesta de cargas-horarias/ (24-1..26-2) e identidad docente
│   ├── ingest_planes.py           # Parser de planes PDF oficiales (I1..I4) y equivalencias de malla
│   ├── ingest_verano_25_3.py      # Parser del embudo 25-3 (Forms, Prioridad, Matriculados, Sondeo SW)
│   ├── ingest_mallas.py           # Catálogo maestro dim_cursos (369 cursos) con planes PDF y equivalencias
│   ├── ingest_futuros.py          # Detección automática de sondeos/pre-matrículas 26-3
│   ├── model_docentes.py          # Modelo jerárquico Empirical Bayes para clasificación y efecto docente
│   ├── models_verano.py           # Motor estructural de predicción por arquetipo (A..F)
│   └── validate_qa.py             # Checks contables y de reconciliación (16/16 PASS)
├── inputs_futuros/                # Carpeta para colocar futuros sondeos / censos de 26-3
├── data/
│   ├── raw/                       # 56 archivos base (incluye cargas-horarias/ y planes_de_estudio/)
│   ├── silver/                    # [Generado] Tablas limpias (.parquet y csv/)
│   ├── gold/                      # [Generado] base_cursos_26_3 y features_verano_26_3_base
│   └── qa/                        # [Generado] qa_report.json y qa_summary.md
└── outputs/                       # [Generado] backtest_25_3/, docentes/ y estimado_26_2/
```

---

## Requisitos

- **Python** `>= 3.11` (probado en `3.13`)
- **[`uv`](https://docs.astral.sh/uv/)** (recomendado) o `pip`

Principales librerías: `pandas`, `pyarrow`, `openpyxl`, `xlrd`, `pypdf`.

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
pip install pandas pyarrow openpyxl xlrd pypdf
```

### 2. Ejecutar el pipeline completo

```bash
# Paso 1: Limpieza, normalización y QA (genera data/silver, data/gold y data/qa — 16/16 PASS)
uv run python run_etl.py

# Paso 2: Backtest de validación sobre Verano 2025-3 (outputs/backtest_25_3/)
uv run python validate_backtest_25_3.py

# Paso 3: Clasificación docente y estimación 2026-2 con efecto profesor (outputs/docentes/ y outputs/estimado_26_2/)
uv run python estimate_actas_26_2.py
```

*(En Windows sin `uv run`, puedes reemplazar `uv run python` por `.venv\Scripts\python.exe`.)*

---

## Salidas Generadas y Métricas Clave

| Script | Salidas principales | Resumen de resultados |
|---|---|---|
| `run_etl.py` | `data/silver/*.parquet` + `csv/` | `dim_cursos` (369), `dim_planes_estudio` (347 filas `I1..I4`), `dim_equivalencias` (19), `fact_carga_docentes` (1,750 secc.), `fact_docente_seccion_actas` (1,361 cruces), actas `22-2..26-1`, vacantes `26-2` (`377` secc. únicas / `1,854` alumnos). |
| `run_etl.py` | `data/qa/qa_summary.md`, `qa_report.json` | **`16/16 PASS`** (`Estado=FASE_1_BASE`). |
| `validate_backtest_25_3.py` | `outputs/backtest_25_3/prediccion_verano_25_3.csv` | Ciego vs Actas: `WAPE 20.39%` (`14.09%` con cap real, `R² = 0.7959`); **con Forms `25-3`: `MAE = 3.55`, `WAPE = 8.05%`, `R² = 0.9284`**. |
| `estimate_actas_26_2.py` | `outputs/docentes/resumen_docentes.md`, `perfil_docentes*.csv` | **184 docentes perfilados.** Backtest `<=25-2 → 26-1`: `MAE % desa` `11.05 pp → 8.44 pp`, **`R² 0.2294 → 0.5423`** (`0.5687` en `# desap`). |
| `estimate_actas_26_2.py` | `outputs/estimado_26_2/estimado_actas_2026_2*.csv` | **154 cursos / 377 secc. / 11,505 matrículas `26-2`:** Aprobados P50 **`9,252` (`80.4%`)**, Desaprobados P50 **`1,840` (`16.0%`)**, Retiros P50 **`413` (`3.6%`)**. Herencia automática por equivalencia (`SI121`, `SI421`, `SI422`, `GE606`). |
| `estimate_actas_26_2.py` | `data/gold/csv/features_verano_26_3_base.csv` | `departamento`: **0/154 nulos**; incluye `ciclo_i1..i4`, `creditos`, `prereq_1/2`, efecto docente y columnas hook `censo_26_3_*`. |

---

## Cómo Incorporar Nuevos Datos de `2026-2` y `2026-3`

1. **Actas finales de `2026-2`** (`.xls` o `.xlsx` por especialidad `I1..I4`):  
   Colocarlas en `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/26-2/`.
2. **Censo / Sondeo de intención de matrícula `2026-3`** (general, Software o IA):  
   Colocarlo en `inputs_futuros/` con `26-3` en el nombre del archivo (ver [`inputs_futuros/README.md`](inputs_futuros/README.md)).
3. Re-ejecutar `uv run python run_etl.py` y `uv run python estimate_actas_26_2.py`.

---

## Aviso de Privacidad (Datos Personales)

> **Importante antes de hacer `git push`:** algunos archivos fuente dentro de `data/raw/` contienen datos personales de estudiantes (nombres, códigos UNI, correos `@uni.pe`, teléfonos, enlaces a Google Drive) y DNIs de docentes.
>
> - Si el repositorio es **privado**, mantén acceso restringido únicamente al equipo autorizado.
> - Si el repositorio es **público**, descomenta la sección `data/raw/` al final de [`.gitignore`](.gitignore) para **no publicar datos personales**.
