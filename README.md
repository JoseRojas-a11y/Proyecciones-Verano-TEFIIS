# Proyecciones FIIS-UNI — Ciclo de Nivelación Verano 2026-3

Pipeline modular en **Python** para ingestar, limpiar, validar y modelar la demanda de matrícula por curso del ciclo de nivelación académica (**Verano 26-3**) de la Facultad de Ingeniería Industrial y de Sistemas (UNI), cubriendo las especialidades `I1` (Industrial), `I2` (Sistemas), `I3` (Software) e `I4` (Inteligencia Artificial).

> **Documentación técnica completa:** consulta [`MAPEO_DATOS_PROYECCION_26-3.md`](MAPEO_DATOS_PROYECCION_26-3.md) para el diccionario de los 42 archivos base, reglas de limpieza y los 6 arquetipos de modelado (`A..F`).

---

## Estructura del Proyecto

```text
tefiis-proyecciones/
├── run_etl.py                     # 1. Pipeline ETL principal (limpieza + validación QA)
├── validate_backtest_25_3.py      # 2. Validación temporal (backtest libre de fuga 25-3)
├── estimate_actas_26_2.py         # 3. Estimación por curso de actas 26-2 (insumo para 26-3)
├── config.py                      # Rutas, parámetros operativos y arquetipos por curso
├── pyproject.toml / uv.lock       # Dependencias gestionadas con uv
├── MAPEO_DATOS_PROYECCION_26-3.md # Mapeo maestro de datos y diseño de modelos
├── src/
│   ├── utils_normalize.py         # Normalización de CODCUR, periodos, especialidades, notas y horas
│   ├── ingest_dirce.py            # Parser unificado de actas DIRCE (.xls / .xlsx) 22-2..26-1 (+ futuro 26-2)
│   ├── ingest_vacantes.py         # Parser de vacantes y cargas (25-2, 25-3, 26-2 desduplicado)
│   ├── ingest_verano_25_3.py      # Parser del embudo 25-3 (Forms, Prioridad, Matriculados, Sondeo SW)
│   ├── ingest_mallas.py           # Construcción del catálogo maestro dim_cursos
│   ├── ingest_futuros.py          # Detección automática de sondeos/pre-matrículas 26-3
│   ├── validate_qa.py             # Checks contables y de reconciliación (12/12 PASS)
│   └── models_verano.py           # Motor estructural de predicción por arquetipo (A..F)
├── inputs_futuros/                # Carpeta para colocar futuros sondeos / censos de 26-3
├── data/
│   ├── raw/                       # Archivos base originales (Excel, PDF, Markdown)
│   ├── silver/                    # [Generado] Tablas limpias (.parquet y csv/)
│   ├── gold/                      # [Generado] Tablas maestras listas para modelado
│   └── qa/                        # [Generado] qa_report.json y qa_summary.md
└── outputs/                       # [Generado] Resultados de backtest 25-3 y estimado 26-2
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

O con `pip` en un entorno virtual estándar:
```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
pip install pandas pyarrow openpyxl xlrd pypdf
```

### 2. Ejecutar el pipeline completo

```bash
# Paso 1: Limpieza, normalización y QA (genera data/silver, data/gold y data/qa)
uv run python run_etl.py

# Paso 2: Backtest de validación sobre Verano 2025-3 (outputs/backtest_25_3/)
uv run python validate_backtest_25_3.py

# Paso 3: Estimación por curso de actas 2026-2 y tabla base 26-3 (outputs/estimado_26_2/ y data/gold/)
uv run python estimate_actas_26_2.py
```

*(En Windows sin `uv run`, puedes reemplazar `uv run python` por `.venv\Scripts\python.exe`.)*

---

## Salidas Generadas

| Script | Salidas principales | Descripción |
|---|---|---|
| `run_etl.py` | `data/silver/*.parquet` + `csv/` | Tablas normalizadas de actas (`22-2..26-1`), vacantes, horarios y embudo `25-3`. |
| `run_etl.py` | `data/qa/qa_summary.md`, `qa_report.json` | Validación automática de reconciliación (**12/12 PASS**). |
| `validate_backtest_25_3.py` | `outputs/backtest_25_3/prediccion_verano_25_3.csv` | Predicción vs. real por curso en `25-3` (`WAPE` ciego `20.39%`; con Forms `8.05%`, `R² = 0.9284`). |
| `validate_backtest_25_3.py` | `outputs/backtest_25_3/resumen_backtest_25_3.md` | Métricas globales y por arquetipo (`A..F`). |
| `estimate_actas_26_2.py` | `outputs/estimado_26_2/estimado_actas_2026_2.csv` | Aprobados, desaprobados (`P10/P50/P90`) y retiros estimados por curso (154 cursos). |
| `estimate_actas_26_2.py` | `outputs/estimado_26_2/estimado_actas_2026_2_seccion.csv` | Estimado por sección (377 secciones) incluyendo volatilidad docente (`σ`). |
| `estimate_actas_26_2.py` | `data/gold/csv/features_verano_26_3_base.csv` | Feature store listo para recibir el **censo de intención de matrícula `26-3`**. |

---

## Cómo Incorporar Nuevos Datos de `2026-2` y `2026-3`

1. **Actas finales de `2026-2`** (`.xls` o `.xlsx` por especialidad `I1..I4`):  
   Colocarlas en `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/26-2/`.
2. **Censo / Sondeo de intención de matrícula `2026-3`** (general, Software o IA):  
   Colocarlo en `inputs_futuros/` con `26-3` en el nombre del archivo (ver [`inputs_futuros/README.md`](inputs_futuros/README.md)).
3. Re-ejecutar `uv run python run_etl.py`: el pipeline detecta los archivos nuevos automáticamente y actualiza el estado de `FASE_1_BASE` a `FASE_2_COMPLETA`.

---

## Aviso de Privacidad (Datos Personales)

> **Importante antes de hacer `git push`:** algunos archivos fuente dentro de `data/raw/` contienen datos personales de estudiantes (nombres, códigos UNI, correos `@uni.pe`, teléfonos, enlaces a Google Drive) y DNIs de docentes.
>
> - Si el repositorio es **privado**, asegúrate de mantener acceso restringido únicamente al equipo autorizado.
> - Si el repositorio es **público**, descomenta la sección `data/raw/` al final de [`.gitignore`](.gitignore) para **no publicar datos personales**.
