# Carpeta de Insumos Futuros (Verano 26-3)

Coloca aquí los archivos nuevos conforme se reciban y vuelve a ejecutar `uv run python run_etl.py` (y luego `uv run python estimate_actas_26_2.py` si llegaron actas nuevas):

1. **Actas de Aprobados / Desaprobados `2026-2`** (`.xls` o `.xlsx` por especialidad `I1`, `I2`, `I3`, `I4`):
   - Colocarlas directamente en: `data/raw/actas_dirce/26-2/`
   - Convención recomendada: `actas_2026-2_i1.xls`, `actas_2026-2_i2.xls`, `actas_2026-2_i3.xls`, `actas_2026-2_i4.xls`.
   - El parser `src/ingest_dirce.py` las detectará, limpiará e incorporará automáticamente en `data/silver/fact_actas_*.parquet` y `data/gold/base_cursos_26_3.parquet`.

2. **Sondeo / Censo de Intención de Matrícula de Verano `2026-3`** (general, Software o IA):
   - Colocarlos en esta carpeta (`inputs_futuros/`) con **`26-3`** en el nombre del archivo (ej. `forms_matricula_verano_2026-3.xlsx` o `sondeo_software_verano_2026-3.xlsx`).
   - El módulo `src/ingest_futuros.py` los detectará automáticamente al re-ejecutar `run_etl.py`, y el estado en `data/qa/qa_summary.md` pasará de `FASE_1_BASE` a `FASE_1B_PARCIAL` o `FASE_2_COMPLETA`.

3. **Otras cargas horarias, vacantes o planes actualizados (opcional):**
   - **Cargas horarias / docentes de nuevos periodos:** colocar en `data/raw/cargas_horarias/<periodo>/` (ej. `26-3/carga_horaria_2026-3_oficial.xlsx`).
   - **Planes de estudio o tablas de equivalencias:** colocar en `data/raw/planes_estudio/` (si un PDF es escaneado, añadir su transcripción `.csv` siguiendo `plan_estudios_2026_i4_ia_transcrito.csv`).
   - **Reporte de vacantes actualizado (con `N° RET.`):** colocar en `data/raw/vacantes_matriculados/26-2/` y actualizar `FILE_VACANTES_26_2_MD` en `config.py`.
   - **Nuevos procesos de verano:** colocar en `data/raw/verano_procesos/<periodo>/` (ej. `26-3/`).

## Comandos de actualización

```powershell
# Extraer y validar matrícula real por carrera 2026-II (PDF -> 8/8 checks, sin PII)
uv run python extract_matricula_26_2.py

# Re-procesar toda la capa Silver, Gold y validar QA (actualmente 23/23 PASS)
uv run python run_etl.py

# Re-calcular clasificación docente, GBDT residual y estimación 26-2 (con matrícula real PDF)
uv run python estimate_actas_26_2.py

# Re-validar el backtest temporal de Verano 25-3 (outputs/backtest_25_3/)
uv run python validate_backtest_25_3.py
```

*(En Windows sin `uv run`, reemplaza `uv run python` por `.venv\Scripts\python.exe`.)*
