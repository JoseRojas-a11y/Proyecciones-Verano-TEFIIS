# Carpeta de Insumos Futuros (Verano 26-3)

Coloca aquí los archivos nuevos conforme se reciban y vuelve a ejecutar `uv run python run_etl.py` (y luego `uv run python estimate_actas_26_2.py` si llegaron actas nuevas):

1. **Actas de Aprobados / Desaprobados `2026-2`** (`.xls` o `.xlsx` por especialidad `I1`, `I2`, `I3`, `I4`):
   - Colocarlas directamente en: `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/26-2/`
   - El parser `src/ingest_dirce.py` las detectará, limpiará e incorporará automáticamente en `data/silver/fact_actas_*.parquet` y `data/gold/base_cursos_26_3.parquet`.
   - Además, el estimador `estimate_actas_26_2.py` y los perfiles docentes (`src/model_docentes.py`) se podrán recalibrar con las actas reales `26-2`.

2. **Sondeo / Censo de Intención de Matrícula de Verano `2026-3`** (general, Software o IA):
   - Colocarlos en esta carpeta (`inputs_futuros/`) con **`26-3`** en el nombre del archivo (ej. `MATRICULA VERANO 26-3 (respuestas).xlsx` o `Sondeo 26-3 Software.xlsx`).
   - El módulo `src/ingest_futuros.py` los detectará automáticamente al re-ejecutar `run_etl.py`, y el estado en `data/qa/qa_summary.md` pasará de `FASE_1_BASE` a `FASE_1B_PARCIAL` o `FASE_2_COMPLETA`.

3. **Otras cargas horarias o planes actualizados (opcional):**
   - **Cargas horarias / docentes de nuevos periodos:** colocar en `data/raw/cargas-horarias/<periodo>/` (ej. `26-3/`).
   - **Planes de estudio o tablas de equivalencias:** colocar en `data/raw/planes_de_estudio/` (si un PDF es escaneado, añadir su transcripción `.csv` como `plan_i4_ia_transcrito.csv`).
   - **Reporte de vacantes actualizado (con `N° RET.`):** colocar en `data/raw/` y actualizar `FILE_VACANTES_26_2_MD` en `config.py`.

## Comandos de actualización

```powershell
# Re-procesar toda la capa Silver, Gold y validar QA (actualmente 16/16 PASS)
uv run python run_etl.py

# Re-calcular clasificación docente y estimación 26-2 (outputs/docentes/ y outputs/estimado_26_2/)
uv run python estimate_actas_26_2.py

# Re-validar el backtest temporal de Verano 25-3 (outputs/backtest_25_3/)
uv run python validate_backtest_25_3.py
```

*(En Windows sin `uv run`, reemplaza `uv run python` por `.venv\Scripts\python.exe`.)*
