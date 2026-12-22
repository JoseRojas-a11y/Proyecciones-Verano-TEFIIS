# Carpeta de Insumos Futuros (Verano 26-3)

Coloca aquí los archivos nuevos conforme se reciban y vuelve a ejecutar `uv run python run_etl.py`:

1. **Actas de Aprobados / Desaprobados `2026-2`** (`.xls` o `.xlsx` por especialidad `I1`, `I2`, `I3`, `I4`):
   - Colocarlas directamente en: `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/26-2/`
   - El parser `src/ingest_dirce.py` las detectará, limpiará e incorporará automáticamente en `data/silver/fact_actas_*.parquet` y `data/gold/base_cursos_26_3.parquet`.

2. **Sondeo / Pre-matrícula de Verano `2026-3`** (general, Software o IA):
   - Colocarlos en esta carpeta (`inputs_futuros/`) con `26-3` en el nombre del archivo (ej. `MATRICULA VERANO 26-3 (respuestas).xlsx` o `Sondeo 26-3 Software.xlsx`).
   - El módulo `src/ingest_futuros.py` los detectará automáticamente al re-ejecutar `run_etl.py`.
