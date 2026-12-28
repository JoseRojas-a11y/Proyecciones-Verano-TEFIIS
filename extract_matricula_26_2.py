"""Script independiente para extraer, limpiar, validar y conciliar la matrícula real
por carrera (`I1..I4`) del **Informe de Postmatrícula `2026-II` (PDF)**.

Genera (sin PII: nombres, DNI, celular ni correos):
- `data/silver/fact_matricula_26_2_seccion_esp.parquet` (+ `csv/`)
- `data/silver/dim_matricula_26_2_resumen_esp.parquet` (+ `csv/`)
- `data/silver/qa_conciliacion_matricula_26_2.parquet` (+ `csv/`)
- `data/qa/validacion_matricula_26_2_pdf.md` y `.json`

Uso:
    .venv\\Scripts\\python.exe extract_matricula_26_2.py
"""

from __future__ import annotations

import pandas as pd

import config
from src.ingest_matricula_pdf_26_2 import ingest_matricula_pdf_26_2
from src.utils_normalize import save_table


def main() -> None:
    vac_path = config.SILVER_DIR / "fact_vacantes_seccion.parquet"
    df_vac = pd.read_parquet(vac_path) if vac_path.exists() else None

    print(f"=== EXTRACCIÓN Y VALIDACIÓN: {config.FILE_MATRICULA_PDF_26_2.name} ===")
    result = ingest_matricula_pdf_26_2(
        pdf_path=config.FILE_MATRICULA_PDF_26_2,
        df_vac=df_vac,
        qa_out_dir=config.QA_DIR,
    )
    qa = result["qa"]
    if not qa.get("disponible"):
        raise FileNotFoundError(f"No se encontró el PDF: {config.FILE_MATRICULA_PDF_26_2}")

    tables = result["tables"]
    for name, df in tables.items():
        if df is not None and not df.empty:
            save_table(df, name, out_dir=config.SILVER_DIR)

    print(
        f"Páginas: {qa['paginas']} | Impresión: {qa['fecha_impresion']} | "
        f"Alumnos únicos: {qa['alumnos_unicos']:,} | Matrículas-curso: {qa['matriculas_curso_total']:,} "
        f"({qa['cursos_unicos']} cursos / {qa['secciones_unicas']} secciones)"
    )
    print(f"Checks QA: {qa['passed']}/{qa['total_checks']} PASS")
    for chk in qa["checks"]:
        mark = "OK  " if chk["status"] == "PASS" else "FAIL"
        print(f"  [{mark}] {chk['check']}: {chk['actual']} (esperado: {chk['expected']}) {chk['note']}")

    print("\nResumen por especialidad (PDF 07/09/2026):")
    print(tables["dim_matricula_26_2_resumen_esp"].to_string(index=False))

    df_conc = tables["qa_conciliacion_matricula_26_2"]
    if not df_conc.empty:
        print("\nConciliación PDF (07/09) vs. Vacantes consolidado (24/09):")
        print("  Estados:", df_conc["estado_conciliacion"].value_counts().to_dict())
        print(
            f"  Total vacantes (24/09): {int(df_conc['matriculados_vac_24sep'].sum()):,} | "
            f"Total PDF (07/09): {int(df_conc['matriculados_pdf_07sep'].sum()):,}"
        )


if __name__ == "__main__":
    main()
