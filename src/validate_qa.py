"""Validación automática (QA) y reconciliación del pipeline ETL."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import config


def run_qa_checks(
    tables: dict[str, pd.DataFrame],
    unparsed_mat_25_3: list[str],
    out_dir: Path = config.QA_DIR,
) -> dict[str, object]:
    """Ejecuta aserciones de integridad y guarda reportes JSON + Markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, object]] = []

    def add_check(name: str, passed: bool, expected: object, actual: object, note: str = "") -> None:
        checks.append(
            {
                "check": name,
                "status": "PASS" if passed else "FAIL",
                "expected": expected,
                "actual": actual,
                "note": note,
            }
        )

    df_actas_sec = tables["fact_actas_seccion"]
    df_actas_cur = tables["fact_actas_curso"]
    df_vac = tables["fact_vacantes_seccion"]
    df_esp = tables["dim_resumen_especialidad"]
    df_dups_26_2 = tables["qa_duplicados_26_2"]
    df_forms = tables["fact_verano_solicitudes_25_3"]
    df_mat253 = tables["fact_verano_matriculados_25_3"]
    df_prio = tables["fact_verano_prioridad_25_3"]
    df_sw = tables["fact_sondeo_sw_25_3"]

    # 1. Reconciliación 24-3
    a243 = df_actas_cur[df_actas_cur["periodo"] == "24-3"]
    add_check(
        "24-3_total_matriculados",
        int(a243["matriculados"].sum()) == 1005,
        1005,
        int(a243["matriculados"].sum()),
        f"cursos={len(a243)}, secciones={int(a243['n_secciones'].sum())}",
    )

    # 2. Reconciliación 25-3 Actas
    a253 = df_actas_cur[df_actas_cur["periodo"] == "25-3"]
    add_check(
        "25-3_actas_total_matriculados",
        int(a253["matriculados"].sum()) == 883,
        883,
        int(a253["matriculados"].sum()),
        f"cursos={len(a253)}, secciones={int(a253['n_secciones'].sum())}",
    )
    add_check(
        "25-3_actas_desaprobados_rescatados_de_cant_reg",
        int(a253["desaprobados"].sum()) > 0,
        "> 0",
        int(a253["desaprobados"].sum()),
        "Verifica corrección de CANT. REG. -> desaprobados en verano",
    )

    # 3. Reconciliación 25-3 Forms y Matriculados Snapshot
    add_check(
        "25-3_forms_alumnos_unicos",
        df_forms["codigo_uni"].nunique() == 948,
        948,
        int(df_forms["codigo_uni"].nunique()),
        f"solicitudes_totales={len(df_forms)}, validas={int(df_forms['valido_curso'].sum())}",
    )
    add_check(
        "25-3_matriculados_snapshot",
        len(df_mat253) == 872 and df_mat253["codigo_uni"].nunique() == 700,
        "700 alumnos / 872 matriculas",
        f"{df_mat253['codigo_uni'].nunique()} alumnos / {len(df_mat253)} matriculas",
    )
    add_check(
        "25-3_matriculados_unparsed_zero",
        len(unparsed_mat_25_3) == 0,
        0,
        len(unparsed_mat_25_3),
        "Verifica regex 2-3 dígitos y celdas multi-curso",
    )

    # 4. Reconciliación 26-2 Vacantes desduplicadas (reporte consolidado 24/09/2026)
    v262 = df_vac[df_vac["periodo"] == "26-2"]
    add_check(
        "26-2_secciones_unicas_dedup",
        len(v262) == 377 and len(df_dups_26_2) == 24,
        "377 unicas / 24 duplicados",
        f"{len(v262)} unicas / {len(df_dups_26_2)} duplicados",
        f"cursos={v262['codcur'].nunique()}, mat_dedup={int(v262['matriculados'].sum())}",
    )
    esp262_tot = int(df_esp[df_esp["periodo"] == "26-2"]["total_alumnos_unicos"].sum())
    add_check("26-2_alumnos_unicos_especialidad", esp262_tot == 1854, 1854, esp262_tot)

    # 5. Balance contable en actas DIRCE (nunca negativo; diferencias positivas = NSP/sin nota en DIRCE)
    neg_bal = df_actas_sec[df_actas_sec["balance_diff"] < 0]
    pos_bal = df_actas_sec[df_actas_sec["balance_diff"] > 0]
    add_check(
        "dirce_balance_sin_negativos",
        len(neg_bal) == 0,
        0,
        len(neg_bal),
        f"filas_con_nsp_o_sin_nota(diff>0)={len(pos_bal)} de {len(df_actas_sec)} ({len(pos_bal)/len(df_actas_sec)*100:.2f}%)",
    )

    # 6. Cross-check 24-2 (suma I1+I2+I3 vs archivo consolidado TODAS)
    d242_esp = int(
        df_actas_sec[(df_actas_sec["periodo"] == "24-2") & (~df_actas_sec["es_consolidado"])][
            "matriculados"
        ].sum()
    )
    d242_all = int(
        df_actas_sec[(df_actas_sec["periodo"] == "24-2") & (df_actas_sec["es_consolidado"])][
            "matriculados"
        ].sum()
    )
    add_check(
        "24-2_crosscheck_especialidad_vs_todas",
        d242_esp == d242_all,
        d242_all,
        d242_esp,
        "Verifica que I1+I2+I3 coincida exactamente con TODAS",
    )

    # 7. Prioridad y Sondeo SW
    n_date_corr = int(df_prio["nota_flag"].str.startswith("excel_date_corrupted").sum())
    add_check(
        "25-3_prioridad_registros_limpios",
        len(df_prio) >= 1150 and df_prio["hoja_origen"].nunique() == 23,
        ">= 1150 filas / 23 hojas",
        f"{len(df_prio)} filas / {df_prio['hoja_origen'].nunique()} hojas",
        f"fechas_excel_corruptas_en_nota={n_date_corr}",
    )
    add_check(
        "25-3_sondeo_sw_votos",
        len(df_sw) >= 70,
        ">= 70 votos (prio 1+2)",
        len(df_sw),
        f"cursos={df_sw['codcur'].nunique()}",
    )

    # 8. Estado de archivos futuros críticos
    has_actas_26_2 = "26-2" in set(df_actas_cur["periodo"].unique())
    has_sondeo_26_3 = (
        "fact_verano_solicitudes_26_3" in tables or "fact_sondeo_26_3" in tables
    )
    fase_estado = (
        "FASE_2_COMPLETA"
        if (has_actas_26_2 and has_sondeo_26_3)
        else ("FASE_1B_PARCIAL" if (has_actas_26_2 or has_sondeo_26_3) else "FASE_1_BASE")
    )

    report = {
        "estado_datos": fase_estado,
        "actas_26_2_disponibles": has_actas_26_2,
        "sondeo_26_3_disponible": has_sondeo_26_3,
        "periodos_actas_disponibles": sorted(df_actas_cur["periodo"].unique().tolist()),
        "total_checks": len(checks),
        "passed": sum(1 for c in checks if c["status"] == "PASS"),
        "failed": sum(1 for c in checks if c["status"] == "FAIL"),
        "checks": checks,
    }

    (out_dir / "qa_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Resumen Markdown legible
    lines = [
        "# Reporte QA — Pipeline ETL FIIS-UNI (Verano 26-3)",
        "",
        f"- **Estado de datos:** `{fase_estado}`",
        f"- **Actas 26-2 disponibles:** `{'SI' if has_actas_26_2 else 'NO (pendiente)'}`",
        f"- **Sondeo / Pre-matrícula 26-3 disponible:** `{'SI' if has_sondeo_26_3 else 'NO (pendiente)'}`",
        f"- **Periodos en `fact_actas_curso`:** `{', '.join(report['periodos_actas_disponibles'])}`",
        f"- **Checks:** `{report['passed']}/{report['total_checks']} PASS`",
        "",
        "| Check | Estado | Esperado | Actual | Nota |",
        "|---|:---:|---|---|---|",
    ]
    for c in checks:
        icon = "✅ PASS" if c["status"] == "PASS" else "❌ FAIL"
        lines.append(
            f"| `{c['check']}` | {icon} | `{c['expected']}` | `{c['actual']}` | {c['note']} |"
        )
    (out_dir / "qa_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return report
