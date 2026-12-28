"""Validación automática (QA) y reconciliación del pipeline ETL."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

import config
from src.utils_normalize import norm_key_text


def _jaccard_tokens(a: object, b: object) -> float:
    ta = {w for w in norm_key_text(a).split() if len(w) > 2}
    tb = {w for w in norm_key_text(b).split() if len(w) > 2}
    if not ta or not tb:
        return 1.0
    return len(ta & tb) / len(ta | tb)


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

    # 7b. Cobertura de cargas docentes y cruce con actas
    df_cd = tables.get("fact_carga_docentes", pd.DataFrame())
    df_da = tables.get("fact_docente_seccion_actas", pd.DataFrame())
    cd_262 = df_cd[df_cd["periodo"] == "26-2"] if not df_cd.empty else pd.DataFrame()
    add_check(
        "docentes_cobertura_26_2",
        len(cd_262) >= 355,
        ">= 355 secciones de 377",
        len(cd_262),
        f"placeholders={int(cd_262['es_placeholder'].sum()) if not cd_262.empty else 0}, profs_unicos={cd_262['docente_id'].nunique() if not cd_262.empty else 0}",
    )
    da_valid = (
        df_da[(~df_da["es_placeholder"]) & df_da["docente_id"].notna()]
        if not df_da.empty
        else pd.DataFrame()
    )
    add_check(
        "docentes_cruce_historico_actas",
        len(da_valid) >= 1300,
        ">= 1300 secciones con docente e historial",
        len(da_valid),
        f"periodos={sorted(da_valid['periodo'].unique().tolist()) if not da_valid.empty else []}",
    )

    df_da_esp = tables.get("fact_docente_seccion_esp_actas", pd.DataFrame())
    da_esp_valid = (
        df_da_esp[(~df_da_esp["es_placeholder"]) & df_da_esp["docente_id"].notna()]
        if not df_da_esp.empty
        else pd.DataFrame()
    )
    esps_da = set(da_esp_valid["especialidad"].unique()) if not da_esp_valid.empty else set()
    bal_ok = False
    bal_note = ""
    if not df_da_esp.empty and not df_da.empty:
        reg_det = df_da_esp[~df_da_esp["es_verano"]]
        sum_esp = (
            reg_det.groupby(["periodo", "codcur", "seccion"], as_index=False)["matriculados"]
            .sum()
            .rename(columns={"matriculados": "mat_esp_sum"})
        )
        chk_m = sum_esp.merge(
            df_da[["periodo", "codcur", "seccion", "matriculados"]],
            on=["periodo", "codcur", "seccion"],
            how="inner",
        )
        n_mismatch = int((chk_m["mat_esp_sum"] != chk_m["matriculados"]).sum())
        bal_ok = (len(chk_m) > 0) and (n_mismatch == 0)
        bal_note = f"esps={sorted(esps_da)}, secciones_reconciliadas={len(chk_m)}, mismatch={n_mismatch}"
    add_check(
        "docentes_cruce_especialidad_seccion",
        len(da_esp_valid) >= 2200 and {"I1", "I2", "I3", "I4"}.issubset(esps_da) and bal_ok,
        ">= 2200 filas, I1..I4, balance exacto vs seccion",
        len(da_esp_valid),
        bal_note,
    )

    # 7b-bis. Matrícula real por carrera 2026-II (PDF oficial de postmatrícula)
    df_mpdf = tables.get("fact_matricula_26_2_seccion_esp", pd.DataFrame())
    df_mres = tables.get("dim_matricula_26_2_resumen_esp", pd.DataFrame())
    mpdf_qa_path = out_dir / "validacion_matricula_26_2_pdf.json"
    mpdf_ok = False
    mpdf_note = "PDF no cargado"
    mpdf_actual = "0/0"
    if not df_mpdf.empty and not df_mres.empty and mpdf_qa_path.exists():
        mqa = json.loads(mpdf_qa_path.read_text(encoding="utf-8"))
        n_alu = int(df_mres["alumnos_unicos_pdf"].sum())
        n_mat = int(df_mpdf["matriculados_pdf"].sum())
        esps_m = set(df_mres["especialidad"].unique())
        mpdf_ok = (
            mqa.get("passed") == mqa.get("total_checks")
            and n_alu == 2008
            and n_mat == 11306
            and {"I1", "I2", "I3", "I4"}.issubset(esps_m)
        )
        mpdf_actual = f"{n_alu} alum / {n_mat} mat"
        mpdf_note = f"pdf_checks={mqa.get('passed')}/{mqa.get('total_checks')}, checksum={mqa.get('checksum_creditos_ok')}/{n_alu}"
    add_check(
        "matricula_26_2_pdf_completa",
        mpdf_ok,
        "2008 alum / 11306 mat, 8/8 checks PDF",
        mpdf_actual,
        mpdf_note,
    )

    # 7c. Planes de estudio PDF y equivalencias de malla
    df_pl = tables.get("dim_planes_estudio", pd.DataFrame())
    df_eq = tables.get("dim_equivalencias", pd.DataFrame())
    esps_pl = set(df_pl["especialidad"].unique()) if not df_pl.empty else set()
    add_check(
        "planes_estudio_4_especialidades",
        {"I1", "I2", "I3", "I4"}.issubset(esps_pl) and len(df_pl) >= 220,
        "I1..I4 y >= 220 filas",
        f"{sorted(esps_pl)} / {len(df_pl)} filas",
        f"cursos_unicos={df_pl['codcur'].nunique() if not df_pl.empty else 0}",
    )
    eq_pairs = (
        set(zip(df_eq["codcur_nuevo"], df_eq["codcur_antiguo"])) if not df_eq.empty else set()
    )
    req_eq = {("SI121", "SI101"), ("SI421", "SI607"), ("SI422", "SI203"), ("SI422", "SI301"), ("GE606", "GE704")}
    falt_eq = sorted(req_eq - eq_pairs)
    add_check(
        "equivalencias_malla_clave",
        len(falt_eq) == 0,
        "SI121/SI421/SI422/GE606 presentes",
        f"{len(eq_pairs)} pares (faltan={len(falt_eq)})",
        "" if not falt_eq else f"faltan={falt_eq}",
    )

    # 7d. Integridad y limpieza de planes PDF y vacantes 26-2 (cero colisiones de código y cero artefactos OCR)
    df_dim = tables.get("dim_cursos", pd.DataFrame())
    df_corr_pl = tables.get("qa_correcciones_planes", pd.DataFrame())
    canon_names = (
        pd.concat(
            [
                df_actas_cur[["codcur", "nombre_curso"]].drop_duplicates("codcur"),
                v262[["codcur", "nombre_curso"]].drop_duplicates("codcur"),
            ],
            ignore_index=True,
        )
        .drop_duplicates("codcur")
        .set_index("codcur")["nombre_curso"]
        .to_dict()
    )
    colisiones: list[str] = []
    if not df_pl.empty:
        for _, r in df_pl.iterrows():
            c = r["codcur"]
            if c in canon_names and _jaccard_tokens(r["nombre"], canon_names[c]) == 0.0:
                colisiones.append(f"{r['especialidad']}:{c}({r['nombre']} vs {canon_names[c]})")
    add_check(
        "planes_sin_colision_codigo",
        len(colisiones) == 0,
        0,
        len(colisiones),
        f"correcciones_aplicadas={len(df_corr_pl)}" + ("" if not colisiones else f" | {colisiones}"),
    )

    si501_c3 = df_dim.loc[df_dim["codcur"] == "SI501", "ciclo_i3"].iloc[0] if (not df_dim.empty and (df_dim["codcur"] == "SI501").any()) else None
    si605_c3 = df_dim.loc[df_dim["codcur"] == "SI605", "ciclo_i3"].iloc[0] if (not df_dim.empty and (df_dim["codcur"] == "SI605").any()) else None
    add_check(
        "planes_i3_si501_corregido",
        pd.notna(si501_c3) and int(si501_c3) == 6 and pd.isna(si605_c3),
        "SI501.ciclo_i3=6 y SI605.ciclo_i3=NaN",
        f"SI501={si501_c3}, SI605={si605_c3}",
        "Verifica corrección de colisión SI605->SI501 en Plan I3",
    )

    # 7e. Verificación de cambios curriculares no documentados en I3 (CND-001 y CND-002)
    def _dim_ciclo_i3(code: str) -> object:
        if df_dim.empty or not (df_dim["codcur"] == code).any():
            return None
        return df_dim.loc[df_dim["codcur"] == code, "ciclo_i3"].iloc[0]

    sw601_c3 = _dim_ciclo_i3("SW601")
    sw401_c3 = _dim_ciclo_i3("SW401")
    si405_c3 = _dim_ciclo_i3("SI405")
    pl_i3 = df_pl[df_pl["especialidad"] == "I3"] if not df_pl.empty else pd.DataFrame()
    orphan_sw401 = (
        int(((pl_i3["prereq_1"] == "SW401") | (pl_i3["prereq_2"] == "SW401")).sum())
        if not pl_i3.empty
        else 0
    )
    add_check(
        "cambios_no_documentados_i3",
        pd.isna(sw601_c3) and pd.isna(sw401_c3) and pd.notna(si405_c3) and int(si405_c3) == 4 and orphan_sw401 == 0,
        "SW601=NaN, SW401=NaN, SI405=4, prereq_SW401=0",
        f"SW601={sw601_c3}, SW401={sw401_c3}, SI405={si405_c3}, prereq_SW401={orphan_sw401}",
        "CND-001 (elim. SW601) y CND-002 (SW401->SI405 + prereqs SI505/SW505)",
    )

    # 7f. Regla canónica global: SI501 = IO I, SI601 = IO II (con prereq_1=SI501)
    si501_nom = str(df_dim.loc[df_dim["codcur"] == "SI501", "nombre_norm"].iloc[0]) if (not df_dim.empty and (df_dim["codcur"] == "SI501").any()) else ""
    si601_nom = str(df_dim.loc[df_dim["codcur"] == "SI601", "nombre_norm"].iloc[0]) if (not df_dim.empty and (df_dim["codcur"] == "SI601").any()) else ""
    si601_pre = str(df_dim.loc[df_dim["codcur"] == "SI601", "prereq_1"].iloc[0]) if (not df_dim.empty and (df_dim["codcur"] == "SI601").any()) else ""
    io_ok = (
        "OPERACIONES I" in norm_key_text(si501_nom)
        and "OPERACIONES II" not in norm_key_text(si501_nom)
        and "OPERACIONES II" in norm_key_text(si601_nom)
        and si601_pre == "SI501"
    )
    add_check(
        "si501_si601_mapeo_canonico",
        io_ok,
        "SI501=IO I, SI601=IO II (prereq=SI501)",
        f"SI501='{si501_nom}', SI601='{si601_nom}' (prereq={si601_pre})",
        "CND-003: evita confusión por errata tipográfica en plan de estudios I3",
    )

    ocr_pat = re.compile(r"\bDEREC\s+HOS\b|\bSISTEMA\s+S\b|\bVERFICACION\b|CAMBIOS DE$|\([^)]+$")
    bad_v262 = [
        f"{c}:{n}"
        for c, n in v262[["codcur", "nombre_curso"]].drop_duplicates("codcur").itertuples(index=False)
        if ocr_pat.search(str(n))
    ]
    bad_dim = [
        f"{c}:{n}"
        for c, n in df_dim[["codcur", "nombre_norm"]].itertuples(index=False)
        if ocr_pat.search(str(n))
    ]
    add_check(
        "vacantes_26_2_nombres_limpios",
        len(bad_v262) == 0 and len(bad_dim) == 0,
        "0 artefactos OCR/truncamiento",
        f"vac26_2={len(bad_v262)}, dim_cursos={len(bad_dim)}",
        "" if not (bad_v262 or bad_dim) else f"ej={(bad_v262 + bad_dim)[:3]}",
    )

    # Reporte dedicado de limpieza de archivos nuevos
    ph_262 = int(cd_262["es_placeholder"].sum()) if not cd_262.empty else 0
    limp_lines = [
        "# Reporte de Limpieza — Archivos Nuevos (`planes_estudio`, `cargas_horarias`, `vacantes_2026-2_consolidado.md`)",
        "",
        "## 1. Correcciones de Códigos en Planes de Estudio PDF (`qa_correcciones_planes`)",
        "",
    ]
    if not df_corr_pl.empty:
        limp_lines.append("| Fuente | Esp. | Campo | Original | Corregido | Curso | Motivo |")
        limp_lines.append("|---|---:|---|---|---|---|---|")
        for _, r in df_corr_pl.iterrows():
            limp_lines.append(
                f"| `{r['fuente']}` | `{r['especialidad']}` | `{r['campo']}` | "
                f"`{r['valor_original']}` | `{r['valor_corregido']}` | {r['nombre_curso']} | {r['motivo']} |"
            )
    else:
        limp_lines.append("_Sin correcciones de código aplicadas._")
    limp_lines.extend(
        [
            "",
            "## 2. Limpieza de `vacantes_2026-2_consolidado.md`",
            f"- **Secciones duplicadas removidas (`qa_duplicados_26_2`):** `{len(df_dups_26_2)}` filas repetidas eliminadas → `{len(v262)}` secciones únicas (`{v262['codcur'].nunique()}` cursos, `{int(v262['matriculados'].sum()):,}` matrículas-curso).",
            f"- **Reglas OCR / salto de línea / truncamiento aplicadas (`config.COURSE_NAME_CORRECTIONS`):** `{len(config.COURSE_NAME_CORRECTIONS)}` reglas activas (`DEREC HOS -> DERECHOS`, `SISTEMA S -> SISTEMAS`, `VERFICACION -> VERIFICACION`, cierre de `SW701`/`SW707`).",
            f"- **Artefactos residuales:** `{len(bad_v262)}` en `26-2` y `{len(bad_dim)}` en `dim_cursos`.",
            "",
            "## 3. Limpieza de `cargas_horarias/` (`fact_carga_docentes`)",
            f"- **Secciones 26-2 cubiertas:** `{len(cd_262)}` secciones (`{cd_262['docente_id'].nunique() if not cd_262.empty else 0}` docentes únicos, `{ph_262}` placeholders `NN`/`SOLO PARA PC` aislados).",
            f"- **Cruce histórico docente ↔ actas DIRCE:** `{len(da_valid):,}` secciones válidas (DNIs corruptos de `25-3` ignorados automáticamente por `trust_dni`).",
            "",
        ]
    )
    (out_dir / "limpieza_nuevos_archivos.md").write_text("\n".join(limp_lines), encoding="utf-8")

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
