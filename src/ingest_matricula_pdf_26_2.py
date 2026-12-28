"""Extractor y validador del Informe Oficial de Postmatrícula `2026-II` (PDF).

Lee `inputs_futuros/INFORME DE MATRICULA CURSO-SECCIÓN 2026-II.pdf` (`07/09/2026`, 65 páginas),
verifica la integridad y completitud con 8 checks automáticos, descarta todo dato personal
(nombre, DNI, celular, correo) y genera 3 tablas agregadas anónimas:
- `fact_matricula_26_2_seccion_esp`: conteo exacto por `(codcur, seccion, especialidad)`.
- `dim_matricula_26_2_resumen_esp`: resumen por especialidad (`I1..I4`).
- `qa_conciliacion_matricula_26_2`: cruce sección por sección PDF (`07/09`) vs. vacantes (`24/09`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

import config
from src.utils_normalize import norm_codcur, norm_seccion

_CUR_RE = re.compile(r"\b([A-Z]{2,3}\d{2,3})([A-Z])\s*\((\d+)\)\(([A-Z0-9]+)\)")
_ROW_RE = re.compile(r"^(\d+)\s+([A-Z0-9]+)\s+(I[1-4])\s+(.*)$")
_TCRED_RE = re.compile(r"(\d+)\s*(\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}:\d{2})\s*$")
_FOOTER_RE = re.compile(r"Total de Alumnos\s*:\s*(\d+)")
_IMPR_RE = re.compile(r"Impresion\s*:\s*(\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}:\d{2})")
_HEADER_PREFIXES = (
    "UNIVERSIDAD",
    "DIRECCIÓN",
    "DIRECCION",
    "Impresion",
    "Pagina",
    "INFORME",
    "2026-II",
    "FACULTAD",
    "ESPECIALIDAD",
    "N°",
    "___",
    "Total de Alumnos",
)


def _write_qa_reports(
    qa_report: dict[str, object],
    df_res: pd.DataFrame,
    df_conc: pd.DataFrame,
    df_sec_esp: pd.DataFrame,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validacion_matricula_26_2_pdf.json").write_text(
        json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Validación de Extracción — Informe de Postmatrícula `2026-II` (PDF)",
        "",
        f"- **Archivo fuente:** `{qa_report['archivo_fuente']}`",
        f"- **Fecha de impresión del reporte:** `{qa_report['fecha_impresion']}`",
        f"- **Páginas analizadas:** `{qa_report['paginas']}`",
        f"- **Alumnos únicos extraídos:** `{qa_report['alumnos_unicos']:,}` (pie PDF: `{qa_report['total_pie_pdf']:,}`)",
        f"- **Matrículas-curso extraídas:** `{qa_report['matriculas_curso_total']:,}` (`{qa_report['cursos_unicos']}` cursos / `{qa_report['secciones_unicas']}` secciones)",
        f"- **Checks QA:** **`{qa_report['passed']}/{qa_report['total_checks']} PASS`**",
        "> **Privacidad:** este proceso descarta nombres, DNIs, celulares y correos; solo almacena conteos agregados por `(codcur, seccion, especialidad)`.",
        "",
        "## 1. Checks Automáticos de Limpieza y Completitud",
        "",
        "| Check | Estado | Esperado | Actual | Nota |",
        "|---|:---:|---|---|---|",
    ]
    for chk in qa_report["checks"]:
        icon = "✅ PASS" if chk["status"] == "PASS" else "❌ FAIL"
        lines.append(
            f"| `{chk['check']}` | {icon} | `{chk['expected']}` | `{chk['actual']}` | {chk['note']} |"
        )

    lines.extend([
        "",
        "## 2. Resumen Real por Especialidad (`I1..I4`, corte `07/09/2026`)",
        "",
        "| Especialidad | Alumnos únicos | Matrículas-curso | Cursos prom./alum. | Créditos prom./alum. |",
        "|---|---:|---:|---:|---:|",
    ])
    for _, r in df_res.iterrows():
        lines.append(
            f"| **`{r['especialidad']}`** | {int(r['alumnos_unicos_pdf']):,} | {int(r['matriculas_curso_pdf']):,} | "
            f"{float(r['cursos_promedio']):.2f} | {float(r['creditos_promedio']):.2f} |"
        )
    lines.append(
        f"| **TOTAL** | **{int(df_res['alumnos_unicos_pdf'].sum()):,}** | "
        f"**{int(df_res['matriculas_curso_pdf'].sum()):,}** | "
        f"{df_res['matriculas_curso_pdf'].sum() / max(1, df_res['alumnos_unicos_pdf'].sum()):.2f} | — |"
    )

    if not df_conc.empty:
        est_cnt = df_conc["estado_conciliacion"].value_counts().to_dict()
        tot_vac = int(df_conc["matriculados_vac_24sep"].sum())
        tot_pdf = int(df_conc["matriculados_pdf_07sep"].sum())
        lines.extend([
            "",
            "## 3. Conciliación PDF (`07/09/2026`) vs. Vacantes Consolidado (`24/09/2026`)",
            "",
            f"- **Total matrículas vacantes (`24/09`):** `{tot_vac:,}` vs. **PDF (`07/09`):** `{tot_pdf:,}` (diferencia neta = `{tot_vac - tot_pdf:+d}`, `{(tot_vac - tot_pdf)/max(1, tot_vac)*100:.2f}%` por rectificación/ampliación posterior).",
            f"- **Estados por sección (`{len(df_conc)}`):** `{est_cnt}`",
            "",
            "### Secciones presentes solo en un corte o con |diff| >= 5",
            "",
            "| Curso | Secc | Vacantes `24/09` | PDF `07/09` | Diff (PDF-Vac) | Estado |",
            "|---|---|---:|---:|---:|---|",
        ])
        interesting = df_conc[
            df_conc["estado_conciliacion"].isin(["SOLO_VAC_POST_07SEP", "SOLO_PDF_CERRADA_24SEP"])
            | (df_conc["diff_pdf_vs_vac"].abs() >= 5)
        ].sort_values(["estado_conciliacion", "diff_pdf_vs_vac"])
        for _, r in interesting.iterrows():
            lines.append(
                f"| `{r['codcur']}` | `{r['seccion']}` | {int(r['matriculados_vac_24sep'])} | "
                f"{int(r['matriculados_pdf_07sep'])} | {int(r['diff_pdf_vs_vac']):+d} | `{r['estado_conciliacion']}` |"
            )

    key_gen = ["FB101", "BMA01", "BMA02", "BMA03", "BQU01", "BFI01", "FB305", "SI205", "SI405", "SI501", "BIC01", "IA001"]
    sub_k = df_sec_esp[df_sec_esp["codcur"].isin(key_gen)]
    if not sub_k.empty:
        piv = sub_k.pivot_table(
            index="codcur", columns="especialidad", values="matriculados_pdf", aggfunc="sum", fill_value=0
        )
        for e in config.ESPECIALIDADES:
            if e not in piv.columns:
                piv[e] = 0
        piv = piv[list(config.ESPECIALIDADES)]
        lines.extend([
            "",
            "## 4. Desglose Real por Carrera en Cursos Generales Clave (PDF `07/09/2026`)",
            "",
            "| Curso | I1 | I2 | I3 | I4 | Total PDF |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for cod in key_gen:
            if cod not in piv.index:
                continue
            row = piv.loc[cod]
            lines.append(
                f"| `{cod}` | {int(row['I1'])} | {int(row['I2'])} | {int(row['I3'])} | {int(row['I4'])} | **{int(row.sum())}** |"
            )

    (out_dir / "validacion_matricula_26_2_pdf.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ingest_matricula_pdf_26_2(
    pdf_path: Path = config.FILE_MATRICULA_PDF_26_2,
    df_vac: pd.DataFrame | None = None,
    qa_out_dir: Path = config.QA_DIR,
) -> dict[str, object]:
    """Extrae, valida (8 checks) y concilia el Informe de Postmatrícula `2026-II` (PDF)."""
    empty_res = {
        "tables": {
            "fact_matricula_26_2_seccion_esp": pd.DataFrame(),
            "dim_matricula_26_2_resumen_esp": pd.DataFrame(),
            "qa_conciliacion_matricula_26_2": pd.DataFrame(),
        },
        "qa": {
            "disponible": False,
            "total_checks": 0,
            "passed": 0,
            "failed": 0,
            "checks": [],
        },
    }
    if not pdf_path.exists():
        return empty_res

    reader = PdfReader(str(pdf_path))
    n_pages = len(reader.pages)

    student_rows: list[dict[str, object]] = []
    enroll_rows: list[dict[str, object]] = []
    unmatched_lines: list[tuple[int, str]] = []
    total_pie_pdf: int | None = None
    fecha_impresion: str = ""
    invalid_course_sec = 0

    for pi, page in enumerate(reader.pages, 1):
        txt = page.extract_text() or ""
        if not fecha_impresion:
            mi = _IMPR_RE.search(txt)
            if mi:
                fecha_impresion = mi.group(1)
        mf = _FOOTER_RE.search(txt)
        if mf:
            total_pie_pdf = int(mf.group(1))

        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith(_HEADER_PREFIXES):
                continue
            m = _ROW_RE.match(s)
            if not m:
                unmatched_lines.append((pi, s[:120]))
                continue
            seq_n = int(m.group(1))
            cod_alu = m.group(2).strip().upper()
            esp = m.group(3).strip().upper()
            rest = m.group(4)

            mt = _TCRED_RE.search(rest)
            tcred = int(mt.group(1)) if mt else None

            courses = _CUR_RE.findall(rest)
            sum_cred = 0
            for raw_cod, raw_sec, raw_cr, _tipo in courses:
                cod = norm_codcur(raw_cod)
                sec = norm_seccion(raw_sec)
                cr = int(raw_cr)
                sum_cred += cr
                if not cod or not sec:
                    invalid_course_sec += 1
                    continue
                enroll_rows.append(
                    {
                        "cod_alu": cod_alu,
                        "especialidad": esp,
                        "codcur": cod,
                        "seccion": sec,
                        "creditos": cr,
                    }
                )

            student_rows.append(
                {
                    "n_seq": seq_n,
                    "cod_alu": cod_alu,
                    "especialidad": esp,
                    "n_cursos": len(courses),
                    "sum_cred": sum_cred,
                    "tcred_pdf": tcred,
                }
            )

    df_stu = pd.DataFrame(student_rows)
    df_enr = pd.DataFrame(enroll_rows)

    # 8 checks automáticos de limpieza y completitud
    n_stu = int(len(df_stu))
    seq_ok = (not df_stu.empty) and (df_stu["n_seq"].tolist() == list(range(1, n_stu + 1)))
    uniq_alu = int(df_stu["cod_alu"].nunique()) if not df_stu.empty else 0
    cred_ok_n = int((df_stu["sum_cred"] == df_stu["tcred_pdf"]).sum()) if not df_stu.empty else 0
    esps_valid_set = set(config.ESPECIALIDADES)
    esps_ok = (not df_stu.empty) and set(df_stu["especialidad"].unique()).issubset(esps_valid_set)
    dup_alu_cur = int(df_enr.duplicated(subset=["cod_alu", "codcur"]).sum()) if not df_enr.empty else 0

    checks: list[dict[str, object]] = []

    def add_chk(name: str, passed: bool, expected: object, actual: object, note: str = "") -> None:
        checks.append(
            {
                "check": name,
                "status": "PASS" if passed else "FAIL",
                "expected": expected,
                "actual": actual,
                "note": note,
            }
        )

    add_chk(
        "total_alumnos_vs_pie_pdf",
        total_pie_pdf is not None and n_stu == total_pie_pdf,
        total_pie_pdf,
        n_stu,
        f"paginas={n_pages}",
    )
    add_chk(
        "secuencia_numerica_continua",
        seq_ok,
        f"1..{n_stu} continua",
        "OK" if seq_ok else "HUECOS_O_DUPLICADOS",
    )
    add_chk(
        "lineas_no_parseadas_cero",
        len(unmatched_lines) == 0,
        0,
        len(unmatched_lines),
        "" if not unmatched_lines else f"ej={unmatched_lines[0]}",
    )
    add_chk(
        "codigos_alumno_unicos",
        uniq_alu == n_stu and n_stu > 0,
        n_stu,
        uniq_alu,
    )
    add_chk(
        "checksum_creditos_exacto",
        cred_ok_n == n_stu and n_stu > 0,
        f"{n_stu}/{n_stu}",
        f"{cred_ok_n}/{n_stu}",
        "Verifica sum(creditos_cursos) == T.CRED en cada alumno",
    )
    add_chk(
        "especialidades_validas",
        esps_ok and {"I1", "I2", "I3", "I4"}.issubset(set(df_stu["especialidad"].unique())),
        "100% en I1..I4",
        sorted(df_stu["especialidad"].unique().tolist()) if not df_stu.empty else [],
    )
    add_chk(
        "sin_duplicados_alumno_curso",
        dup_alu_cur == 0,
        0,
        dup_alu_cur,
    )
    add_chk(
        "codigos_curso_y_seccion_validos",
        invalid_course_sec == 0,
        0,
        invalid_course_sec,
    )

    # Tabla 1: Resumen anónimo por especialidad
    df_res = (
        df_stu.groupby("especialidad", as_index=False)
        .agg(
            alumnos_unicos_pdf=("cod_alu", "nunique"),
            matriculas_curso_pdf=("n_cursos", "sum"),
            cursos_promedio=("n_cursos", "mean"),
            creditos_promedio=("sum_cred", "mean"),
        )
        .sort_values("especialidad")
        .reset_index(drop=True)
    )
    df_res["cursos_promedio"] = df_res["cursos_promedio"].round(2)
    df_res["creditos_promedio"] = df_res["creditos_promedio"].round(2)
    df_res["fecha_impresion_pdf"] = fecha_impresion

    # Tabla 2: Granularidad (periodo, codcur, seccion, especialidad) sin PII
    df_sec_esp = (
        df_enr.groupby(["codcur", "seccion", "especialidad"], as_index=False)
        .agg(
            matriculados_pdf=("cod_alu", "count"),
            creditos=("creditos", "first"),
        )
    )
    sec_tot = (
        df_sec_esp.groupby(["codcur", "seccion"], as_index=False)
        .agg(
            mat_seccion_pdf=("matriculados_pdf", "sum"),
            n_esp_en_seccion_pdf=("especialidad", "nunique"),
        )
    )
    df_sec_esp = df_sec_esp.merge(sec_tot, on=["codcur", "seccion"], how="left")
    df_sec_esp["share_esp_en_seccion_pdf"] = (
        df_sec_esp["matriculados_pdf"] / df_sec_esp["mat_seccion_pdf"]
    ).round(6)
    df_sec_esp.insert(0, "periodo", "26-2")
    df_sec_esp = df_sec_esp[
        [
            "periodo", "codcur", "seccion", "especialidad",
            "matriculados_pdf", "creditos", "mat_seccion_pdf",
            "share_esp_en_seccion_pdf", "n_esp_en_seccion_pdf",
        ]
    ].sort_values(["codcur", "seccion", "especialidad"]).reset_index(drop=True)

    # Tabla 3: Conciliación PDF (07/09) vs. vacantes_2026-2_consolidado (24/09)
    df_conc = pd.DataFrame()
    if df_vac is not None and not df_vac.empty:
        v262 = df_vac[df_vac["periodo"] == "26-2"][["codcur", "seccion", "matriculados"]].copy()
        v262["matriculados_vac_24sep"] = v262["matriculados"].fillna(0).astype(int)
        pdf_sec = sec_tot[["codcur", "seccion", "mat_seccion_pdf"]].rename(
            columns={"mat_seccion_pdf": "matriculados_pdf_07sep"}
        )
        df_conc = v262[["codcur", "seccion", "matriculados_vac_24sep"]].merge(
            pdf_sec, on=["codcur", "seccion"], how="outer"
        )
        df_conc["matriculados_vac_24sep"] = df_conc["matriculados_vac_24sep"].fillna(0).astype(int)
        df_conc["matriculados_pdf_07sep"] = df_conc["matriculados_pdf_07sep"].fillna(0).astype(int)
        df_conc["diff_pdf_vs_vac"] = df_conc["matriculados_pdf_07sep"] - df_conc["matriculados_vac_24sep"]

        def _estado(row: pd.Series) -> str:
            mv = int(row["matriculados_vac_24sep"])
            mp = int(row["matriculados_pdf_07sep"])
            if mv == 0 and mp == 0:
                return "CERO_EN_AMBOS"
            if mp == 0 and mv > 0:
                return "SOLO_VAC_POST_07SEP"
            if mv == 0 and mp > 0:
                return "SOLO_PDF_CERRADA_24SEP"
            if mv == mp:
                return "EXACTO"
            return "AJUSTE_TARDIO"

        df_conc["estado_conciliacion"] = df_conc.apply(_estado, axis=1)
        df_conc = df_conc.sort_values(["codcur", "seccion"]).reset_index(drop=True)

    qa_report: dict[str, object] = {
        "disponible": True,
        "archivo_fuente": str(pdf_path.relative_to(config.BASE_DIR)).replace("\\", "/")
        if str(pdf_path).startswith(str(config.BASE_DIR))
        else pdf_path.name,
        "fecha_impresion": fecha_impresion,
        "paginas": n_pages,
        "total_pie_pdf": total_pie_pdf,
        "alumnos_unicos": uniq_alu,
        "matriculas_curso_total": int(len(df_enr)),
        "cursos_unicos": int(df_sec_esp["codcur"].nunique()),
        "secciones_unicas": int(len(sec_tot)),
        "checksum_creditos_ok": cred_ok_n,
        "lineas_no_parseadas": len(unmatched_lines),
        "total_checks": len(checks),
        "passed": sum(1 for c in checks if c["status"] == "PASS"),
        "failed": sum(1 for c in checks if c["status"] == "FAIL"),
        "checks": checks,
    }

    _write_qa_reports(qa_report, df_res, df_conc, df_sec_esp, qa_out_dir)

    return {
        "tables": {
            "fact_matricula_26_2_seccion_esp": df_sec_esp,
            "dim_matricula_26_2_resumen_esp": df_res,
            "qa_conciliacion_matricula_26_2": df_conc,
        },
        "qa": qa_report,
    }
