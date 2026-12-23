"""Parsers de vacantes, cargas horarias y reportes PDF/MD (25-2, 25-3 y 26-2)."""

from __future__ import annotations

import re
from pathlib import Path

import openpyxl
import pandas as pd
import pypdf

import config
from src.utils_normalize import (
    norm_codcur,
    norm_especialidad,
    norm_excel_hour,
    norm_nombre_curso,
    norm_seccion,
    periodo_sort_key,
    to_int_safe,
)


def parse_vacantes_26_2(
    md_path: Path = config.FILE_VACANTES_26_2_MD,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Parsea `vacantes_2026-2_consolidado.md`, desduplica las 24 secciones duplicadas
    y extrae el resumen de alumnos únicos por especialidad.

    Retorna: (df_vacantes_dedup, df_duplicados_qa, df_resumen_esp)
    """
    text = md_path.read_text(encoding="utf-8")
    raw_rows: list[dict[str, object]] = []
    esp_rows: list[dict[str, object]] = []

    for line in text.splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        # Filas de datos de secciones empiezan con | <numero> |
        if re.match(r"^\|\s*\d+\s*\|", line):
            parts = [
                p.strip() for p in re.sub(r"<br>", "|", line).strip("|").split("|") if p.strip() != ""
            ]
            if len(parts) < 5:
                continue
            idx = int(parts[0])
            m_cod = re.search(r"\b([A-Z]{2,3}\d{2,3})\b", line)
            if not m_cod:
                continue
            codcur = m_cod.group(1)
            sec = norm_seccion(parts[-3])
            vac = to_int_safe(parts[-2])
            mat = to_int_safe(parts[-1])
            # Reconstruir nombre limpiando el código y la sección
            mid = " ".join(parts[1:-3])
            mid = re.sub(rf"^{codcur}\s*", "", mid).strip()
            nombre = norm_nombre_curso(mid)
            raw_rows.append(
                {
                    "periodo": "26-2",
                    "periodo_ord": periodo_sort_key("26-2"),
                    "es_verano": False,
                    "row_num_pdf": idx,
                    "codcur": codcur,
                    "nombre_curso": nombre,
                    "seccion": sec,
                    "vacantes": vac,
                    "matriculados": mat,
                    "retirados": None,
                    "sist_eval": None,
                    "fuente": md_path.name,
                }
            )
        else:
            # Tabla final de matriculados por especialidad
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) == 2 and parts[1].isdigit():
                esp_raw, cnt = parts[0], int(parts[1])
                if "TOTAL" not in esp_raw.upper():
                    esp_rows.append(
                        {
                            "periodo": "26-2",
                            "especialidad": norm_especialidad(esp_raw),
                            "especialidad_raw": esp_raw,
                            "total_alumnos_unicos": cnt,
                            "fuente": md_path.name,
                        }
                    )

    df_raw = pd.DataFrame(raw_rows)
    # Identificar duplicados exactos por (codcur, seccion)
    dup_mask = df_raw.duplicated(subset=["codcur", "seccion"], keep="first")
    df_dups = df_raw.loc[dup_mask].copy().reset_index(drop=True)
    df_dedup = df_raw.loc[~dup_mask].copy().reset_index(drop=True)
    df_dedup["ratio_ocupacion"] = (df_dedup["matriculados"] / df_dedup["vacantes"]).round(4)
    df_dedup["censurado_flag"] = df_dedup["matriculados"] >= df_dedup["vacantes"]

    return df_dedup, df_dups, pd.DataFrame(esp_rows)


def parse_vacantes_25_2_pdf(
    pdf_path: Path = config.FILE_VACANTES_25_2_PDF,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parsea `vacantes_matriculados_2025-2.pdf` (vacantes, matriculados, retiros, SISEVA)."""
    reader = pypdf.PdfReader(str(pdf_path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)

    rows: list[dict[str, object]] = []
    esp_rows: list[dict[str, object]] = []

    for line in text.splitlines():
        s = line.strip()
        m = re.match(
            r"^([A-Z]{2,3}\d{2,3})\s+(.+?)\s+([A-Z])\s+(\d+)\s+(\d+)\s+(\d+)\s+([A-Z])$", s
        )
        if m:
            cod, nom, sec, vac, mat, ret, se = m.groups()
            vac_i, mat_i, ret_i = int(vac), int(mat), int(ret)
            rows.append(
                {
                    "periodo": "25-2",
                    "periodo_ord": periodo_sort_key("25-2"),
                    "es_verano": False,
                    "row_num_pdf": len(rows) + 1,
                    "codcur": cod,
                    "nombre_curso": norm_nombre_curso(nom),
                    "seccion": sec,
                    "vacantes": vac_i,
                    "matriculados": mat_i,
                    "retirados": ret_i,
                    "sist_eval": se,
                    "ratio_ocupacion": round(mat_i / vac_i, 4) if vac_i > 0 else None,
                    "censurado_flag": mat_i >= vac_i,
                    "fuente": pdf_path.name,
                }
            )
            continue

        m_esp = re.match(r"^(INGENIER[ÍI]A.+?)\s+(\d+)$", s.upper())
        if m_esp:
            esp_raw, cnt = m_esp.groups()
            esp_rows.append(
                {
                    "periodo": "25-2",
                    "especialidad": norm_especialidad(esp_raw),
                    "especialidad_raw": esp_raw,
                    "total_alumnos_unicos": int(cnt),
                    "fuente": pdf_path.name,
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(esp_rows)


def parse_carga_25_3(
    carga_path: Path = config.FILE_CARGA_25_3,
    oera_path: Path = config.FILE_OERA_25_3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parsea `carga_horaria_2025-3_consolidada.xlsx` y valida contra `horarios_siga_oera_2025-3.xlsx`.
    Retorna: (df_vacantes_25_3, df_horarios_25_3)
    """
    wb = openpyxl.load_workbook(str(carga_path), data_only=True)
    ws = wb["Hoja1"]

    # Desempaquetar celdas combinadas para Vacantes (col L=12) y Docente (col E=5)
    merged_vals: dict[tuple[int, int], object] = {}
    for rng in ws.merged_cells.ranges:
        top_val = ws.cell(rng.min_row, rng.min_col).value
        for r in range(rng.min_row, rng.max_row + 1):
            for c in range(rng.min_col, rng.max_col + 1):
                merged_vals[(r, c)] = top_val

    def cell_val(r: int, c: int) -> object:
        v = ws.cell(r, c).value
        return v if v is not None else merged_vals.get((r, c))

    horarios: list[dict[str, object]] = []
    for r in range(11, ws.max_row + 1):
        cod = norm_codcur(cell_val(r, 1))
        if not cod:
            continue
        sec = norm_seccion(cell_val(r, 3))
        horarios.append(
            {
                "periodo": "25-3",
                "codcur": cod,
                "nombre_curso": norm_nombre_curso(cell_val(r, 2)),
                "seccion": sec,
                "sist_eval": str(cell_val(r, 4)).strip() if cell_val(r, 4) else None,
                "docente": str(cell_val(r, 5)).strip() if cell_val(r, 5) else None,
                "tipo_clase": str(cell_val(r, 6)).strip().upper() if cell_val(r, 6) else None,
                "aula": str(cell_val(r, 7)).strip().upper() if cell_val(r, 7) else None,
                "dia": str(cell_val(r, 8)).strip().upper() if cell_val(r, 8) else None,
                "hora_inicio": norm_excel_hour(cell_val(r, 9)),
                "hora_final": norm_excel_hour(cell_val(r, 10)),
                "vacantes": to_int_safe(cell_val(r, 12)),
                "fuente": carga_path.name,
            }
        )
    wb.close()

    df_hor = pd.DataFrame(horarios)

    # Cruzar con OERA para bandera de registro oficial
    wb_o = openpyxl.load_workbook(str(oera_path), data_only=True, read_only=True)
    ws_o = wb_o.active
    oera_keys: set[tuple[str, str]] = set()
    for idx, row in enumerate(ws_o.iter_rows(values_only=True), 1):
        if idx == 1 or not row or not row[0]:
            continue
        c = norm_codcur(row[0])
        s = norm_seccion(row[2]) if len(row) > 2 else None
        if c and s:
            oera_keys.add((c, s))
    wb_o.close()

    df_vac = (
        df_hor.groupby(["periodo", "codcur", "seccion"], as_index=False)
        .agg(
            nombre_curso=("nombre_curso", "first"),
            vacantes=("vacantes", "max"),
            sist_eval=("sist_eval", "first"),
            n_bloques_horarios=("dia", "count"),
        )
    )
    df_vac["periodo_ord"] = periodo_sort_key("25-3")
    df_vac["es_verano"] = True
    df_vac["registrado_oera"] = df_vac.apply(
        lambda r: (r["codcur"], r["seccion"]) in oera_keys, axis=1
    )
    df_vac["fuente"] = carga_path.name
    return df_vac, df_hor


def parse_carga_25_2(carga_path: Path = config.FILE_CARGA_25_2) -> pd.DataFrame:
    """Parsea `carga_horaria_2025-2_oficial.xlsx` a tabla de horarios limpia."""
    wb = openpyxl.load_workbook(str(carga_path), data_only=True, read_only=True)
    ws = wb["Hoja1"]
    rows: list[dict[str, object]] = []
    for idx, row in enumerate(ws.iter_rows(values_only=True), 1):
        if idx == 1 or not row or not row[0]:
            continue
        cod = norm_codcur(row[0])
        if not cod:
            continue
        rows.append(
            {
                "periodo": "25-2",
                "codcur": cod,
                "nombre_curso": norm_nombre_curso(row[1]),
                "seccion": norm_seccion(row[2]),
                "sist_eval": str(row[3]).strip() if row[3] else None,
                "docente": str(row[4]).strip() if row[4] else None,
                "tipo_clase": str(row[5]).strip().upper() if row[5] else None,
                "aula": str(row[6]).strip().upper() if row[6] else None,
                "dia": str(row[7]).strip().upper() if row[7] else None,
                "hora_inicio": norm_excel_hour(row[8]),
                "hora_final": norm_excel_hour(row[9]),
                "vacantes": to_int_safe(row[10]),
                "fuente": carga_path.name,
            }
        )
    wb.close()
    return pd.DataFrame(rows)


def ingest_vacantes_y_cargas() -> dict[str, pd.DataFrame]:
    """Ejecuta todos los parsers de vacantes, cargas y resúmenes de especialidad."""
    vac_26_2, dups_26_2, esp_26_2 = parse_vacantes_26_2()
    vac_25_2, esp_25_2 = parse_vacantes_25_2_pdf()
    vac_25_3, hor_25_3 = parse_carga_25_3()
    hor_25_2 = parse_carga_25_2()

    df_vac_all = pd.concat([vac_25_2, vac_25_3, vac_26_2], ignore_index=True)
    df_vac_all = df_vac_all.sort_values(["periodo_ord", "codcur", "seccion"]).reset_index(drop=True)

    df_hor_all = pd.concat([hor_25_2, hor_25_3], ignore_index=True)
    df_esp_all = pd.concat([esp_25_2, esp_26_2], ignore_index=True)

    return {
        "fact_vacantes_seccion": df_vac_all,
        "fact_horarios": df_hor_all,
        "dim_resumen_especialidad": df_esp_all,
        "qa_duplicados_26_2": dups_26_2,
    }
