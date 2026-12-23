"""Parser unificado para todos los reportes DIRCE (.xls y .xlsx) de aprobados/desaprobados.

Auto-descubre periodos dentro de `data/raw/actas_dirce/`
(incluyendo futuros archivos de `26-2` cuando se agreguen) y maneja las 5 variantes de esquema.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import openpyxl
import pandas as pd
import xlrd

import config
from src.utils_normalize import (
    is_verano,
    norm_codcur,
    norm_especialidad,
    norm_key_text,
    norm_nombre_curso,
    norm_periodo,
    norm_seccion,
    periodo_sort_key,
    to_int_safe,
)


def _read_sheet_matrix(path: Path) -> list[tuple[str, list[list[object]]]]:
    """Lee todas las hojas de un .xls o .xlsx como matrices de valores crudos."""
    ext = path.suffix.lower()
    sheets: list[tuple[str, list[list[object]]]] = []
    if ext == ".xls":
        wb = xlrd.open_workbook(str(path), formatting_info=False)
        for sh in wb.sheets():
            mat = [[sh.cell_value(r, c) for c in range(sh.ncols)] for r in range(sh.nrows)]
            sheets.append((sh.name, mat))
    elif ext == ".xlsx":
        wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
        try:
            for name in wb.sheetnames:
                ws = wb[name]
                mat = [list(row) for row in ws.iter_rows(values_only=True)]
                sheets.append((name, mat))
        finally:
            wb.close()
    return sheets


def _find_header_and_cols(mat: list[list[object]]) -> tuple[Optional[int], dict[str, int]]:
    """Detecta automáticamente la fila de cabecera y los índices de columna."""
    for r_idx in range(min(20, len(mat))):
        row = mat[r_idx]
        normed = [norm_key_text(v) for v in row]
        # Buscar columna de código de curso
        cod_col = None
        for c_idx, txt in enumerate(normed):
            if txt in {"CODCUR", "CURSOS", "COD. CURSO", "CODIGO"}:
                cod_col = c_idx
                break
        if cod_col is None:
            continue

        col_map: dict[str, int] = {"codcur": cod_col}
        for c_idx, txt in enumerate(normed):
            if c_idx == cod_col or not txt:
                continue
            if txt in {"CURSO", "NOMBRE", "NOMBRE DEL CURSO"} and "curso" not in col_map:
                col_map["curso"] = c_idx
            elif "SECC" in txt and "seccion" not in col_map:
                col_map["seccion"] = c_idx
            elif txt == "ESPECIALIDAD" and "esp_col" not in col_map:
                col_map["esp_col"] = c_idx
            elif txt in {"MATRICULADOS", "TOTAL"} and "matriculados" not in col_map:
                col_map["matriculados"] = c_idx
            elif "PARCIAL" in txt and "r_parcial" not in col_map:
                col_map["r_parcial"] = c_idx
            elif "R. TOTAL" in txt or "RETIRO TOTAL" in txt:
                col_map["r_total"] = c_idx
            elif "REG." in txt or txt == "CANT. REG":
                col_map["reg"] = c_idx
            elif ("APROB" in txt and "%" not in txt and "PORCENTAJE" not in txt) and "aprob" not in col_map:
                col_map["aprob"] = c_idx
            elif ("DESA" in txt and "%" not in txt and "PORCENTAJE" not in txt) and "desa" not in col_map:
                col_map["desa"] = c_idx

        if "seccion" in col_map and "matriculados" in col_map and "aprob" in col_map:
            return r_idx, col_map
    return None, {}


def _detect_especialidad(
    mat: list[list[object]], header_row: int, sheet_name: str, file_name: str
) -> str:
    """Detecta la especialidad desde el encabezado de hoja, nombre de hoja o archivo."""
    # 1. Buscar en filas superiores (ej. 'ESPECIALIDAD : INGENIERÍA INDUSTRIAL')
    for r_idx in range(header_row):
        row = mat[r_idx]
        for c_idx, val in enumerate(row):
            txt = norm_key_text(val)
            if "ESPECIALIDAD" in txt:
                # Buscar el valor en la misma celda tras ':' o en celdas siguientes no vacías
                if ":" in txt:
                    after = txt.split(":", 1)[1].strip()
                    if after:
                        esp = norm_especialidad(after)
                        if esp != "UNKNOWN":
                            return esp
                for nxt in row[c_idx + 1 :]:
                    ntxt = norm_key_text(nxt)
                    if ntxt:
                        esp = norm_especialidad(ntxt)
                        if esp != "UNKNOWN":
                            return esp
    # 2. Nombre de hoja (ej. 'I1', 'I2', 'I3')
    esp = norm_especialidad(sheet_name)
    if esp != "UNKNOWN":
        return esp
    # 3. Nombre de archivo (ej. 'actas_2026-1_i4.xls' o 'reporteCursosI4 (1).xls')
    m = re.search(r"(?:^|[^A-Z0-9])(I[1-4])(?:[^A-Z0-9]|$)", file_name.upper())
    if m:
        return m.group(1)
    m2 = re.search(r"CURSOS(I[1-4])", file_name.upper())
    if m2:
        return m2.group(1)
    if "TODAS" in file_name.upper():
        return "ALL"
    return "UNKNOWN"


def ingest_dirce_actas(actas_root: Path = config.ACTAS_ROOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Ingesta todos los archivos de aprobados/desaprobados en `actas_root`.

    Retorna:
      - `df_seccion`: granularidad `(periodo, especialidad, codcur, seccion, es_consolidado)`
      - `df_curso`: consolidado limpio por `(periodo, codcur)` sin doble conteo de `24-2`
    """
    records: list[dict[str, object]] = []

    files = sorted(
        p for p in actas_root.rglob("*") if p.is_file() and p.suffix.lower() in {".xls", ".xlsx"}
    )

    for path in files:
        # Detectar periodo desde carpeta padre o nombre de archivo
        periodo = norm_periodo(path.parent.name) or norm_periodo(path.name)
        if not periodo:
            continue
        verano = is_verano(periodo)
        es_consolidado_file = "TODAS" in path.name.upper() or (periodo == "24-3")

        sheets = _read_sheet_matrix(path)
        for sheet_name, mat in sheets:
            if not mat:
                continue
            hdr_row, cols = _find_header_and_cols(mat)
            if hdr_row is None:
                continue

            esp_sheet = _detect_especialidad(mat, hdr_row, sheet_name, path.name)
            es_consolidado = es_consolidado_file or (esp_sheet == "ALL")
            variante = (
                "DIRCE_TIC_XLSX"
                if path.suffix.lower() == ".xlsx"
                else ("DIRCE_VERANO" if verano else "DIRCE_REGULAR_XLS")
            )

            for r_idx in range(hdr_row + 1, len(mat)):
                row = mat[r_idx]
                if cols["codcur"] >= len(row):
                    continue
                codcur = norm_codcur(row[cols["codcur"]])
                if not codcur:
                    continue

                sec = norm_seccion(row[cols["seccion"]]) if cols["seccion"] < len(row) else None
                if not sec:
                    continue

                nombre = (
                    norm_nombre_curso(row[cols["curso"]])
                    if "curso" in cols and cols["curso"] < len(row)
                    else ""
                )
                esp_row = esp_sheet
                if "esp_col" in cols and cols["esp_col"] < len(row):
                    e_val = norm_especialidad(row[cols["esp_col"]])
                    if e_val != "UNKNOWN":
                        esp_row = e_val

                mat_n = to_int_safe(
                    row[cols["matriculados"]] if cols["matriculados"] < len(row) else None, 0
                )
                r_parc = (
                    to_int_safe(row[cols["r_parcial"]] if cols["r_parcial"] < len(row) else None, 0)
                    if "r_parcial" in cols
                    else None
                )
                r_tot = (
                    to_int_safe(row[cols["r_total"]] if cols["r_total"] < len(row) else None, 0)
                    if "r_total" in cols
                    else None
                )
                reg_n = (
                    to_int_safe(row[cols["reg"]] if cols["reg"] < len(row) else None, 0)
                    if "reg" in cols
                    else 0
                )
                aprob_n = to_int_safe(row[cols["aprob"]] if cols["aprob"] < len(row) else None, 0)
                desa_raw = (
                    to_int_safe(row[cols["desa"]] if cols["desa"] < len(row) else None, 0)
                    if "desa" in cols
                    else 0
                )

                # Regla crítica #1: en verano DIRCE coloca desaprobados en CANT. REG.
                if verano and desa_raw == 0 and reg_n > 0:
                    desa_real = reg_n
                else:
                    desa_real = desa_raw + (reg_n if verano else 0)

                pct_aprob = round(aprob_n / mat_n, 6) if mat_n and mat_n > 0 else None
                pct_desa = round(desa_real / mat_n, 6) if mat_n and mat_n > 0 else None
                ret_total_calc = (
                    (r_parc or 0) + (r_tot or 0) if (r_parc is not None or r_tot is not None) else None
                )
                check_sum = aprob_n + desa_real + (ret_total_calc or 0)

                records.append(
                    {
                        "periodo": periodo,
                        "periodo_ord": periodo_sort_key(periodo),
                        "es_verano": verano,
                        "es_consolidado": es_consolidado,
                        "especialidad": esp_row,
                        "codcur": codcur,
                        "nombre_curso": nombre,
                        "seccion": sec,
                        "matriculados": mat_n,
                        "ret_parcial": r_parc,
                        "ret_total": r_tot,
                        "retiros_total": ret_total_calc,
                        "cant_reg_raw": reg_n,
                        "aprobados": aprob_n,
                        "desaprobados_raw": desa_raw,
                        "desaprobados_real": desa_real,
                        "pct_aprob_calc": pct_aprob,
                        "pct_desa_calc": pct_desa,
                        "balance_diff": mat_n - check_sum,
                        "variante_origen": variante,
                        "archivo_origen": str(path.relative_to(config.RAW_DIR)),
                    }
                )

    df_sec = pd.DataFrame(records)
    if df_sec.empty:
        return df_sec, pd.DataFrame()

    df_sec = df_sec.sort_values(
        ["periodo_ord", "es_consolidado", "especialidad", "codcur", "seccion"]
    ).reset_index(drop=True)

    # Construir tabla agregada por (periodo, codcur) SIN doble conteo de 24-2 consolidado
    # Regla: para cada periodo, si existen filas no consolidadas (I1..I4), usar esas; si no (24-3), usar consolidadas.
    periodos_con_detalle = set(df_sec.loc[~df_sec["es_consolidado"], "periodo"].unique())
    mask_valid = (~df_sec["es_consolidado"]) | (~df_sec["periodo"].isin(periodos_con_detalle))
    df_clean = df_sec.loc[mask_valid].copy()

    # Contar secciones únicas por (periodo, codcur)
    sec_counts = (
        df_clean.groupby(["periodo", "codcur"])["seccion"].nunique().rename("n_secciones").reset_index()
    )

    df_curso = (
        df_clean.groupby(["periodo", "periodo_ord", "es_verano", "codcur"], as_index=False)
        .agg(
            nombre_curso=("nombre_curso", "first"),
            matriculados=("matriculados", "sum"),
            aprobados=("aprobados", "sum"),
            desaprobados=("desaprobados_real", "sum"),
            retiros_total=("retiros_total", lambda s: s.sum(min_count=1)),
            n_especialidades=("especialidad", "nunique"),
            mat_i1=("matriculados", lambda s: s[df_clean.loc[s.index, "especialidad"] == "I1"].sum()),
            mat_i2=("matriculados", lambda s: s[df_clean.loc[s.index, "especialidad"] == "I2"].sum()),
            mat_i3=("matriculados", lambda s: s[df_clean.loc[s.index, "especialidad"] == "I3"].sum()),
            mat_i4=("matriculados", lambda s: s[df_clean.loc[s.index, "especialidad"] == "I4"].sum()),
        )
        .merge(sec_counts, on=["periodo", "codcur"], how="left")
    )
    df_curso["pct_aprob"] = (df_curso["aprobados"] / df_curso["matriculados"]).round(6)
    df_curso["pct_desa"] = (df_curso["desaprobados"] / df_curso["matriculados"]).round(6)
    df_curso["pct_retiro"] = (df_curso["retiros_total"] / df_curso["matriculados"]).round(6)
    df_curso = df_curso.sort_values(["periodo_ord", "codcur"]).reset_index(drop=True)

    return df_sec, df_curso
