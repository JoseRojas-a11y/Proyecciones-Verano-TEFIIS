"""Parsers del embudo completo de Verano 25-3 (Forms, Prioridad, Matriculados, Sondeo SW).

Incluye soporte extensible para futuros sondeos/pre-matrículas de Verano 26-3
ubicados en `inputs_futuros/`.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import Optional

import openpyxl
import pandas as pd

import config
from src.utils_normalize import (
    extract_codcur,
    norm_codcur,
    norm_codigo_uni,
    norm_especialidad,
    norm_key_text,
    norm_promedio,
    norm_seccion,
    to_int_safe,
)

EXCEL_EPOCH = datetime.datetime(1899, 12, 30)


def _parse_excel_timestamp(val: object) -> Optional[pd.Timestamp]:
    if val is None:
        return None
    if isinstance(val, (datetime.datetime, datetime.date)):
        return pd.Timestamp(val)
    try:
        f = float(val)
        return pd.Timestamp(EXCEL_EPOCH + datetime.timedelta(days=f))
    except (TypeError, ValueError):
        return pd.to_datetime(val, errors="coerce")


def _parse_course_sec_from_form(text: object) -> tuple[Optional[str], Optional[str]]:
    """Extrae (codcur, seccion) de cadenas tipo 'FB303 -Cálculo Multivariable - U'."""
    if text is None:
        return (None, None)
    s = str(text).strip()
    if not s or s == "-":
        return (None, None)
    cod = extract_codcur(s)
    m_sec = re.search(r"-\s*([A-Z])\s*$", s.upper())
    sec = m_sec.group(1) if m_sec else None
    return (cod, sec)


def parse_forms_verano_25_3(
    path: Path = config.FILE_FORMS_25_3, periodo: str = "25-3"
) -> pd.DataFrame:
    """
    Parsea la hoja maestra `Respuestas de formulario 1` de `forms_matricula_verano_2025-3.xlsx`
    y explota las solicitudes a formato largo (1 fila = 1 alumno × 1 curso solicitado).
    """
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    ws = wb["Respuestas de formulario 1"]

    records: list[dict[str, object]] = []
    for idx, row in enumerate(ws.iter_rows(values_only=True), 1):
        if idx == 1 or not row or row[9] is None:
            continue
        ts = _parse_excel_timestamp(row[0])
        n_caso = to_int_safe(row[1])
        ciclo_rel = to_int_safe(row[5])
        prom_val, prom_flag = norm_promedio(row[7])
        esp = norm_especialidad(row[8])
        cod_uni = norm_codigo_uni(row[9])
        n_cursos = to_int_safe(row[10], 1)

        # Columnas dinámicas según N° DE CURSOS:
        # 1 curso -> cols L(11)/M(12) ; 2 cursos -> cols N(13)/O(14) y P(15)/Q(16)
        pairs: list[tuple[int, object, object]] = []
        if n_cursos == 1:
            pairs.append((1, row[11] if len(row) > 11 else None, row[12] if len(row) > 12 else None))
        elif n_cursos == 2:
            pairs.append((1, row[13] if len(row) > 13 else None, row[14] if len(row) > 14 else None))
            pairs.append((2, row[15] if len(row) > 15 else None, row[16] if len(row) > 16 else None))
        else:
            for orden, (cc, cm) in enumerate([(11, 12), (13, 14), (15, 16)], 1):
                if len(row) > cc and row[cc]:
                    pairs.append((orden, row[cc], row[cm] if len(row) > cm else None))

        for orden, c_raw, m_raw in pairs:
            codcur, sec = _parse_course_sec_from_form(c_raw)
            motivo = str(m_raw).strip() if m_raw else None
            motivo_grupo = _classify_motivo(motivo)
            records.append(
                {
                    "periodo": periodo,
                    "n_caso_forms": n_caso,
                    "timestamp": ts,
                    "codigo_uni": cod_uni,
                    "especialidad": esp,
                    "ciclo_relativo": ciclo_rel,
                    "prom_ponderado": prom_val,
                    "prom_flag": prom_flag,
                    "n_cursos_solicitados": n_cursos,
                    "orden_curso": orden,
                    "codcur": codcur,
                    "seccion": sec,
                    "curso_raw": str(c_raw).strip() if c_raw else None,
                    "motivo": motivo,
                    "motivo_grupo": motivo_grupo,
                    "valido_curso": codcur is not None,
                }
            )
    wb.close()
    return pd.DataFrame(records)


def _classify_motivo(motivo: Optional[str]) -> str:
    s = norm_key_text(motivo)
    if "DESAPROB" in s:
        return "DESAPROBACION"
    if "NIVELAC" in s:
        return "NIVELACION"
    if "ADELANTO" in s:
        return "ADELANTO"
    if "REINCORP" in s:
        return "REINCORPORACION"
    return "OTRO"


def parse_matriculados_verano_25_3(
    path: Path = config.FILE_MATRICULADOS_25_3, periodo: str = "25-3"
) -> tuple[pd.DataFrame, list[str]]:
    """
    Parsea `alumnos_matriculados_2025-3_snapshot.xlsx` explotando los 172 alumnos
    con 2 cursos en la misma celda. Retorna (df_largo, lista_unparsed).
    """
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    ws = wb.active

    records: list[dict[str, object]] = []
    unparsed: list[str] = []
    pattern = re.compile(r"([A-Z]{2,3}\d{2,3})([A-Z])\s*\((\d+)\)\s*\(([A-Z])\)")

    for idx, row in enumerate(ws.iter_rows(values_only=True), 1):
        if idx < 8 or not row or not row[1]:
            continue
        cod_uni = norm_codigo_uni(row[1])
        esp = norm_especialidad(row[2])
        cs_text = str(row[3] or "").strip()
        t_cred = to_int_safe(row[4]) if len(row) > 4 else None

        matches = pattern.findall(cs_text)
        if not matches:
            unparsed.append(f"R{idx}:{cod_uni}:{cs_text}")
            continue

        leftover = pattern.sub("", cs_text).strip(" ,;\n\t")
        if leftover:
            unparsed.append(f"R{idx}:{cod_uni}:LEFTOVER={leftover}")

        for codcur, sec, cred, tipo in matches:
            records.append(
                {
                    "periodo": periodo,
                    "codigo_uni": cod_uni,
                    "especialidad": esp,
                    "codcur": codcur,
                    "seccion": sec,
                    "creditos_curso": int(cred),
                    "tipo_matricula": tipo,
                    "n_cursos_matriculados": len(matches),
                    "total_creditos_alumno": t_cred,
                }
            )
    wb.close()
    return pd.DataFrame(records), unparsed


def parse_prioridad_verano_25_3(
    path: Path = config.FILE_PRIORIDAD_25_3, periodo: str = "25-3"
) -> pd.DataFrame:
    """Parsea las 23 hojas de `prioridad_matricula_verano_2025-3.xlsx` detectando bloques verticales."""
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    records: list[dict[str, object]] = []

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        s_key = norm_key_text(sheet_name)
        cod_sheet, sec_sheet = config.PRIORIDAD_SHEET_MAP.get(s_key, (None, None))
        bloque_actual = "SIN_BLOQUE"

        for r_idx, row in enumerate(ws.iter_rows(values_only=True), 1):
            if not row:
                continue
            # Solo leer primeras 8 columnas (ignorar desbordes ej. S:X en ALGEBRA LINEAL - V)
            row8 = list(row[:8])
            col_b = norm_key_text(row8[1] if len(row8) > 1 else None)

            # Detectar cabeceras de bloque
            if "REINCORPORADOS" in col_b or "JALADOS 3" in col_b:
                bloque_actual = "P1_REINC_JALADOS_2_3"
                continue
            if col_b == "JALADOS 1 VEZ":
                bloque_actual = "P2_JALADOS_1"
                continue
            if col_b == "ADELANTO":
                bloque_actual = "P3_ADELANTO"
                continue
            if "CODIGO DE ESTUDIANTE" in col_b or col_b == "":
                continue

            cod_uni = norm_codigo_uni(row8[1])
            if not cod_uni or not re.match(r"^\d{8}[A-Z]$", cod_uni):
                continue

            n_caso = to_int_safe(row8[0])
            codcur = norm_codcur(row8[4] if len(row8) > 4 else None) or cod_sheet
            sec = norm_seccion(row8[6] if len(row8) > 6 else None) or sec_sheet
            nota_val, nota_flag = norm_promedio(row8[7] if len(row8) > 7 else None)

            records.append(
                {
                    "periodo": periodo,
                    "hoja_origen": sheet_name,
                    "bloque_prioridad": bloque_actual,
                    "n_caso_forms": n_caso,
                    "codigo_uni": cod_uni,
                    "codcur": codcur,
                    "seccion": sec,
                    "nota_ponderada": nota_val,
                    "nota_flag": nota_flag,
                }
            )
    wb.close()
    return pd.DataFrame(records)


def parse_sondeo_software_25_3(
    path: Path = config.FILE_SONDEO_SW_25_3, periodo: str = "25-3"
) -> pd.DataFrame:
    """Parsea el sondeo específico de Software 25-3 a formato largo (prioridades 1 y 2)."""
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    ws = wb["Respuestas de formulario 1"]

    records: list[dict[str, object]] = []
    for idx, row in enumerate(ws.iter_rows(values_only=True), 1):
        if idx == 1 or not row:
            continue
        ts = _parse_excel_timestamp(row[0])
        email = str(row[1]).strip().lower() if len(row) > 1 and row[1] else None
        cod_uni = norm_codigo_uni(row[4] if len(row) > 4 else None)
        ciclo_raw = str(row[10]).strip() if len(row) > 10 and row[10] else None
        ciclo_num = to_int_safe(re.sub(r"[^\d]", "", ciclo_raw)) if ciclo_raw else None

        for prio, (c_col, m_col) in [(1, (6, 7)), (2, (8, 9))]:
            c_raw = row[c_col] if len(row) > c_col else None
            m_raw = row[m_col] if len(row) > m_col else None
            if not c_raw:
                continue
            codcur = extract_codcur(c_raw)
            motivo = str(m_raw).strip() if m_raw else None
            records.append(
                {
                    "periodo": periodo,
                    "timestamp": ts,
                    "codigo_uni": cod_uni,
                    "email": email,
                    "especialidad": "I3",
                    "ciclo_relativo": ciclo_num,
                    "prioridad": prio,
                    "codcur": codcur,
                    "curso_raw": str(c_raw).strip(),
                    "motivo": motivo,
                    "motivo_grupo": _classify_motivo(motivo),
                    "fuente": path.name,
                }
            )
    wb.close()
    return pd.DataFrame(records)


def ingest_verano_25_3() -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Ejecuta todos los parsers del embudo de Verano 25-3."""
    df_forms = parse_forms_verano_25_3()
    df_mat, unparsed = parse_matriculados_verano_25_3()
    df_prio = parse_prioridad_verano_25_3()
    df_sw = parse_sondeo_software_25_3()

    return (
        {
            "fact_verano_solicitudes_25_3": df_forms,
            "fact_verano_matriculados_25_3": df_mat,
            "fact_verano_prioridad_25_3": df_prio,
            "fact_sondeo_sw_25_3": df_sw,
        },
        unparsed,
    )
