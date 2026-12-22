"""Construye el catálogo maestro de cursos (`dim_cursos`) y tabla de cachimbos (`dim_cachimbos`)
consolidando mallas, prerrequisitos, departamentos, créditos y arquetipos de verano.
"""

from __future__ import annotations

import re
from pathlib import Path

import openpyxl
import pandas as pd

import config
from src.utils_normalize import (
    get_arquetipo,
    norm_codcur,
    norm_nombre_curso,
    to_int_safe,
)


def _extract_prereqs(text: object) -> tuple[str | None, str | None]:
    if not text:
        return (None, None)
    s = str(text).strip().upper()
    if s in {"NINGUNO", "-", ""}:
        return (None, None)
    codes = re.findall(r"\b([A-Z]{2,3}\d{2,3})\b", s.replace("-", ""))
    p1 = codes[0] if len(codes) >= 1 else None
    p2 = codes[1] if len(codes) >= 2 else None
    return (p1, p2)


def _parse_cursos_sheet(path: Path, esp_label: str) -> pd.DataFrame:
    """Lee la hoja `CURSOS` de `PROYECCION I1/I2/I3 2025-II.xlsx`."""
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    if "CURSOS" not in wb.sheetnames:
        wb.close()
        return pd.DataFrame()
    ws = wb["CURSOS"]
    rows: list[dict[str, object]] = []
    for idx, row in enumerate(ws.iter_rows(values_only=True), 1):
        if idx == 1 or not row or not row[0]:
            continue
        cod = norm_codcur(row[0])
        if not cod:
            continue
        p1, p2 = _extract_prereqs(row[2] if len(row) > 2 else None)
        ciclo = to_int_safe(row[3] if len(row) > 3 else None)
        rows.append(
            {
                "codcur": cod,
                "nombre_malla": norm_nombre_curso(row[1] if len(row) > 1 else ""),
                f"ciclo_{esp_label.lower()}": ciclo,
                f"prereq1_{esp_label.lower()}": p1,
                f"prereq2_{esp_label.lower()}": p2,
            }
        )
    wb.close()
    return pd.DataFrame(rows).drop_duplicates(subset=["codcur"])


def _parse_departamentos_consolidado() -> pd.DataFrame:
    """Extrae departamento académico desde `PROYECCION 24-2 CONSOLIDADO.xlsx`."""
    path = config.PROYECCIONES_DIR / "PROYECCION 24-2 CONSOLIDADO.xlsx"
    if not path.exists():
        return pd.DataFrame(columns=["codcur", "departamento"])
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    ws = wb["Proyección consolidada"]
    rows: list[dict[str, object]] = []
    for idx, row in enumerate(ws.iter_rows(values_only=True), 1):
        if idx < 3 or not row or not row[0]:
            continue
        cod = norm_codcur(row[0])
        if not cod:
            continue
        rows.append(
            {
                "codcur": cod,
                "departamento": str(row[1]).strip().upper() if len(row) > 1 and row[1] else None,
            }
        )
    wb.close()
    return pd.DataFrame(rows).drop_duplicates(subset=["codcur"])


def _parse_creditos_proy_25_2() -> pd.DataFrame:
    """Extrae créditos, HT, HPR, TH, SE y prerrequisitos de `Proyecciones 2025-2.xlsx`."""
    path = config.FILE_PROY_25_2
    if not path.exists():
        return pd.DataFrame(columns=["codcur", "creditos", "sist_eval_malla", "es_electivo_i2"])
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    rows: list[dict[str, object]] = []
    for sname in ["Ciclos 1 al 5", "Ciclos 6 al 10", "Electivos"]:
        if sname not in wb.sheetnames:
            continue
        ws = wb[sname]
        for row in ws.iter_rows(values_only=True):
            if not row or not row[0]:
                continue
            cod = norm_codcur(row[0])
            if not cod:
                continue
            p1, p2 = _extract_prereqs(row[8] if len(row) > 8 else None)
            rows.append(
                {
                    "codcur": cod,
                    "nombre_p252": norm_nombre_curso(row[1] if len(row) > 1 else ""),
                    "creditos": to_int_safe(row[3] if len(row) > 3 else None),
                    "sist_eval_malla": str(row[7]).strip().upper() if len(row) > 7 and row[7] else None,
                    "prereq1_p252": p1,
                    "prereq2_p252": p2,
                    "es_electivo_i2": sname == "Electivos",
                }
            )
    wb.close()
    return pd.DataFrame(rows).drop_duplicates(subset=["codcur"])


def build_dim_cursos(
    df_actas_curso: pd.DataFrame, df_vacantes: pd.DataFrame
) -> pd.DataFrame:
    """Consolida `dim_cursos` uniendo todo el universo de cursos FIIS."""
    malla_i1 = _parse_cursos_sheet(config.PROYECCIONES_DIR / "PROYECCION I1 2025-II.xlsx", "I1")
    malla_i2 = _parse_cursos_sheet(config.PROYECCIONES_DIR / "PROYECCIÓN I2 2025-II.xlsx", "I2")
    malla_i3 = _parse_cursos_sheet(config.PROYECCIONES_DIR / "PROYECCION I3 2025-II.xlsx", "I3")
    deps = _parse_departamentos_consolidado()
    p252 = _parse_creditos_proy_25_2()

    # Universo completo de códigos vistos en actas, vacantes y mallas
    all_codes = set()
    for df in [df_actas_curso, df_vacantes, malla_i1, malla_i2, malla_i3, deps, p252]:
        if not df.empty and "codcur" in df.columns:
            all_codes.update(df["codcur"].dropna().unique())

    # Mejor nombre disponible por curso (prioridad: vacantes 26-2 -> actas más recientes -> mallas)
    name_lookup: dict[str, str] = {}
    for df, col in [
        (malla_i1, "nombre_malla"),
        (malla_i2, "nombre_malla"),
        (malla_i3, "nombre_malla"),
        (p252, "nombre_p252"),
        (df_actas_curso, "nombre_curso"),
        (df_vacantes, "nombre_curso"),
    ]:
        if not df.empty and col in df.columns:
            for cod, nom in zip(df["codcur"], df[col]):
                if cod and nom:
                    name_lookup[cod] = str(nom)

    dim = pd.DataFrame({"codcur": sorted(all_codes)})
    dim["nombre_norm"] = dim["codcur"].map(name_lookup).fillna("")
    dim["prefijo"] = dim["codcur"].str.extract(r"^([A-Z]+)")

    for df_m, cols in [
        (deps, ["codcur", "departamento"]),
        (malla_i1, ["codcur", "ciclo_i1", "prereq1_i1", "prereq2_i1"]),
        (malla_i2, ["codcur", "ciclo_i2", "prereq1_i2", "prereq2_i2"]),
        (malla_i3, ["codcur", "ciclo_i3", "prereq1_i3", "prereq2_i3"]),
        (p252, ["codcur", "creditos", "sist_eval_malla", "prereq1_p252", "prereq2_p252", "es_electivo_i2"]),
    ]:
        if not df_m.empty:
            keep = [c for c in cols if c in df_m.columns]
            dim = dim.merge(df_m[keep], on="codcur", how="left")

    # Prerrequisito consolidado (prioridad I2 -> I1 -> I3 -> p252)
    dim["prereq_1"] = (
        dim.get("prereq1_i2")
        .combine_first(dim.get("prereq1_i1"))
        .combine_first(dim.get("prereq1_i3"))
        .combine_first(dim.get("prereq1_p252"))
    )
    dim["prereq_2"] = (
        dim.get("prereq2_i2")
        .combine_first(dim.get("prereq2_i1"))
        .combine_first(dim.get("prereq2_i3"))
        .combine_first(dim.get("prereq2_p252"))
    )

    # Banderas históricas de verano y presencia en 26-2
    c_24_3 = set(df_actas_curso.loc[df_actas_curso["periodo"] == "24-3", "codcur"])
    c_25_3 = set(df_actas_curso.loc[df_actas_curso["periodo"] == "25-3", "codcur"])
    c_26_2 = set(df_vacantes.loc[df_vacantes["periodo"] == "26-2", "codcur"])

    dim["abrio_24_3"] = dim["codcur"].isin(c_24_3)
    dim["abrio_25_3"] = dim["codcur"].isin(c_25_3)
    dim["en_26_2"] = dim["codcur"].isin(c_26_2)
    dim["arquetipo_verano"] = dim["codcur"].map(get_arquetipo)

    # Limpiar columnas auxiliares de prereq por especialidad (mantener ciclos I1..I3)
    drop_aux = [c for c in dim.columns if re.match(r"^prereq[12]_(i[1-3]|p252)$", c)]
    dim = dim.drop(columns=drop_aux)

    return dim.sort_values("codcur").reset_index(drop=True)
