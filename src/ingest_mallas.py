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
    norm_key_text,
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
        esp_u = esp_label.upper()
        if (esp_u, cod) in config.PLAN_DELETED_COURSES:
            continue
        nom = norm_nombre_curso(row[1] if len(row) > 1 else "")
        rep = config.PLAN_CODE_REPLACEMENTS.get((esp_u, cod))
        if rep:
            cod = str(rep["codcur_reemplazo"])
            nom = str(rep["nombre_reemplazo"])
        else:
            rule = config.PLAN_CODE_CORRECTIONS.get((esp_u, cod))
            if rule and norm_key_text(rule["patron_nombre"]) in norm_key_text(nom):
                cod = rule["codcur_correcto"]
        p1, p2 = _extract_prereqs(row[2] if len(row) > 2 else None)
        if p1 and (esp_u, p1) in config.PLAN_CODE_REPLACEMENTS:
            p1 = str(config.PLAN_CODE_REPLACEMENTS[(esp_u, p1)]["codcur_reemplazo"])
        if p2 and (esp_u, p2) in config.PLAN_CODE_REPLACEMENTS:
            p2 = str(config.PLAN_CODE_REPLACEMENTS[(esp_u, p2)]["codcur_reemplazo"])
        ciclo = to_int_safe(row[3] if len(row) > 3 else None)
        rows.append(
            {
                "codcur": cod,
                "nombre_malla": nom,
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


_DEPT_BY_PREFIX = {
    "BMA": "CIENCIAS BÁSICAS",
    "FB": "CIENCIAS BÁSICAS",
    "BFI": "CIENCIAS BÁSICAS",
    "BQU": "CIENCIAS BÁSICAS",
    "BEF": "HUMANIDADES Y CIENCIAS SOCIALES",
    "BEG": "HUMANIDADES Y CIENCIAS SOCIALES",
    "BRC": "HUMANIDADES Y CIENCIAS SOCIALES",
    "BRN": "HUMANIDADES Y CIENCIAS SOCIALES",
    "HU": "HUMANIDADES Y CIENCIAS SOCIALES",
    "BIE": "HUMANIDADES Y CIENCIAS SOCIALES",
    "BAE": "HUMANIDADES Y CIENCIAS SOCIALES",
    "HS": "HUMANIDADES Y CIENCIAS SOCIALES",
    "AHL": "HUMANIDADES Y CIENCIAS SOCIALES",
    "GE": "GESTIÓN DE LA PRODUCCIÓN",
    "GP": "GESTIÓN DE LA PRODUCCIÓN",
    "SI": "SISTEMAS Y TELEMÁTICA",
    "SW": "SISTEMAS Y TELEMÁTICA",
    "IA": "SISTEMAS Y TELEMÁTICA",
    "BIC": "SISTEMAS Y TELEMÁTICA",
    "ST": "SISTEMAS Y TELEMÁTICA",
    "EE": "SISTEMAS Y TELEMÁTICA",
    "TE": "TECNOLOGÍA DE LA PRODUCCIÓN",
    "PA": "TECNOLOGÍA DE LA PRODUCCIÓN",
    "TP": "TECNOLOGÍA DE LA PRODUCCIÓN",
}


def build_dim_cursos(
    df_actas_curso: pd.DataFrame,
    df_vacantes: pd.DataFrame,
    df_planes: pd.DataFrame | None = None,
    df_equiv: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Consolida `dim_cursos` uniendo actas, vacantes, planes PDF oficiales (I1..I4) y equivalencias."""
    malla_i1 = _parse_cursos_sheet(config.PROYECCIONES_DIR / "PROYECCION I1 2025-II.xlsx", "I1")
    malla_i2 = _parse_cursos_sheet(config.PROYECCIONES_DIR / "PROYECCIÓN I2 2025-II.xlsx", "I2")
    malla_i3 = _parse_cursos_sheet(config.PROYECCIONES_DIR / "PROYECCION I3 2025-II.xlsx", "I3")
    deps = _parse_departamentos_consolidado()
    p252 = _parse_creditos_proy_25_2()
    df_planes = df_planes if df_planes is not None else pd.DataFrame()
    df_equiv = df_equiv if df_equiv is not None else pd.DataFrame()

    # Universo completo de códigos vistos en actas, vacantes, mallas y planes PDF
    all_codes = set()
    for df in [df_actas_curso, df_vacantes, df_planes, malla_i1, malla_i2, malla_i3, deps, p252]:
        if not df.empty and "codcur" in df.columns:
            all_codes.update(df["codcur"].dropna().unique())

    # Mejor nombre disponible por curso (prioridad: mallas antiguas -> planes PDF -> actas -> vacantes 26-2)
    name_lookup: dict[str, str] = {}
    for df, col in [
        (malla_i1, "nombre_malla"),
        (malla_i2, "nombre_malla"),
        (malla_i3, "nombre_malla"),
        (p252, "nombre_p252"),
        (df_planes, "nombre"),
        (df_actas_curso, "nombre_curso"),
        (df_vacantes, "nombre_curso"),
    ]:
        if not df.empty and col in df.columns:
            for cod, nom in zip(df["codcur"], df[col]):
                if cod and nom and str(nom).strip():
                    name_lookup[cod] = str(nom)

    dim = pd.DataFrame({"codcur": sorted(all_codes)})
    dim["nombre_norm"] = dim["codcur"].map(name_lookup).fillna("")
    dim["prefijo"] = dim["codcur"].str.extract(r"^([A-Z]+)")

    # Fusionar mallas Excel (fallback) y departamentos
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

    # Autoridad primaria: planes de estudio PDF oficiales (I1..I4)
    dim["ciclo_i4"] = pd.NA
    if not df_planes.empty:
        for esp in ("I1", "I2", "I3", "I4"):
            sub = df_planes[df_planes["especialidad"] == esp].drop_duplicates(subset=["codcur"])
            if sub.empty:
                continue
            c_col = f"ciclo_{esp.lower()}"
            p1_col = f"prereq1_pdf_{esp.lower()}"
            p2_col = f"prereq2_pdf_{esp.lower()}"
            sub_ren = sub[["codcur", "ciclo", "prereq_1", "prereq_2"]].rename(
                columns={"ciclo": c_col + "_pdf", "prereq_1": p1_col, "prereq_2": p2_col}
            )
            dim = dim.merge(sub_ren, on="codcur", how="left")
            if c_col in dim.columns:
                dim[c_col] = dim[c_col + "_pdf"].combine_first(dim[c_col])
                dim = dim.drop(columns=[c_col + "_pdf"])
            else:
                dim[c_col] = dim[c_col + "_pdf"]
                dim = dim.drop(columns=[c_col + "_pdf"])

        # Créditos, sistema de evaluación y es_electivo desde PDF (prioridad I2 -> I1 -> I3 -> I4)
        pl_prio = df_planes.copy()
        pl_prio["_ord"] = pl_prio["especialidad"].map({"I2": 1, "I1": 2, "I3": 3, "I4": 4}).fillna(9)
        pl_dedup = pl_prio.sort_values("_ord").drop_duplicates(subset=["codcur"], keep="first")
        dim = dim.merge(
            pl_dedup[["codcur", "creditos", "sist_eval", "es_electivo"]].rename(
                columns={
                    "creditos": "creditos_pdf",
                    "sist_eval": "sist_eval_pdf",
                    "es_electivo": "es_electivo_pdf",
                }
            ),
            on="codcur",
            how="left",
        )
        dim["creditos"] = dim["creditos_pdf"].combine_first(dim["creditos"])
        dim["sist_eval_malla"] = dim["sist_eval_pdf"].combine_first(dim["sist_eval_malla"])
        dim["es_electivo_i2"] = dim["es_electivo_i2"].combine_first(dim["es_electivo_pdf"])
        dim = dim.drop(columns=["creditos_pdf", "sist_eval_pdf", "es_electivo_pdf"])

    # Prerrequisito consolidado (prioridad PDF I2 -> I1 -> I3 -> I4 -> Excel I2 -> I1 -> I3 -> p252)
    def _combine_cols(col_names: list[str]) -> pd.Series:
        s = pd.Series([None] * len(dim), index=dim.index, dtype="object")
        for cn in col_names:
            if cn in dim.columns:
                s = s.combine_first(dim[cn])
        return s

    dim["prereq_1"] = _combine_cols([
        "prereq1_pdf_i2", "prereq1_pdf_i1", "prereq1_pdf_i3", "prereq1_pdf_i4",
        "prereq1_i2", "prereq1_i1", "prereq1_i3", "prereq1_p252",
    ])
    dim["prereq_2"] = _combine_cols([
        "prereq2_pdf_i2", "prereq2_pdf_i1", "prereq2_pdf_i3", "prereq2_pdf_i4",
        "prereq2_i2", "prereq2_i1", "prereq2_i3", "prereq2_p252",
    ])

    # Completar departamento usando mapeo por prefijo cuando falte
    dim["departamento"] = dim["departamento"].combine_first(dim["prefijo"].map(_DEPT_BY_PREFIX))

    # Mapear equivalencias oficiales hacia código antiguo (ej. SI422 -> 'SI203+SI301')
    if not df_equiv.empty:
        eq_map = (
            df_equiv.groupby("codcur_nuevo")["codcur_antiguo"]
            .apply(lambda s: "+".join(sorted(set(s))))
            .to_dict()
        )
        dim["codcur_equivalente_antiguo"] = dim["codcur"].map(eq_map)
    else:
        dim["codcur_equivalente_antiguo"] = None

    # Banderas históricas de verano y presencia en 26-2
    c_24_3 = set(df_actas_curso.loc[df_actas_curso["periodo"] == "24-3", "codcur"])
    c_25_3 = set(df_actas_curso.loc[df_actas_curso["periodo"] == "25-3", "codcur"])
    c_26_2 = set(df_vacantes.loc[df_vacantes["periodo"] == "26-2", "codcur"])

    dim["abrio_24_3"] = dim["codcur"].isin(c_24_3)
    dim["abrio_25_3"] = dim["codcur"].isin(c_25_3)
    dim["en_26_2"] = dim["codcur"].isin(c_26_2)
    dim["arquetipo_verano"] = dim["codcur"].map(get_arquetipo)

    # Limpiar columnas auxiliares de prereq por especialidad
    drop_aux = [c for c in dim.columns if re.match(r"^prereq[12]_(?:pdf_)?(i[1-4]|p252)$", c)]
    dim = dim.drop(columns=drop_aux)

    return dim.sort_values("codcur").reset_index(drop=True)
