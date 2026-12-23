"""Parser unificado de planes de estudio y tablas de equivalencias (`data/raw/planes_de_estudio/`).

Extrae:
- `dim_planes_estudio`: cursos obligatorios, electivos y extracurriculares de `I1`, `I2`, `I3` e `I4`.
- `dim_equivalencias`: conversiones de código entre mallas antiguas y 2026 (`I1`, `I2`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd
import pypdf

import config
from src.utils_normalize import norm_codcur, norm_key_text, norm_nombre_curso

_ROMAN_TO_INT = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5,
    "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10,
}


def _clean_code(txt: str) -> Optional[str]:
    return norm_codcur(txt.replace("-", "").replace(" ", ""))


def _extract_prereq_pair(text: str) -> tuple[Optional[str], Optional[str]]:
    u = norm_key_text(text)
    if not u or "NINGUN" in u or u in {"-", "NO TIENE"}:
        return (None, None)
    # Normalizar códigos con guion interno (ej. SW-603 -> SW603)
    s_norm = re.sub(r"\b([A-Z]{2,3})\s*-\s*(\d{2,3})\b", r"\1\2", u)
    codes = re.findall(r"\b([A-Z]{2,3}\d{2,3})\b", s_norm)
    # Deduplicar preservando orden
    uniq: list[str] = []
    for c in codes:
        if c not in uniq:
            uniq.append(c)
    p1 = uniq[0] if len(uniq) >= 1 else None
    p2 = uniq[1] if len(uniq) >= 2 else None
    return (p1, p2)


def _find_pdf(planes_dir: Path, keyword: str) -> Optional[Path]:
    for p in sorted(planes_dir.glob("*.pdf")):
        if keyword.upper() in p.name.upper():
            return p
    return None


def _parse_plan_i1(pdf_path: Path) -> list[dict[str, object]]:
    """Parsea Plan I1 2026 (págs 12–14): CODIGO CURSO PRE_REQUIS HST HSP/L THS CRED S.E."""
    reader = pypdf.PdfReader(str(pdf_path))
    rows: list[dict[str, object]] = []
    ciclo_actual: Optional[int] = None
    en_electivos = False

    pat = re.compile(
        r"^\s*(?:\d{1,2}\s+)?([A-Z]{2,3}-?\d{2,3})\s+(.+?)\s+"
        r"(Ninguno|NINGUNO|[A-Z]{2,3}-?\d{2,3}(?:\s*[/,;]\s*[A-Z]{2,3}-?\d{2,3})*)\s+"
        r"(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([A-Z])\s*$"
    )

    for pg in (12, 13, 14):
        if pg > len(reader.pages):
            continue
        text = reader.pages[pg - 1].extract_text() or ""
        for raw_line in text.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line:
                continue
            u = norm_key_text(line)
            if "ELECTIV" in u and "ASIGNATURA" in u:
                en_electivos = True
                ciclo_actual = None
                continue
            m_ciclo = re.search(r"\bCICLO\s+(I|II|III|IV|V|VI|VII|VIII|IX|X)\b", u)
            if m_ciclo:
                ciclo_actual = _ROMAN_TO_INT[m_ciclo.group(1)]
                en_electivos = False
                continue

            m = pat.match(line)
            if m:
                cod_raw, nom, prereq_raw, _ht, _hp, _th, cred, se = m.groups()
                cod = _clean_code(cod_raw)
                if not cod:
                    continue
                p1, p2 = _extract_prereq_pair(prereq_raw)
                rows.append(
                    {
                        "especialidad": "I1",
                        "codcur": cod,
                        "nombre": norm_nombre_curso(nom),
                        "ciclo": None if en_electivos else ciclo_actual,
                        "es_electivo": en_electivos,
                        "creditos": int(cred),
                        "sist_eval": se.upper(),
                        "prereq_1": p1,
                        "prereq_2": p2,
                        "area": None,
                        "fuente": pdf_path.name,
                    }
                )
            elif re.match(r"^(BIE01|BAE01)\b", line.upper()):
                cod = line.split()[0].upper()
                rows.append(
                    {
                        "especialidad": "I1",
                        "codcur": cod,
                        "nombre": "IDIOMA EXTRANJERO O LENGUA NATIVA" if cod == "BIE01" else "ACTIVIDADES EXTRACURRICULARES",
                        "ciclo": None,
                        "es_electivo": False,
                        "creditos": 2 if cod == "BIE01" else 1,
                        "sist_eval": None,
                        "prereq_1": None,
                        "prereq_2": None,
                        "area": "EXTRACURRICULAR",
                        "fuente": pdf_path.name,
                    }
                )
    return rows


def _parse_plan_i2(pdf_path: Path) -> list[dict[str, object]]:
    """Parsea Plan I2 2026 (págs 15–17): CODIGO NOMBRE CRED HT HP TOTAL SE PRERREQ."""
    reader = pypdf.PdfReader(str(pdf_path))
    rows: list[dict[str, object]] = []
    ciclo_actual = 1

    pat = re.compile(
        r"^\s*([A-Z]{2,3}-?\d{2,3})\s+(.+?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([A-Z])\s+(.+)$"
    )
    pat_sub = re.compile(r"^\d{1,2}\s+\d{1,2}\s+\d{1,2}\s+\d{1,2}$")

    for pg in (15, 16, 17):
        if pg > len(reader.pages):
            continue
        es_elec = pg == 17
        text = reader.pages[pg - 1].extract_text() or ""
        for raw_line in text.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line:
                continue
            if not es_elec and pat_sub.match(line):
                ciclo_actual += 1
                continue
            m = pat.match(line)
            if not m:
                continue
            cod_raw, nom, cred, _ht, _hp, _th, se, prereq_raw = m.groups()
            cod = _clean_code(cod_raw)
            if not cod:
                continue
            p1, p2 = _extract_prereq_pair(prereq_raw)
            rows.append(
                {
                    "especialidad": "I2",
                    "codcur": cod,
                    "nombre": norm_nombre_curso(nom),
                    "ciclo": None if es_elec else min(ciclo_actual, 10),
                    "es_electivo": es_elec,
                    "creditos": int(cred),
                    "sist_eval": se.upper(),
                    "prereq_1": p1,
                    "prereq_2": p2,
                    "area": None,
                    "fuente": pdf_path.name,
                }
            )
    return rows


def _parse_plan_i3(pdf_path: Path) -> list[dict[str, object]]:
    """Parsea Plan I3 Software (págs 20–22): maneja SE pegado al prerrequisito y guiones."""
    reader = pypdf.PdfReader(str(pdf_path))
    rows: list[dict[str, object]] = []
    ciclo_actual = 1

    # En pypdf, SE puede quedar pegado al prerrequisito: ej. 'FBIC01, SW-101' o 'GSW-603,SW-609'
    pat = re.compile(
        r"^\s*([A-Z]{2,3}-?\d{2,3})\s+(.+?)\s+(\d+)\s+(\d+)(?:\s+(\d+))?\s+(\d+)\s+"
        r"([BDEFG])\s*(NINGUNO|Ninguno|[A-Z]{2,3}-?\d{2,3}.*)$"
    )
    pat_sub = re.compile(r"^\d{2}\s*\d{1,2}\s*\d{1,2}\s*\d{2}$")

    for pg in (20, 21, 22):
        if pg > len(reader.pages):
            continue
        es_elec = pg == 22
        text = reader.pages[pg - 1].extract_text() or ""
        for raw_line in text.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line:
                continue
            if not es_elec and pat_sub.match(line):
                ciclo_actual += 1
                continue
            m = pat.match(line)
            if not m:
                continue
            cod_raw, nom, cred, _ht, _hp, _th, se, prereq_raw = m.groups()
            cod = _clean_code(cod_raw)
            if not cod:
                continue
            p1, p2 = _extract_prereq_pair(prereq_raw)
            rows.append(
                {
                    "especialidad": "I3",
                    "codcur": cod,
                    "nombre": norm_nombre_curso(nom),
                    "ciclo": None if es_elec else min(ciclo_actual, 10),
                    "es_electivo": es_elec,
                    "creditos": int(cred),
                    "sist_eval": se.upper(),
                    "prereq_1": p1,
                    "prereq_2": p2,
                    "area": None,
                    "fuente": pdf_path.name,
                }
            )
    return rows


def _parse_plan_i4(csv_path: Path) -> list[dict[str, object]]:
    """Carga la transcripción verificada del PDF escaneado de Inteligencia Artificial (I4)."""
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    rows: list[dict[str, object]] = []
    for _, r in df.iterrows():
        cod = _clean_code(str(r["codcur"]))
        if not cod:
            continue
        rows.append(
            {
                "especialidad": "I4",
                "codcur": cod,
                "nombre": norm_nombre_curso(r["nombre"]),
                "ciclo": int(r["ciclo"]) if pd.notna(r["ciclo"]) else None,
                "es_electivo": bool(r["es_electivo"]),
                "creditos": int(r["creditos"]) if pd.notna(r["creditos"]) else None,
                "sist_eval": str(r["sist_eval"]).strip().upper() if pd.notna(r["sist_eval"]) else None,
                "prereq_1": _clean_code(str(r["prereq_1"])) if pd.notna(r["prereq_1"]) else None,
                "prereq_2": _clean_code(str(r["prereq_2"])) if pd.notna(r["prereq_2"]) else None,
                "area": str(r["area"]).strip() if pd.notna(r["area"]) else None,
                "fuente": "PLAN DE ESTUDIOS DE INTELIGENCIA ARTIFICIAL.pdf (transcrito)",
            }
        )
    return rows


def _parse_equiv_i2(pdf_path: Path) -> list[dict[str, object]]:
    """Parsea tabla de equivalencias I2 2026 <-> 2018 (págs 20–21)."""
    reader = pypdf.PdfReader(str(pdf_path))
    rows: list[dict[str, object]] = []
    pat = re.compile(
        r"^\s*([A-Z]{2,3}\d{2,3})\s+(.+?)\s+(\d+)\s+"
        r"(no tiene|NO TIENE|[A-Z]{2,3}\d{2,3}(?:\s*\+\s*[A-Z]{2,3}\d{2,3})*)\s+(.*)$"
    )
    for pg in (20, 21):
        if pg > len(reader.pages):
            continue
        text = reader.pages[pg - 1].extract_text() or ""
        for raw_line in text.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            m = pat.match(line)
            if not m:
                continue
            cod_new_raw, nom_new, _cred, old_codes_raw, old_rest = m.groups()
            cod_new = _clean_code(cod_new_raw)
            if not cod_new or "NO TIENE" in old_codes_raw.upper():
                continue
            old_codes = [_clean_code(c) for c in re.findall(r"[A-Z]{2,3}\d{2,3}", old_codes_raw)]
            old_codes = [c for c in old_codes if c and c != cod_new]
            if not old_codes:
                continue
            nom_old = norm_nombre_curso(re.sub(r"\s*\d+(?:\+\d+)*\s*$", "", old_rest))
            es_comp = len(old_codes) > 1
            for c_old in old_codes:
                rows.append(
                    {
                        "especialidad": "I2",
                        "codcur_nuevo": cod_new,
                        "codcur_antiguo": c_old,
                        "nombre_nuevo": norm_nombre_curso(nom_new),
                        "nombre_antiguo": nom_old,
                        "es_compuesta": es_comp,
                        "fuente": pdf_path.name,
                    }
                )
    return rows


def _parse_equiv_i1(pdf_path: Path) -> list[dict[str, object]]:
    """Parsea tabla de equivalencias I1 2026 <-> 2018 (págs 17–19)."""
    reader = pypdf.PdfReader(str(pdf_path))
    rows: list[dict[str, object]] = []
    pat = re.compile(
        r"^\s*([A-Z]{2,3}\d{2,3})\s+(.+?)\s+(\d+)\s+"
        r"(Nuevo|NUEVO|[A-Z]{2,3}\d{2,3}(?:\s*\+\s*[A-Z]{2,3}\d{2,3})*)\s*(.*)$"
    )
    for pg in (17, 18, 19):
        if pg > len(reader.pages):
            continue
        text = reader.pages[pg - 1].extract_text() or ""
        for raw_line in text.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            m = pat.match(line)
            if not m:
                continue
            cod_new_raw, nom_new, _cred, old_codes_raw, old_rest = m.groups()
            cod_new = _clean_code(cod_new_raw)
            if not cod_new or old_codes_raw.upper() == "NUEVO":
                continue
            old_codes = [_clean_code(c) for c in re.findall(r"[A-Z]{2,3}\d{2,3}", old_codes_raw)]
            old_codes = [c for c in old_codes if c and c != cod_new]
            if not old_codes:
                continue
            nom_old = norm_nombre_curso(re.sub(r"\s*\d+(?:\+\d+)*\s*$", "", old_rest))
            es_comp = len(old_codes) > 1
            for c_old in old_codes:
                rows.append(
                    {
                        "especialidad": "I1",
                        "codcur_nuevo": cod_new,
                        "codcur_antiguo": c_old,
                        "nombre_nuevo": norm_nombre_curso(nom_new),
                        "nombre_antiguo": nom_old,
                        "es_compuesta": es_comp,
                        "fuente": pdf_path.name,
                    }
                )
    return rows


def _apply_plan_code_corrections(
    plan_rows: list[dict[str, object]],
    equiv_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Aplica correcciones de códigos mal impresos y cambios curriculares no documentados (CND)."""
    audit: list[dict[str, object]] = []
    # Mapa rápido (especialidad, cod_raw) -> cod_correcto para actualizar también prerrequisitos
    remapped_by_esp: dict[tuple[str, str], str] = {}
    cleaned_rows: list[dict[str, object]] = []

    for row in plan_rows:
        esp = str(row.get("especialidad", ""))
        cod = str(row.get("codcur", ""))

        # 1. Eliminaciones definitivas no documentadas (ej. CND-001: I3 SW601)
        del_reason = config.PLAN_DELETED_COURSES.get((esp, cod))
        if del_reason:
            audit.append(
                {
                    "fuente": row.get("fuente", ""),
                    "especialidad": esp,
                    "campo": "eliminacion_curso",
                    "valor_original": cod,
                    "valor_corregido": "ELIMINADO",
                    "nombre_curso": row.get("nombre", ""),
                    "motivo": del_reason,
                }
            )
            continue

        # 2. Reemplazos curriculares no documentados (ej. CND-002: I3 SW401 -> SI405)
        rep_rule = config.PLAN_CODE_REPLACEMENTS.get((esp, cod))
        if rep_rule:
            old_nom = str(row.get("nombre", ""))
            new_cod = str(rep_rule["codcur_reemplazo"])
            new_nom = str(rep_rule["nombre_reemplazo"])
            row["codcur"] = new_cod
            row["nombre"] = new_nom
            if rep_rule.get("creditos_reemplazo") is not None:
                row["creditos"] = int(rep_rule["creditos_reemplazo"])
            remapped_by_esp[(esp, cod)] = new_cod
            audit.append(
                {
                    "fuente": row.get("fuente", ""),
                    "especialidad": esp,
                    "campo": "reemplazo_curso",
                    "valor_original": cod,
                    "valor_corregido": new_cod,
                    "nombre_curso": f"{old_nom} -> {new_nom}",
                    "motivo": str(rep_rule["motivo"]),
                }
            )
            equiv_rows.append(
                {
                    "especialidad": esp,
                    "codcur_nuevo": new_cod,
                    "codcur_antiguo": cod,
                    "nombre_nuevo": new_nom,
                    "nombre_antiguo": old_nom,
                    "es_compuesta": False,
                    "fuente": "CONSIDERACIONES_CAMBIOS_NO_DOCUMENTADOS.md",
                }
            )
            cleaned_rows.append(row)
            continue

        # 3. Correcciones de erratas de código en PDFs (ej. I3 SI605 -> SI501)
        rule = config.PLAN_CODE_CORRECTIONS.get((esp, cod))
        if rule:
            nom_key = norm_key_text(row.get("nombre", ""))
            pat = norm_key_text(rule["patron_nombre"])
            if pat in nom_key:
                new_cod = rule["codcur_correcto"]
                row["codcur"] = new_cod
                remapped_by_esp[(esp, cod)] = new_cod
                audit.append(
                    {
                        "fuente": row.get("fuente", ""),
                        "especialidad": esp,
                        "campo": "codcur",
                        "valor_original": cod,
                        "valor_corregido": new_cod,
                        "nombre_curso": row.get("nombre", ""),
                        "motivo": rule["motivo"],
                    }
                )
        cleaned_rows.append(row)

    # Propagar correcciones y reemplazos a prerrequisitos de la misma especialidad
    if remapped_by_esp:
        for row in cleaned_rows:
            esp = str(row.get("especialidad", ""))
            for col in ("prereq_1", "prereq_2"):
                val = row.get(col)
                if val and (esp, str(val)) in remapped_by_esp:
                    new_val = remapped_by_esp[(esp, str(val))]
                    row[col] = new_val
                    audit.append(
                        {
                            "fuente": row.get("fuente", ""),
                            "especialidad": esp,
                            "campo": col,
                            "valor_original": str(val),
                            "valor_corregido": new_val,
                            "nombre_curso": row.get("nombre", ""),
                            "motivo": f"Propagación de cambio de código en {esp} ({row.get('codcur')})",
                        }
                    )

    return cleaned_rows, equiv_rows, audit


def ingest_planes_estudio(planes_dir: Path = config.PLANES_DIR) -> dict[str, pd.DataFrame]:
    """Ejecuta todos los parsers de planes de estudio y equivalencias."""
    if not planes_dir.exists():
        return {
            "dim_planes_estudio": pd.DataFrame(),
            "dim_equivalencias": pd.DataFrame(),
            "qa_correcciones_planes": pd.DataFrame(),
        }

    plan_rows: list[dict[str, object]] = []
    equiv_rows: list[dict[str, object]] = []

    pdf_i1 = _find_pdf(planes_dir, "INDUSTRIAL")
    if pdf_i1:
        plan_rows.extend(_parse_plan_i1(pdf_i1))
        equiv_rows.extend(_parse_equiv_i1(pdf_i1))

    pdf_i2 = _find_pdf(planes_dir, "I2")
    if pdf_i2:
        plan_rows.extend(_parse_plan_i2(pdf_i2))
        equiv_rows.extend(_parse_equiv_i2(pdf_i2))

    pdf_i3 = _find_pdf(planes_dir, "SOFTWARE")
    if pdf_i3:
        plan_rows.extend(_parse_plan_i3(pdf_i3))

    csv_i4 = planes_dir / "plan_i4_ia_transcrito.csv"
    if csv_i4.exists():
        plan_rows.extend(_parse_plan_i4(csv_i4))

    plan_rows, equiv_rows, audit_rows = _apply_plan_code_corrections(plan_rows, equiv_rows)

    df_planes = pd.DataFrame(plan_rows)
    if not df_planes.empty:
        df_planes = (
            df_planes.drop_duplicates(subset=["especialidad", "codcur"], keep="first")
            .sort_values(["especialidad", "es_electivo", "ciclo", "codcur"], na_position="last")
            .reset_index(drop=True)
        )

    df_equiv = pd.DataFrame(equiv_rows)
    if not df_equiv.empty:
        df_equiv = (
            df_equiv.drop_duplicates(subset=["especialidad", "codcur_nuevo", "codcur_antiguo"], keep="first")
            .sort_values(["especialidad", "codcur_nuevo", "codcur_antiguo"])
            .reset_index(drop=True)
        )

    df_audit = pd.DataFrame(
        audit_rows,
        columns=["fuente", "especialidad", "campo", "valor_original", "valor_corregido", "nombre_curso", "motivo"],
    )

    return {
        "dim_planes_estudio": df_planes,
        "dim_equivalencias": df_equiv,
        "qa_correcciones_planes": df_audit,
    }
