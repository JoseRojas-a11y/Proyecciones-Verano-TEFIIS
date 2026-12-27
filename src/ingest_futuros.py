"""Detección e ingesta automática de archivos futuros (Sondeo / Pre-matrícula 26-3).

Las actas de 26-2 se detectan automáticamente cuando se colocan en:
  data/raw/actas_dirce/26-2/
Los sondeos o formularios de pre-matrícula 26-3 se detectan automáticamente en:
  inputs_futuros/
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import Optional

import openpyxl
import pandas as pd

import config
from src.ingest_verano_25_3 import parse_forms_verano_25_3, parse_sondeo_software_25_3
from src.utils_normalize import norm_codcur, norm_key_text, to_int_safe

_MOTIVO_PRIO = {
    "DESAPROBACION": 1,
    "POSIBLE_DESAP_26_2": 2,
    "NIVELACION": 3,
    "ADELANTO": 4,
    "OTRO": 5,
}


def _classify_motivo_26_3(motivo_raw: Optional[str]) -> str:
    s = norm_key_text(motivo_raw)
    if "POSIBLE" in s and "DESAP" in s:
        return "POSIBLE_DESAP_26_2"
    if "DESAPROB" in s:
        return "DESAPROBACION"
    if "NIVELAC" in s:
        return "NIVELACION"
    if "ADELANTO" in s:
        return "ADELANTO"
    return "OTRO"


def _parse_cant_cursos(val: object) -> Optional[int]:
    if val is None:
        return None
    s = str(val).strip()
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else None


def parse_sondeo_verano_26_3(
    path: Path, periodo: str = "26-3"
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Parsea el nuevo formato ramificado de Google Forms (51 columnas) de
    `Sondeo Verano 26-3 (respuestas).xlsx`:
      - Col 0: Marca temporal
      - Col 1: Dirección de correo electrónico
      - Col 2: Cantidad de cursos ('1.0'/'2.0' o '1 curso'/'2 cursos')
      - Col 3 + Cols 4..23 (10 pares): Rama 1 (ciclo 1..10, 1er curso para cant=2)
      - Col 24 + Cols 25..44 (10 pares): Rama 2 (ciclo 1..10, único curso o 2do curso)
      - Col 45..49: Legacy vacías
      - Col 50: Evidencia Google Drive (opcional)

    Limpieza aplicada:
      1. Conserva el envío más reciente por correo electrónico (`email`).
      2. Desduplica el mismo curso seleccionado dos veces por el mismo alumno.
      3. Respeta el tope de 2 cursos por alumno priorizando `Desaprobación > Posible desap. > Nivelación > Adelanto`.
    """
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    ws = wb.active
    all_rows = list(ws.iter_rows(values_only=True))
    wb.close()

    if len(all_rows) <= 1:
        return pd.DataFrame(), {"raw_rows": 0}

    data_rows = [r for r in all_rows[1:] if r and len(r) > 1 and r[1]]
    raw_rows_cnt = len(data_rows)

    # Paso 1: quedarnos con la respuesta más reciente por correo electrónico
    latest_by_email: dict[str, tuple[pd.Timestamp, tuple]] = {}
    for r in data_rows:
        email = str(r[1]).strip().lower()
        ts = pd.Timestamp(r[0]) if isinstance(r[0], (datetime.datetime, datetime.date)) else pd.to_datetime(r[0], errors="coerce")
        if email not in latest_by_email or (pd.notna(ts) and (pd.isna(latest_by_email[email][0]) or ts >= latest_by_email[email][0])):
            latest_by_email[email] = (ts, r)

    dup_emails_removed = raw_rows_cnt - len(latest_by_email)

    records: list[dict[str, object]] = []
    same_course_dups_removed = 0
    overflow_cursos_trimmed = 0
    raw_solicitudes = 0

    for email, (ts, r) in latest_by_email.items():
        cant_decl = _parse_cant_cursos(r[2] if len(r) > 2 else None)
        ciclo_r1 = to_int_safe(r[3] if len(r) > 3 else None)
        ciclo_r2 = to_int_safe(r[24] if len(r) > 24 else None)
        ev_raw = r[50] if len(r) > 50 else None
        tiene_evidencia = bool(ev_raw is not None and str(ev_raw).strip() != "")

        picked: list[dict[str, object]] = []
        # Rama 1: cols 4..23 (pares por ciclo 1..10)
        for i in range(10):
            c_idx = 4 + 2 * i
            m_idx = c_idx + 1
            if c_idx < len(r) and r[c_idx] is not None and str(r[c_idx]).strip() != "":
                raw_cod = str(r[c_idx]).strip().upper()
                cod_norm = norm_codcur(raw_cod) or raw_cod
                mot_raw = str(r[m_idx]).strip() if (m_idx < len(r) and r[m_idx] is not None) else ""
                mg = _classify_motivo_26_3(mot_raw)
                picked.append(
                    {
                        "rama": 1,
                        "ciclo_form": ciclo_r1 if ciclo_r1 is not None else (i + 1),
                        "codcur": cod_norm,
                        "codcur_raw": raw_cod,
                        "es_equivalencia_compuesta": "/" in raw_cod,
                        "motivo_raw": mot_raw,
                        "motivo_grupo": mg,
                        "prio_ord": _MOTIVO_PRIO.get(mg, 5),
                        "orden_aparicion": len(picked) + 1,
                    }
                )
        # Rama 2: cols 25..44 (pares por ciclo 1..10)
        for i in range(10):
            c_idx = 25 + 2 * i
            m_idx = c_idx + 1
            if c_idx < len(r) and r[c_idx] is not None and str(r[c_idx]).strip() != "":
                raw_cod = str(r[c_idx]).strip().upper()
                cod_norm = norm_codcur(raw_cod) or raw_cod
                mot_raw = str(r[m_idx]).strip() if (m_idx < len(r) and r[m_idx] is not None) else ""
                mg = _classify_motivo_26_3(mot_raw)
                picked.append(
                    {
                        "rama": 2,
                        "ciclo_form": ciclo_r2 if ciclo_r2 is not None else (i + 1),
                        "codcur": cod_norm,
                        "codcur_raw": raw_cod,
                        "es_equivalencia_compuesta": "/" in raw_cod,
                        "motivo_raw": mot_raw,
                        "motivo_grupo": mg,
                        "prio_ord": _MOTIVO_PRIO.get(mg, 5),
                        "orden_aparicion": len(picked) + 1,
                    }
                )

        raw_solicitudes += len(picked)

        # Paso 2: desduplicar mismo curso elegido 2 veces (conservar mayor prioridad de motivo)
        by_course: dict[str, dict[str, object]] = {}
        for item in picked:
            c = str(item["codcur"])
            if c not in by_course:
                by_course[c] = item
            else:
                same_course_dups_removed += 1
                if int(item["prio_ord"]) < int(by_course[c]["prio_ord"]):
                    by_course[c] = item

        dedup_items = sorted(by_course.values(), key=lambda x: (int(x["prio_ord"]), int(x["orden_aparicion"])))

        # Paso 3: respetar tope de 2 cursos por estudiante
        if len(dedup_items) > config.MAX_CURSOS_VERANO:
            overflow_cursos_trimmed += len(dedup_items) - config.MAX_CURSOS_VERANO
            dedup_items = dedup_items[: config.MAX_CURSOS_VERANO]

        for rank, item in enumerate(dedup_items, 1):
            records.append(
                {
                    "periodo": periodo,
                    "timestamp": ts,
                    "email": email,
                    "n_cursos_declarado": cant_decl,
                    "n_cursos_limpio": len(dedup_items),
                    "prioridad_alumno": rank,
                    "rama_form": int(item["rama"]),
                    "ciclo_form": item["ciclo_form"],
                    "codcur": str(item["codcur"]),
                    "codcur_raw": str(item["codcur_raw"]),
                    "es_equivalencia_compuesta": bool(item["es_equivalencia_compuesta"]),
                    "motivo_raw": str(item["motivo_raw"]),
                    "motivo_grupo": str(item["motivo_grupo"]),
                    "tiene_evidencia": tiene_evidencia,
                    "valido_curso": True,
                    "fuente": path.name,
                }
            )

    df = pd.DataFrame(records).sort_values(["timestamp", "email", "prioridad_alumno"]).reset_index(drop=True)
    stats = {
        "raw_rows": raw_rows_cnt,
        "unique_emails": len(latest_by_email),
        "dup_emails_removed": dup_emails_removed,
        "raw_solicitudes": raw_solicitudes,
        "same_course_dups_removed": same_course_dups_removed,
        "overflow_cursos_trimmed": overflow_cursos_trimmed,
        "clean_solicitudes": len(df),
    }
    return df, stats


def ingest_futuros_26_3(
    futuros_dir: Path = config.FUTUROS_DIR,
) -> dict[str, pd.DataFrame]:
    """Busca e ingesta formularios/sondeos de 26-3 si ya fueron añadidos a `inputs_futuros/`."""
    out: dict[str, pd.DataFrame] = {}
    if not futuros_dir.exists():
        return out

    xlsx_files = sorted(p for p in futuros_dir.glob("*.xlsx") if not p.name.startswith("~$"))
    for path in xlsx_files:
        uname = path.name.upper()
        if "MATRICULA" in uname and ("26-3" in uname or "26_3" in uname or "2026-3" in uname):
            try:
                out["fact_verano_solicitudes_26_3"] = parse_forms_verano_25_3(path, periodo="26-3")
            except Exception as exc:
                print(f"[WARN] No se pudo parsear {path.name} con formato Forms estándar: {exc}")
        elif "SONDEO" in uname and ("26-3" in uname or "26_3" in uname or "2026-3" in uname):
            try:
                # Detectar nuevo formato ramificado (51 cols) vs formato clásico de Software
                wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
                ws = wb.active
                hdr = next(ws.iter_rows(max_row=1, values_only=True), ())
                wb.close()
                if len(hdr) >= 40:
                    df_s, st = parse_sondeo_verano_26_3(path, periodo="26-3")
                    out["fact_sondeo_26_3"] = df_s
                    print(
                        f"  [INFO] Sondeo 26-3 (nuevo formato ramificado): {st['raw_rows']} filas -> "
                        f"{st['unique_emails']} alumnos únicos ({st['dup_emails_removed']} dup. remov.), "
                        f"{st['raw_solicitudes']} -> {st['clean_solicitudes']} solicitudes limpias "
                        f"({st['same_course_dups_removed']} mismo curso, {st['overflow_cursos_trimmed']} exceso >2)"
                    )
                else:
                    out["fact_sondeo_26_3"] = parse_sondeo_software_25_3(path, periodo="26-3")
            except Exception as exc:
                print(f"[WARN] No se pudo parsear {path.name}: {exc}")

    return out
