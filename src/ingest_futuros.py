"""Detección e ingesta automática de archivos futuros (Sondeo / Pre-matrícula 26-3).

Las actas de 26-2 se detectan automáticamente cuando se colocan en:
  data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/26-2/
Los sondeos o formularios de pre-matrícula 26-3 se detectan automáticamente en:
  inputs_futuros/
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config
from src.ingest_verano_25_3 import parse_forms_verano_25_3, parse_sondeo_software_25_3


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
                out["fact_sondeo_26_3"] = parse_sondeo_software_25_3(path, periodo="26-3")
            except Exception as exc:
                print(f"[WARN] No se pudo parsear {path.name} con formato Sondeo estándar: {exc}")

    return out
