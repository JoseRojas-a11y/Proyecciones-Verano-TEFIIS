"""Utilidades de normalización y persistencia para el pipeline ETL."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config


def strip_accents(text: str) -> str:
    """Elimina tildes y diacríticos manteniendo Ñ si es necesario."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def norm_key_text(text: object) -> str:
    """Normaliza texto para matching robusto (sin tildes, mayúsculas, espacios colapsados)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = strip_accents(str(text)).upper().strip()
    return re.sub(r"\s+", " ", s)


def norm_codcur(value: object) -> Optional[str]:
    """Normaliza código de curso (ej. 'SW-501', ' BMA01 ' -> 'SW501', 'BMA01')."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().upper().replace(" ", "").replace("-", "")
    m = re.match(r"^([A-Z]{2,3}\d{2,3})$", s)
    return m.group(1) if m else None


def extract_codcur(text: object) -> Optional[str]:
    """Extrae el primer código de curso de una cadena descriptiva."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    s = str(text).strip().upper()
    m = re.search(r"\b([A-Z]{2,3})\s*-?\s*(\d{2,3})\b", s)
    return f"{m.group(1)}{m.group(2)}" if m else None


def norm_nombre_curso(value: object) -> str:
    """Limpia nombre de curso (quita guion final, saltos de línea y espacios extra)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    s = str(value).replace("\n", " ").replace("\r", " ").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*-\s*$", "", s)
    return s.upper()


def norm_seccion(value: object) -> Optional[str]:
    """Normaliza código de sección a una sola letra mayúscula."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().upper()
    m = re.match(r"^([A-Z])$", s)
    if m:
        return m.group(1)
    m2 = re.search(r"-([A-Z])$", s)
    return m2.group(1) if m2 else None


def norm_periodo(value: object) -> Optional[str]:
    """Normaliza periodo académico a formato 'YY-N' (ej. '2025-III', '25 -3' -> '25-3')."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().upper()
    s = s.replace("III", "3").replace("II", "2").replace("I", "1")
    m = re.search(r"(?:20)?(\d{2})\s*-?\s*([123])\b", s)
    return f"{m.group(1)}-{m.group(2)}" if m else None


def is_verano(periodo: Optional[str]) -> bool:
    """Devuelve True si el periodo corresponde a ciclo de verano/nivelación (termina en -3)."""
    return bool(periodo and str(periodo).endswith("-3"))


def periodo_sort_key(periodo: Optional[str]) -> int:
    """Clave entera ordenable para periodos 'YY-N' (ej. '25-3' -> 253)."""
    if not periodo:
        return 0
    m = re.match(r"^(\d{2})-([123])$", str(periodo))
    return int(m.group(1)) * 10 + int(m.group(2)) if m else 0


def norm_especialidad(value: object) -> str:
    """Normaliza especialidad a códigos canónicos: I1, I2, I3, I4, ALL, UNKNOWN."""
    s = norm_key_text(value)
    if not s:
        return "UNKNOWN"
    if s in {"I1", "I2", "I3", "I4", "ALL"}:
        return s
    if "TODAS" in s:
        return "ALL"
    if "INTELIGENCIA ARTIFICIAL" in s or "IA" == s:
        return "I4"
    if "SOFTWARE" in s:
        return "I3"
    if "SISTEMAS" in s:
        return "I2"
    if "INDUSTRIAL" in s:
        return "I1"
    return "UNKNOWN"


def norm_codigo_uni(value: object) -> Optional[str]:
    """Normaliza código UNI de estudiante (ej. '20250203k ' -> '20250203K')."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = re.sub(r"\s+", "", str(value).strip().upper())
    return s if re.match(r"^\d{8}[A-Z]$", s) else (s or None)


def norm_promedio(value: object) -> tuple[Optional[float], str]:
    """
    Normaliza promedio ponderado a escala [0, 20].
    Retorna (valor_normalizado, flag_calidad).
    """
    import datetime

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return (None, "empty")
    if isinstance(value, (datetime.datetime, datetime.date)):
        return (None, f"excel_date_corrupted:{value.strftime('%Y-%m-%d')}")
    s = str(value).strip().replace(",", ".")
    if not s or s == "-":
        return (None, "empty")
    try:
        num = float(s)
        if 0.0 <= num <= 20.0:
            return (round(num, 3), "ok_0_20")
        if 20.0 < num <= 20000.0:
            scaled = num / 1000.0
            if 0.0 <= scaled <= 20.0:
                return (round(scaled, 3), "ok_scaled_1000")
        return (None, f"outlier:{num}")
    except ValueError:
        # Caso texto ej. "1er 10.65 y 2do 10.71" -> tomar último número válido en [0, 20]
        nums = [float(x) for x in re.findall(r"\b\d{1,2}\.\d{1,3}\b", s)]
        valid = [x for x in nums if 0.0 <= x <= 20.0]
        if valid:
            return (round(valid[-1], 3), "parsed_text")
        return (None, f"unparsed_text:{s[:30]}")


def norm_excel_hour(value: object) -> Optional[float]:
    """Convierte hora en formato fracción Excel (<1) o entero (>=1) a hora decimal 0..24."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s:
        return None
    if ":" in s:
        parts = s.split(":")
        try:
            return round(int(parts[0]) + int(parts[1]) / 60.0, 2)
        except ValueError:
            return None
    try:
        num = float(s)
        if 0.0 <= num < 1.0:
            return round(num * 24.0, 2)
        if 1.0 <= num <= 24.0:
            return round(num, 2)
        return None
    except ValueError:
        return None


def to_float_comma(value: object) -> Optional[float]:
    """Convierte string numérico con coma decimal ('93,94') o número a float."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().replace(",", ".")
    if not s or s == "-":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def to_int_safe(value: object, default: Optional[int] = None) -> Optional[int]:
    """Convierte a entero manejando floats ('40.0') y strings con espacios."""
    f = to_float_comma(value)
    if f is None or np.isnan(f):
        return default
    return int(round(f))


def get_arquetipo(codcur: str) -> str:
    """Devuelve el arquetipo asignado a un curso (default: F_NULA_ESTRUCTURAL)."""
    return config.ARQUETIPO_CURSO.get(codcur, "F_NULA_ESTRUCTURAL")


def save_table(df: pd.DataFrame, name: str, out_dir: Path = config.SILVER_DIR) -> tuple[Path, Path]:
    """Guarda un DataFrame limpio en Parquet (rápido/tipado) y CSV UTF-8-SIG (inspección)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = out_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / f"{name}.parquet"
    csv_path = csv_dir / f"{name}.csv"
    df.to_parquet(pq_path, index=False)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return pq_path, csv_path
