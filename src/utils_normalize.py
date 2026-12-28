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
    """Limpia nombre de curso (quita guion final, saltos de línea, espacios extra y artefactos OCR/PDF)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    s = str(value).replace("\n", " ").replace("\r", " ").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*-\s*$", "", s).upper()
    for pat, repl in config.COURSE_NAME_CORRECTIONS:
        s = re.sub(pat, repl, s)
    return re.sub(r"\s+", " ", s).strip()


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


_DOCENTE_STOPWORDS = {"DE", "DEL", "LA", "LAS", "LOS", "Y"}
_DOCENTE_PLACEHOLDERS = ("DESIGNAR", "VACANTE", "PENDIENTE", "SIN DOCENTE", "POR ASIGNAR")


def norm_docente_name(value: object) -> str:
    """Normaliza nombre de docente: sin NBSP, tildes, comas ni signos, mayúsculas."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    s = str(value).replace("\xa0", " ").replace("\n", " ").replace("\r", " ")
    s = strip_accents(s).upper()
    s = re.sub(r"[,.;:()\[\]]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_dni(value: object) -> Optional[str]:
    """Limpia DNI a 8 dígitos (zfill); retorna None si es inválido, multi-DNI o texto."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).replace("\xa0", " ").strip().upper()
    if not s or "/" in s or "SOLO PARA" in s:
        return None
    # Manejar floats de Excel tipo '30857223.0'
    if re.match(r"^\d+\.0$", s):
        s = s[:-2]
    digits = re.sub(r"\D", "", s)
    if len(digits) in (7, 8):
        return digits.zfill(8)
    return None


def is_docente_placeholder(name_norm: str, dni_raw: object = None) -> bool:
    """Detecta filas placeholder/reserva sin docente real (ej. 'NN', 'SOLO PARA PC')."""
    dni_txt = norm_key_text(dni_raw)
    if "SOLO PARA PC" in dni_txt:
        return True
    if not name_norm or len(name_norm) < 4 or name_norm in {"NN", "N N", "S N", "SN"}:
        return True
    return any(tok in name_norm for tok in _DOCENTE_PLACEHOLDERS)


def docente_name_signature(name_norm: str) -> str:
    """Genera llave robusta (primeros 3 tokens significativos) para cruzar nombres sin DNI."""
    if not name_norm:
        return ""
    tokens = [t for t in name_norm.split() if t not in _DOCENTE_STOPWORDS and len(t) > 0]
    if not tokens:
        return ""
    return " ".join(tokens[:3])


def allocate_int_by_shares(
    total: int,
    shares: dict[str, float],
    keys: tuple[str, ...] = ("I1", "I2", "I3", "I4"),
) -> dict[str, int]:
    """Reparte un entero `total >= 0` según `shares` usando resto mayor (largest-remainder)."""
    t = int(round(total))
    if t <= 0:
        return {k: 0 for k in keys}
    clean = {k: max(0.0, float(shares.get(k, 0.0) or 0.0)) for k in keys}
    s = sum(clean.values())
    if s <= 0.0:
        clean = {k: 1.0 for k in keys}
        s = float(len(keys))
    exact = {k: t * clean[k] / s for k in keys}
    floors = {k: int(np.floor(exact[k])) for k in keys}
    rem = t - sum(floors.values())
    if rem > 0:
        order = sorted(keys, key=lambda k: (-(exact[k] - floors[k]), -clean[k], k))
        for k in order[:rem]:
            floors[k] += 1
    return floors


def infer_course_specialty_shares(
    codcur: str,
    hist_shares: dict[str, float],
    planes_df: pd.DataFrame,
    pop_weights: dict[str, float],
    max_ciclo_by_esp: dict[str, int] | None = None,
    inject_esp_counts: dict[str, float] | None = None,
    total_mat: float | None = None,
    keys: tuple[str, ...] = ("I1", "I2", "I3", "I4"),
) -> dict[str, float]:
    """Resuelve proporciones (I1..I4) sin nulos sumando 1.0 para un curso."""
    max_ciclo_by_esp = max_ciclo_by_esp or {}
    clean_hist = {
        k: (0.0 if (hist_shares.get(k) is None or np.isnan(float(hist_shares.get(k, 0.0)))) else max(0.0, float(hist_shares[k])))
        for k in keys
    }
    h_sum = sum(clean_hist.values())

    if h_sum > 0.0:
        sh = {k: clean_hist[k] / h_sum for k in keys}
        # Inyección opcional (ej. cohorte I4 entrando a 2do ciclo en 26-2 cuando en 26-1 era 0)
        if inject_esp_counts and total_mat and total_mat > 0:
            inj_total = 0.0
            inj_shares: dict[str, float] = {}
            for k, cnt in inject_esp_counts.items():
                if k in sh and sh[k] == 0.0 and cnt > 0:
                    frac = min(0.40, float(cnt) / float(total_mat))
                    inj_shares[k] = frac
                    inj_total += frac
            if 0.0 < inj_total < 1.0:
                rem_scale = (1.0 - inj_total) / max(1e-9, sum(v for kk, v in sh.items() if kk not in inj_shares))
                sh = {
                    kk: (inj_shares[kk] if kk in inj_shares else v * rem_scale)
                    for kk, v in sh.items()
                }
        s2 = sum(sh.values())
        return {k: (sh[k] / s2 if s2 > 0 else 1.0 / len(keys)) for k in keys}

    # Prioridad 2: especialidades en dim_planes_estudio respetando max_ciclo_by_esp
    if planes_df is not None and not planes_df.empty:
        sub = planes_df[planes_df["codcur"] == codcur]
        valid_esps: list[str] = []
        for _, pr in sub.iterrows():
            esp = str(pr["especialidad"])
            if esp not in keys:
                continue
            max_c = max_ciclo_by_esp.get(esp)
            ciclo_val = pr.get("ciclo")
            if max_c is not None:
                if pd.isna(ciclo_val) or float(ciclo_val) > max_c:
                    continue
            valid_esps.append(esp)
        if valid_esps:
            w_map = {k: (float(pop_weights.get(k, 1.0)) if k in valid_esps else 0.0) for k in keys}
            ws = sum(w_map.values())
            if ws > 0:
                return {k: w_map[k] / ws for k in keys}

    # Prioridad 3: fallback por prefijo de código
    m_pref = re.match(r"^([A-Z]+)", str(codcur).upper())
    pref = m_pref.group(1) if m_pref else ""
    if pref == "SW":
        return {k: (1.0 if k == "I3" else 0.0) for k in keys}
    if pref == "IA":
        return {k: (1.0 if k == "I4" else 0.0) for k in keys}
    if pref in {"PA", "TE", "GE", "GP"}:
        return {k: (1.0 if k == "I1" else 0.0) for k in keys}
    if pref in {"SI", "ST", "EE"}:
        return {k: (1.0 if k == "I2" else 0.0) for k in keys}

    # General: proporcional a población (excluyendo especialidades acotadas a ciclo inicial si no aplica)
    w_map = {k: float(pop_weights.get(k, 1.0)) for k in keys}
    ws = sum(w_map.values())
    return {k: w_map[k] / ws for k in keys}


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
