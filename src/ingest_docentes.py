"""Ingesta unificada de cargas horarias (`data/raw/cargas_horarias/`) y resolución de identidad docente.

Produce tres tablas limpias:
- `fact_carga_docentes`: granularidad `(periodo, codcur, seccion)` con `docente_id`,
  `docente_canonico`, `dni`, `es_placeholder`, `es_codocencia`, `n_docentes_seccion`.
- `fact_docente_seccion_actas`: cruce de `fact_carga_docentes` con `fact_actas_seccion`
  agregado a `(periodo, codcur, seccion)` para entrenar el efecto profesor.
- `fact_docente_seccion_esp_actas`: cruce granular `(periodo, especialidad, codcur, seccion)`
  para modelado por carrera considerando la sección y el docente exactos.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import openpyxl
import pandas as pd

import config
from src.utils_normalize import (
    docente_name_signature,
    is_docente_placeholder,
    is_verano,
    norm_codcur,
    norm_dni,
    norm_docente_name,
    norm_key_text,
    norm_periodo,
    norm_seccion,
    periodo_sort_key,
)


def _find_carga_header(ws: openpyxl.worksheet.worksheet.Worksheet, cv) -> tuple[Optional[int], dict[str, int]]:
    """Detecta automáticamente la fila de cabecera y columnas relevantes."""
    max_cols = min(ws.max_column + 1, 20)
    for r in range(1, min(ws.max_row + 1, 30)):
        row = [norm_key_text(cv(r, c)) for c in range(1, max_cols)]
        has_cod = any(x in {"CODIGO", "CURSO"} for x in row)
        has_sec = any("SEC" in x for x in row)
        if not (has_cod and has_sec):
            continue
        cmap: dict[str, int] = {}
        for ci, x in enumerate(row, 1):
            if not x:
                continue
            if x in {"CODIGO", "CURSO"} and "cod" not in cmap:
                cmap["cod"] = ci
            elif "SEC" in x and "sec" not in cmap:
                cmap["sec"] = ci
            elif ("DOCENTE" in x or "APELLIDOS" in x) and "DNI" not in x and "doc" not in cmap:
                cmap["doc"] = ci
            elif "DNI" in x and "dni" not in cmap:
                cmap["dni"] = ci
            elif "TIPO" in x and "tipo" not in cmap:
                cmap["tipo"] = ci
        if "cod" in cmap and "sec" in cmap and "doc" in cmap:
            return r, cmap
    return None, {}


def _parse_single_carga(path: Path, periodo: str) -> list[dict[str, object]]:
    """Extrae bloques horarios limpios de un archivo Excel de carga horaria."""
    wb = openpyxl.load_workbook(str(path), data_only=True)
    ws = wb.active

    # Desempaquetar celdas combinadas
    merged_vals: dict[tuple[int, int], object] = {}
    for rng in ws.merged_cells.ranges:
        top_val = ws.cell(rng.min_row, rng.min_col).value
        for rr in range(rng.min_row, rng.max_row + 1):
            for cc in range(rng.min_col, rng.max_col + 1):
                merged_vals[(rr, cc)] = top_val

    def cv(r: int, c: int) -> object:
        v = ws.cell(r, c).value
        return v if v is not None else merged_vals.get((r, c))

    hrow, cmap = _find_carga_header(ws, cv)
    if hrow is None:
        wb.close()
        return []

    rows: list[dict[str, object]] = []
    # Ignorar DNI de 25-3 porque contiene un bug conocido de drag-fill en BMA03-U
    trust_dni = periodo != "25-3" and "dni" in cmap

    for r in range(hrow + 1, ws.max_row + 1):
        codcur = norm_codcur(cv(r, cmap["cod"]))
        sec = norm_seccion(cv(r, cmap["sec"]))
        if not codcur or not sec:
            continue

        doc_raw = cv(r, cmap["doc"])
        dni_raw = cv(r, cmap["dni"]) if "dni" in cmap else None
        tipo_raw = norm_key_text(cv(r, cmap["tipo"])) if "tipo" in cmap else ""

        doc_str = str(doc_raw).replace("\xa0", " ").strip() if doc_raw is not None else ""
        es_codocencia = "/" in doc_str
        primary_part = doc_str.split("/", 1)[0].strip() if es_codocencia else doc_str

        name_norm = norm_docente_name(primary_part)
        es_placeholder = is_docente_placeholder(name_norm, dni_raw)
        dni = norm_dni(dni_raw) if (trust_dni and not es_codocencia and not es_placeholder) else None

        rows.append(
            {
                "periodo": periodo,
                "periodo_ord": periodo_sort_key(periodo),
                "es_verano": is_verano(periodo),
                "codcur": codcur,
                "seccion": sec,
                "docente_raw": name_norm,
                "dni_raw": dni,
                "signature": docente_name_signature(name_norm) if not es_placeholder else "",
                "tipo_clase": tipo_raw,
                "es_teoria": tipo_raw in {"T", "TEO", "TEORIA"},
                "es_placeholder": es_placeholder,
                "es_codocencia": es_codocencia,
                "archivo_origen": path.name,
            }
        )

    wb.close()
    return rows


def _select_primary_per_section(blocks: list[dict[str, object]]) -> pd.DataFrame:
    """Selecciona el docente principal por `(periodo, codcur, seccion)`."""
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for b in blocks:
        grouped[(b["periodo"], b["codcur"], b["seccion"])].append(b)

    records: list[dict[str, object]] = []
    for (periodo, codcur, sec), grp in grouped.items():
        valid = [b for b in grp if not b["es_placeholder"]]
        if not valid:
            # Toda la sección es placeholder (ej. SI322-V/W con 'NN')
            sample = grp[0]
            records.append(
                {
                    "periodo": periodo,
                    "periodo_ord": sample["periodo_ord"],
                    "es_verano": sample["es_verano"],
                    "codcur": codcur,
                    "seccion": sec,
                    "docente_norm_sel": None,
                    "dni_sel": None,
                    "signature_sel": None,
                    "es_placeholder": True,
                    "es_codocencia": False,
                    "n_docentes_seccion": 0,
                    "archivo_origen": sample["archivo_origen"],
                }
            )
            continue

        # Priorizar bloques de teoría; si no hay teoría, usar todos los bloques válidos
        teoria = [b for b in valid if b["es_teoria"]]
        pool = teoria if teoria else valid

        # Contar bloques por docente dentro del pool elegido
        counts = Counter(b["signature"] or b["docente_raw"] for b in pool)
        winner_key = counts.most_common(1)[0][0]
        winner_rows = [b for b in pool if (b["signature"] or b["docente_raw"]) == winner_key]
        # Preferir una fila con DNI válido si existe
        winner_with_dni = [b for b in winner_rows if b["dni_raw"]]
        win = winner_with_dni[0] if winner_with_dni else winner_rows[0]

        n_distinct_all = len({b["signature"] or b["docente_raw"] for b in valid})
        records.append(
            {
                "periodo": periodo,
                "periodo_ord": win["periodo_ord"],
                "es_verano": win["es_verano"],
                "codcur": codcur,
                "seccion": sec,
                "docente_norm_sel": win["docente_raw"],
                "dni_sel": win["dni_raw"],
                "signature_sel": win["signature"],
                "es_placeholder": False,
                "es_codocencia": any(b["es_codocencia"] for b in winner_rows),
                "n_docentes_seccion": n_distinct_all,
                "archivo_origen": win["archivo_origen"],
            }
        )

    return pd.DataFrame(records)


def _resolve_identities(df: pd.DataFrame) -> pd.DataFrame:
    """Asigna `docente_id` y `docente_canonico` consistentes usando DNI y firma de nombre."""
    valid = df[~df["es_placeholder"]].copy()

    # 1. Nombre canónico por DNI (el nombre más largo/frecuente entre filas con ese DNI)
    dni_names: dict[str, Counter] = defaultdict(Counter)
    sig_dnis: dict[str, Counter] = defaultdict(Counter)
    sig_names: dict[str, Counter] = defaultdict(Counter)

    for _, r in valid.iterrows():
        nm = r["docente_norm_sel"] if pd.notna(r["docente_norm_sel"]) else None
        dni = r["dni_sel"] if pd.notna(r["dni_sel"]) and str(r["dni_sel"]).strip() else None
        sig = r["signature_sel"] if pd.notna(r["signature_sel"]) and str(r["signature_sel"]).strip() else None
        if dni and nm:
            dni_names[dni][nm] += 1
        if sig and dni:
            sig_dnis[sig][dni] += 1
        if sig and nm:
            sig_names[sig][nm] += 1

    dni_to_canon: dict[str, str] = {}
    for dni, cnt in dni_names.items():
        # Preferir mayor frecuencia y, en empate, nombre más completo
        dni_to_canon[dni] = max(cnt.items(), key=lambda kv: (kv[1], len(kv[0])))[0]

    sig_to_dni: dict[str, str] = {
        sig: cnt.most_common(1)[0][0] for sig, cnt in sig_dnis.items()
    }
    sig_to_canon: dict[str, str] = {
        sig: max(cnt.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        for sig, cnt in sig_names.items()
    }

    doc_ids: list[Optional[str]] = []
    doc_canons: list[Optional[str]] = []
    dnis_resolved: list[Optional[str]] = []

    for _, r in df.iterrows():
        if r["es_placeholder"]:
            doc_ids.append(None)
            doc_canons.append(None)
            dnis_resolved.append(None)
            continue
        dni = r["dni_sel"] if pd.notna(r["dni_sel"]) and str(r["dni_sel"]).strip() else None
        sig = r["signature_sel"] if pd.notna(r["signature_sel"]) and str(r["signature_sel"]).strip() else ""
        nm = r["docente_norm_sel"] if pd.notna(r["docente_norm_sel"]) else ""
        if not dni and sig in sig_to_dni:
            dni = sig_to_dni[sig]

        if dni:
            doc_ids.append(dni)
            doc_canons.append(dni_to_canon.get(dni, nm))
            dnis_resolved.append(dni)
        else:
            doc_ids.append(f"NOM_{sig.replace(' ', '_')}" if sig else None)
            doc_canons.append(sig_to_canon.get(sig, nm))
            dnis_resolved.append(None)

    out = df.copy()
    out["dni"] = dnis_resolved
    out["docente_id"] = doc_ids
    out["docente_canonico"] = doc_canons
    out = out.drop(columns=["docente_norm_sel", "dni_sel", "signature_sel"])
    return out.sort_values(["periodo_ord", "codcur", "seccion"]).reset_index(drop=True)


def ingest_cargas_docentes(
    cargas_dir: Path = config.CARGAS_DIR,
    df_actas_sec: Optional[pd.DataFrame] = None,
) -> dict[str, pd.DataFrame]:
    """
    Lee todos los archivos de `data/raw/cargas_horarias/` (incluyendo subcarpetas por periodo),
    resuelve docente principal e identidad, y opcionalmente cruza con `df_actas_sec`.
    """
    if not cargas_dir.exists():
        return {
            "fact_carga_docentes": pd.DataFrame(),
            "fact_docente_seccion_actas": pd.DataFrame(),
            "fact_docente_seccion_esp_actas": pd.DataFrame(),
        }

    # Agrupar archivos por periodo (busca recursivamente en subcarpetas por periodo)
    files_by_period: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(cargas_dir.rglob("*.xlsx")):
        if path.name.startswith("~$") or "siga_oera" in path.name.lower():
            continue
        per = norm_periodo(path.parent.name) or norm_periodo(path.name)
        if not per:
            continue
        files_by_period[per].append(path)

    all_blocks: list[dict[str, object]] = []
    for per, paths in sorted(files_by_period.items(), key=lambda kv: periodo_sort_key(kv[0])):
        # Ordenar para que el archivo oficial con DNI vaya primero (antes de 'sin_dni')
        paths_sorted = sorted(paths, key=lambda p: ("sin_dni" in p.name.lower(), p.name))
        seen_keys: set[tuple[str, str, str]] = set()
        for path in paths_sorted:
            blocks = _parse_single_carga(path, per)
            if not seen_keys:
                all_blocks.extend(blocks)
                seen_keys.update((b["periodo"], b["codcur"], b["seccion"]) for b in blocks)
            else:
                # Complementar solo secciones ausentes del archivo principal del periodo
                extra = [b for b in blocks if (b["periodo"], b["codcur"], b["seccion"]) not in seen_keys]
                all_blocks.extend(extra)
                seen_keys.update((b["periodo"], b["codcur"], b["seccion"]) for b in extra)

    df_sec_raw = _select_primary_per_section(all_blocks)
    df_carga = _resolve_identities(df_sec_raw)

    # Cruzar con actas agregadas por (periodo, codcur, seccion) y por especialidad (periodo, especialidad, codcur, seccion)
    df_joined = pd.DataFrame()
    df_joined_esp = pd.DataFrame()
    if df_actas_sec is not None and not df_actas_sec.empty:
        # Excluir filas consolidadas salvo periodos sin detalle (24-3)
        periodos_detalle = set(df_actas_sec.loc[~df_actas_sec["es_consolidado"], "periodo"].unique())
        mask = (~df_actas_sec["es_consolidado"]) | (~df_actas_sec["periodo"].isin(periodos_detalle))
        a_filt = df_actas_sec.loc[mask].copy()

        a_agg = (
            a_filt.groupby(["periodo", "periodo_ord", "es_verano", "codcur", "seccion"], as_index=False)
            .agg(
                nombre_curso=("nombre_curso", "first"),
                matriculados=("matriculados", "sum"),
                aprobados=("aprobados", "sum"),
                desaprobados=("desaprobados_real", "sum"),
                retiros_total=("retiros_total", lambda s: s.sum(min_count=1)),
            )
        )
        a_agg["pct_aprob_sec"] = (a_agg["aprobados"] / a_agg["matriculados"]).round(6)
        a_agg["pct_desa_sec"] = (a_agg["desaprobados"] / a_agg["matriculados"]).round(6)
        a_agg["pct_retiro_sec"] = (a_agg["retiros_total"] / a_agg["matriculados"]).round(6)

        df_joined = df_carga.merge(
            a_agg[
                [
                    "periodo", "codcur", "seccion", "nombre_curso",
                    "matriculados", "aprobados", "desaprobados", "retiros_total",
                    "pct_aprob_sec", "pct_desa_sec", "pct_retiro_sec",
                ]
            ],
            on=["periodo", "codcur", "seccion"],
            how="inner",
        )
        df_joined = df_joined.sort_values(["periodo_ord", "codcur", "seccion"]).reset_index(drop=True)

        # Tabla granular por especialidad (solo filas no consolidadas con I1..I4)
        esps_valid = set(config.ESPECIALIDADES)
        a_esp_filt = df_actas_sec.loc[
            (~df_actas_sec["es_consolidado"])
            & (df_actas_sec["matriculados"] > 0)
            & (df_actas_sec["especialidad"].isin(esps_valid))
        ].copy()
        if not a_esp_filt.empty:
            a_esp = (
                a_esp_filt.groupby(
                    ["periodo", "periodo_ord", "es_verano", "especialidad", "codcur", "seccion"],
                    as_index=False,
                )
                .agg(
                    nombre_curso=("nombre_curso", "first"),
                    matriculados=("matriculados", "sum"),
                    aprobados=("aprobados", "sum"),
                    desaprobados=("desaprobados_real", "sum"),
                    retiros_total=("retiros_total", lambda s: s.sum(min_count=1)),
                )
            )
            a_esp["pct_aprob_esp_sec"] = (a_esp["aprobados"] / a_esp["matriculados"]).round(6)
            a_esp["pct_desa_esp_sec"] = (a_esp["desaprobados"] / a_esp["matriculados"]).round(6)
            a_esp["pct_retiro_esp_sec"] = (a_esp["retiros_total"] / a_esp["matriculados"]).round(6)

            sec_ctx = (
                a_esp.groupby(["periodo", "codcur", "seccion"], as_index=False)
                .agg(
                    mat_seccion=("matriculados", "sum"),
                    desa_seccion=("desaprobados", "sum"),
                    n_esp_en_seccion=("especialidad", "nunique"),
                )
            )
            sec_ctx["pct_desa_sec"] = (sec_ctx["desa_seccion"] / sec_ctx["mat_seccion"]).round(6)
            a_esp = a_esp.merge(
                sec_ctx[["periodo", "codcur", "seccion", "mat_seccion", "pct_desa_sec", "n_esp_en_seccion"]],
                on=["periodo", "codcur", "seccion"],
                how="left",
            )
            a_esp["share_esp_en_seccion"] = (a_esp["matriculados"] / a_esp["mat_seccion"]).round(6)

            df_joined_esp = df_carga.merge(
                a_esp[
                    [
                        "periodo", "especialidad", "codcur", "seccion", "nombre_curso",
                        "matriculados", "aprobados", "desaprobados", "retiros_total",
                        "pct_aprob_esp_sec", "pct_desa_esp_sec", "pct_retiro_esp_sec",
                        "mat_seccion", "pct_desa_sec", "n_esp_en_seccion", "share_esp_en_seccion",
                    ]
                ],
                on=["periodo", "codcur", "seccion"],
                how="inner",
            )
            df_joined_esp = df_joined_esp.sort_values(
                ["periodo_ord", "codcur", "seccion", "especialidad"]
            ).reset_index(drop=True)

    return {
        "fact_carga_docentes": df_carga,
        "fact_docente_seccion_actas": df_joined,
        "fact_docente_seccion_esp_actas": df_joined_esp,
    }
