"""Motor heurístico de estimación de alumnos **habilitados** por `(especialidad, codcur)`.

Combina 3 componentes explícitos basados en el grafo de prerrequisitos por carrera (`I1..I4`):
  1. `hab_desaprobados`: quienes jalaron en `t-1` (+ rezago de `t-2` no aprobado en `t-1`).
  2. `hab_prereq_reciente`: quienes acaban de aprobar el/los prerrequisito(s) en `t-1`
     (o cohorte ingresante para cursos de 1er ciclo sin prerrequisito).
  3. `hab_nivelacion`: stock rezagado de quienes aprobaron el prerrequisito en `t-2`/`t-3`
     y aún no han aprobado el curso (acotado para evitar explosión en electivos/generales).
  4. `ajuste_verano`: efecto del ciclo de verano intermedio (`- aprob_verano(curso) + aprob_verano(prereq)`).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config


def _norm_opt_code(val: object) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().upper()
    return s if s else None


def build_specialty_prereq_graph(
    dim_planes: pd.DataFrame,
    dim_cursos: pd.DataFrame,
    dim_equiv: pd.DataFrame,
    actas_esp_hist: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[tuple[str, str], list[str]], dict[str, list[str]]]:
    """
    Construye el grafo `(especialidad, codcur, ciclo, es_electivo, prereq_1, prereq_2)`
    priorizando `dim_planes_estudio` (respeta CND-001/002/003 y prerrequisitos por carrera)
    y agregando cursos legacy 2018 que registraron matrícula real en DIRCE.
    """
    deleted = set(config.PLAN_DELETED_COURSES.keys())
    replaced = set(config.PLAN_CODE_REPLACEMENTS.keys())

    records: dict[tuple[str, str], dict[str, object]] = {}

    if dim_planes is not None and not dim_planes.empty:
        for _, r in dim_planes.iterrows():
            esp = str(r["especialidad"])
            cod = str(r["codcur"])
            if esp not in config.ESPECIALIDADES or (esp, cod) in deleted or (esp, cod) in replaced:
                continue
            p1 = _norm_opt_code(r.get("prereq_1"))
            p2 = _norm_opt_code(r.get("prereq_2"))
            # Nunca apuntar a códigos eliminados/reemplazados
            if p1 and (esp, p1) in config.PLAN_CODE_REPLACEMENTS:
                p1 = str(config.PLAN_CODE_REPLACEMENTS[(esp, p1)]["codcur_reemplazo"])
            if p2 and (esp, p2) in config.PLAN_CODE_REPLACEMENTS:
                p2 = str(config.PLAN_CODE_REPLACEMENTS[(esp, p2)]["codcur_reemplazo"])
            ciclo = int(r["ciclo"]) if pd.notna(r.get("ciclo")) else None
            records[(esp, cod)] = {
                "especialidad": esp,
                "codcur": cod,
                "ciclo": ciclo,
                "es_electivo": bool(r.get("es_electivo", False)),
                "prereq_1": p1,
                "prereq_2": p2,
                "fuente_grafo": "plan_2026",
            }

    # Fallback legacy: cursos vistos en actas históricas recientes (>= 24-1) por especialidad
    dim_map = dim_cursos.set_index("codcur").to_dict("index") if not dim_cursos.empty else {}
    if actas_esp_hist is not None and not actas_esp_hist.empty:
        recent = actas_esp_hist[
            (~actas_esp_hist["es_verano"])
            & (actas_esp_hist["periodo_ord"] >= 241)
            & (actas_esp_hist["matriculados"] > 0)
        ]
        pairs = recent[["especialidad", "codcur"]].drop_duplicates()
        for _, pr in pairs.iterrows():
            esp = str(pr["especialidad"])
            cod = str(pr["codcur"])
            if esp not in config.ESPECIALIDADES or (esp, cod) in records:
                continue
            if (esp, cod) in deleted or (esp, cod) in replaced:
                continue
            dinfo = dim_map.get(cod, {})
            c_val = dinfo.get(f"ciclo_{esp.lower()}")
            ciclo = int(c_val) if pd.notna(c_val) else None
            p1 = _norm_opt_code(dinfo.get("prereq_1"))
            p2 = _norm_opt_code(dinfo.get("prereq_2"))
            records[(esp, cod)] = {
                "especialidad": esp,
                "codcur": cod,
                "ciclo": ciclo,
                "es_electivo": bool(ciclo is None),
                "prereq_1": p1,
                "prereq_2": p2,
                "fuente_grafo": "legacy_dirce",
            }

    # Mapa de equivalencias: codcur_nuevo -> lista de codcur_antiguo
    equiv_esp: dict[tuple[str, str], list[str]] = {}
    equiv_global: dict[str, list[str]] = {}
    if dim_equiv is not None and not dim_equiv.empty:
        for (esp, c_new), grp in dim_equiv.groupby(["especialidad", "codcur_nuevo"]):
            equiv_esp[(str(esp), str(c_new))] = sorted(set(str(x) for x in grp["codcur_antiguo"].dropna()))
        for c_new, grp in dim_equiv.groupby("codcur_nuevo"):
            equiv_global[str(c_new)] = sorted(set(str(x) for x in grp["codcur_antiguo"].dropna()))

    df_graph = (
        pd.DataFrame(list(records.values()))
        .sort_values(["especialidad", "ciclo", "codcur"], na_position="last")
        .reset_index(drop=True)
    )
    return df_graph, equiv_esp, equiv_global


def _build_period_lookup(df_per: pd.DataFrame | None) -> dict[tuple[str, str], dict[str, float]]:
    if df_per is None or df_per.empty:
        return {}
    agg = (
        df_per.groupby(["especialidad", "codcur"], as_index=False)
        .agg(
            matriculados=("matriculados", "sum"),
            aprobados=("aprobados", "sum"),
            desaprobados=("desaprobados", "sum"),
        )
    )
    out: dict[tuple[str, str], dict[str, float]] = {}
    for _, r in agg.iterrows():
        out[(str(r["especialidad"]), str(r["codcur"]))] = {
            "mat": float(r["matriculados"]),
            "aprob": float(r["aprobados"]),
            "desa": float(r["desaprobados"]),
        }
    return out


def _get_metric_with_equiv(
    lookup: dict[tuple[str, str], dict[str, float]],
    esp: str,
    cod: str,
    metric: str,
    equiv_esp: dict[tuple[str, str], list[str]],
    equiv_global: dict[str, list[str]],
) -> float:
    """Obtiene aprobados/desaprobados/matriculados sumando equivalentes antiguos si existen."""
    val = float(lookup.get((esp, cod), {}).get(metric, 0.0))
    olds = equiv_esp.get((esp, cod)) or equiv_global.get(cod) or []
    if not olds:
        return val
    # Si hay equivalencia compuesta (ej. SI422 <- SI203 + SI301), tomar cuello de botella
    old_vals = [float(lookup.get((esp, oc), {}).get(metric, 0.0)) for oc in olds]
    if len(old_vals) > 1 and sum(1 for v in old_vals if v > 0) >= 2:
        old_eff = 0.75 * min(old_vals) + 0.25 * max(old_vals)
    else:
        old_eff = sum(old_vals)
    return val + old_eff


def _prereq_flow(
    lookup: dict[tuple[str, str], dict[str, float]],
    esp: str,
    p1: str | None,
    p2: str | None,
    metric: str,
    equiv_esp: dict[tuple[str, str], list[str]],
    equiv_global: dict[str, list[str]],
) -> float:
    if not p1:
        return 0.0
    v1 = _get_metric_with_equiv(lookup, esp, p1, metric, equiv_esp, equiv_global)
    if not p2 or p2 == p1:
        return v1
    v2 = _get_metric_with_equiv(lookup, esp, p2, metric, equiv_esp, equiv_global)
    return 0.75 * min(v1, v2) + 0.25 * max(v1, v2)


def compute_habilitados_period(
    df_graph: pd.DataFrame,
    equiv_esp: dict[tuple[str, str], list[str]],
    equiv_global: dict[str, list[str]],
    df_t1: pd.DataFrame,
    df_t2: pd.DataFrame,
    df_t3: pd.DataFrame,
    target_periodo: str,
    df_verano: pd.DataFrame | None = None,
    max_ciclo_by_esp: dict[str, int] | None = None,
) -> pd.DataFrame:
    """
    Calcula los alumnos habilitados por `(especialidad, codcur)` para `target_periodo`
    usando los 3 ciclos regulares previos (`t-1`, `t-2`, `t-3`) y opcionalmente el verano intermedio.
    """
    max_ciclo_by_esp = max_ciclo_by_esp or {}
    paridad = "-1" if str(target_periodo).endswith("-1") else "-2"
    cohortes_ing = config.COHORTE_INGRESANTES_DEFAULT[paridad]

    lk1 = _build_period_lookup(df_t1)
    lk2 = _build_period_lookup(df_t2)
    lk3 = _build_period_lookup(df_t3)
    lk_v = _build_period_lookup(df_verano)

    # Estimar cohorte efectiva que aprobó 1er ciclo en t-1 por especialidad (para cursos de 2do ciclo sin prereq)
    cohort_t1_aprob: dict[str, float] = {}
    for e in config.ESPECIALIDADES:
        c1_codes = df_graph[(df_graph["especialidad"] == e) & (df_graph["ciclo"] == 1)]["codcur"].tolist()
        vals = [lk1.get((e, c), {}).get("aprob", 0.0) for c in c1_codes if lk1.get((e, c), {}).get("aprob", 0.0) > 0]
        cohort_t1_aprob[e] = float(np.median(vals)) if vals else float(cohortes_ing.get(e, 30))

    rows: list[dict[str, object]] = []
    for _, gr in df_graph.iterrows():
        esp = str(gr["especialidad"])
        cod = str(gr["codcur"])
        ciclo = int(gr["ciclo"]) if pd.notna(gr["ciclo"]) else None
        es_elec = bool(gr["es_electivo"])
        p1 = _norm_opt_code(gr["prereq_1"])
        p2 = _norm_opt_code(gr["prereq_2"])

        # Respetar madurez de cohorte (ej. I4 hasta ciclo 2 en 26-2 y hasta ciclo 3 en 27-1)
        max_c = max_ciclo_by_esp.get(esp)
        if max_c is not None and (ciclo is None or ciclo > max_c):
            continue

        # Datos del propio curso en t-1 y t-2
        aprob_t1 = _get_metric_with_equiv(lk1, esp, cod, "aprob", equiv_esp, equiv_global)
        desa_t1 = _get_metric_with_equiv(lk1, esp, cod, "desa", equiv_esp, equiv_global)
        mat_t1 = _get_metric_with_equiv(lk1, esp, cod, "mat", equiv_esp, equiv_global)
        aprob_t2 = _get_metric_with_equiv(lk2, esp, cod, "aprob", equiv_esp, equiv_global)
        desa_t2 = _get_metric_with_equiv(lk2, esp, cod, "desa", equiv_esp, equiv_global)
        mat_t2 = _get_metric_with_equiv(lk2, esp, cod, "mat", equiv_esp, equiv_global)
        mat_t3 = _get_metric_with_equiv(lk3, esp, cod, "mat", equiv_esp, equiv_global)

        hist_mats = [v for v in (mat_t1, mat_t2, mat_t3) if v > 0]
        mat_hist_esp = float(np.mean(hist_mats)) if hist_mats else 0.0
        cohorte_esp = float(cohortes_ing.get(esp, 30))

        # 1. Desaprobados (han jalado en t-1 + rezago de t-2 no recuperado en t-1)
        hab_desap = desa_t1 + 0.35 * max(0.0, desa_t2 - 0.50 * aprob_t1)

        # 2. Prerrequisito recién aprobado en t-1 (o cohorte ingresante para ciclo 1)
        # Filtrar prerrequisitos fantasma/aún no ofertados (sin datos históricos en t-1..t-3 en esa especialidad)
        def _has_hist(p_code: str | None) -> bool:
            if not p_code:
                return False
            return (
                _get_metric_with_equiv(lk1, esp, p_code, "mat", equiv_esp, equiv_global)
                + _get_metric_with_equiv(lk2, esp, p_code, "mat", equiv_esp, equiv_global)
                + _get_metric_with_equiv(lk3, esp, p_code, "mat", equiv_esp, equiv_global)
            ) > 0.0

        p1_ok = p1 if _has_hist(p1) else None
        p2_ok = p2 if _has_hist(p2) else None
        if not p1_ok and p2_ok:
            p1_ok, p2_ok = p2_ok, None

        if p1_ok:
            ap_pre_t1 = _prereq_flow(lk1, esp, p1_ok, p2_ok, "aprob", equiv_esp, equiv_global)
            ap_pre_t2 = _prereq_flow(lk2, esp, p1_ok, p2_ok, "aprob", equiv_esp, equiv_global)
            ap_pre_t3 = _prereq_flow(lk3, esp, p1_ok, p2_ok, "aprob", equiv_esp, equiv_global)
            hab_pre_rec = ap_pre_t1

            # 3. Nivelación / rezago de quienes aprobaron el prereq en t-2/t-3 y aún no aprobaron el curso
            raw_niv = max(
                0.0,
                0.70 * ap_pre_t2 + 0.35 * ap_pre_t3 - 0.85 * aprob_t1 - 0.35 * aprob_t2,
            )
            cap_niv = 1.5 * max(mat_hist_esp, cohorte_esp)
            hab_niv = min(raw_niv, cap_niv)
        else:
            if ciclo == 1:
                hab_pre_rec = cohorte_esp
                hab_niv = 0.0
            elif ciclo == 2:
                hab_pre_rec = cohort_t1_aprob.get(esp, cohorte_esp)
                hab_niv = 0.25 * max(0.0, mat_hist_esp - aprob_t1)
            elif ciclo is not None and ciclo >= 3:
                ref_c = max(mat_hist_esp, 0.85 * cohort_t1_aprob.get(esp, cohorte_esp))
                hab_pre_rec = min(ref_c, max(cohort_t1_aprob.get(esp, cohorte_esp), mat_hist_esp))
                hab_niv = 0.25 * max(0.0, mat_hist_esp - aprob_t1)
            else:
                # Electivos / extracurriculares sin prerrequisito
                hab_pre_rec = max(0.0, mat_hist_esp - 0.50 * aprob_t1) if mat_hist_esp > 0 else 0.0
                hab_niv = 0.0

        # 4. Ajuste del ciclo de verano intermedio (-aprobados en el curso + aprobados del prereq)
        ap_ver_cur = _get_metric_with_equiv(lk_v, esp, cod, "aprob", equiv_esp, equiv_global) if lk_v else 0.0
        ap_ver_pre = (
            _prereq_flow(lk_v, esp, p1_ok, p2_ok, "aprob", equiv_esp, equiv_global) if (lk_v and p1_ok) else 0.0
        )
        adj_ver = ap_ver_pre - ap_ver_cur

        hd_i = int(round(hab_desap))
        hp_i = int(round(hab_pre_rec))
        hn_i = int(round(hab_niv))
        av_i = int(round(adj_ver))
        hab_pre_ver = hd_i + hp_i + hn_i
        hab_tot = max(0, hab_pre_ver + av_i)

        # Categoría para calibración de tasa de absorción
        if es_elec or ciclo is None:
            cat_abs = "ELECTIVO"
        elif ciclo == 1:
            cat_abs = "CICLO_1"
        elif ciclo <= 5:
            cat_abs = "CICLO_2_5"
        else:
            cat_abs = "CICLO_6_10"

        rows.append(
            {
                "periodo_objetivo": target_periodo,
                "especialidad": esp,
                "codcur": cod,
                "ciclo_esp": ciclo,
                "es_electivo": es_elec,
                "cat_absorcion": cat_abs,
                "prereq_1_esp": p1,
                "prereq_2_esp": p2,
                "hab_desaprobados": hd_i,
                "hab_prereq_reciente": hp_i,
                "hab_nivelacion": hn_i,
                "habilitados_pre_verano": hab_pre_ver,
                "ajuste_verano": av_i,
                "habilitados_total": hab_tot,
                "mat_hist_esp_prom": round(mat_hist_esp, 1),
            }
        )

    return pd.DataFrame(rows)


def compute_absorption_rates(
    val_global: pd.DataFrame,
    prior_k: float = 80.0,
) -> tuple[dict[str, float], dict[str, float]]:
    """
    Calibra tasas empíricas de matrícula sobre habilitados (`mat_26_2 / hab_26_2`)
    encogidas hacia la mediana de cada bucket (`CICLO_1`, `CICLO_2_5`, `CICLO_6_10`, `ELECTIVO`).
    """
    valid = val_global[(val_global["habilitados_total"] >= 10) & (val_global["mat_26_2"] > 0)].copy()
    valid["raw_rate"] = (valid["mat_26_2"] / valid["habilitados_total"]).clip(0.10, 1.00)

    global_med = float(valid["raw_rate"].median()) if not valid.empty else 0.55
    bucket_rates: dict[str, float] = {}
    for cat in ("CICLO_1", "CICLO_2_5", "CICLO_6_10", "ELECTIVO"):
        sub = valid[valid["cat_absorcion"] == cat]
        bucket_rates[cat] = float(sub["raw_rate"].median()) if len(sub) >= 3 else global_med

    course_rates: dict[str, float] = {}
    for _, r in val_global.iterrows():
        cod = str(r["codcur"])
        cat = str(r["cat_absorcion"])
        b_rate = bucket_rates.get(cat, global_med)
        hab = float(r["habilitados_total"])
        mat = float(r["mat_26_2"])
        if hab >= 10 and mat > 0:
            raw_r = float(np.clip(mat / hab, 0.10, 1.00))
            w = hab / (hab + prior_k)
            course_rates[cod] = round(w * raw_r + (1.0 - w) * b_rate, 4)
        else:
            course_rates[cod] = round(b_rate, 4)

    return course_rates, bucket_rates
