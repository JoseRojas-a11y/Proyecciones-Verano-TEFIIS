"""Modelado predictivo por **carrera (`I1..I4`) × sección × docente** con selección
automática de la mejor familia de regresión (lineal o no lineal) **para cada curso**.

Implementado íntegramente en `numpy` + `pandas` puros (sin dependencias externas).

Componentes principales:
1. `prepare_curriculum_aligned_history`: alinea el historial de actas respetando
   `CND-001` (elim. `SW601` en `I3`), `CND-002` (`SW401 → SI405` en `I3`),
   `CND-003` (`SI501=IO I / SI601=IO II`) y `dim_equivalencias`.
2. `infer_section_specialty_shares`: estima qué especialidades (`I1..I4`) componen
   cada sección `(codcur, seccion)` del periodo objetivo (priorizando la misma letra
   de sección histórica y `26-1` en cursos de 1er ciclo por el ingreso de `I4`).
3. `fit_specialty_within_section_effects`: estima diferenciales intra-sección
   `δ_e` y `δ_{e,c}` vía Empirical Bayes sobre secciones mixtas (mismo docente y examen).
4. `fit_residual_gbdt_esp` / `predict_residual_gbdt_esp`: corrector no lineal GBDT
   (árboles prof. 2 out-of-fold) consciente de especialidad, sección y docente.
5. `select_and_fit_course_models`: selecciona por curso mediante validación cruzada
   temporal estricta la mejor familia entre 7 modelos especializados:
     - `M1_ESTABLE_LOGIT_SHRINK`
     - `M2_DOCENTE_NO_LINEAL_GBDT`
     - `M3_LOGIT_TENDENCIA_NO_LINEAL`
     - `M4_ESTACIONAL_PARIDAD_NL`
     - `M5_CONJUNTO_REGULARIZADO_ESP`
     - `M6_EQUIVALENCIA_MALLA`
     - `M7_PRIOR_CARRERA_PREFIJO`
6. `reconcile_section_specialty_counts`: reconciliación entera exacta por sección
   preservando las tasas diferenciadas de cada carrera (error contable 0).
7. `backtest_career_section_26_1`: validación temporal estricta `<= 25-2 → 26-1`
   en los 3 niveles: `(esp, curso, secc)`, `(esp, curso)` y `(curso, secc)`.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

import config
from src.model_docentes import (
    _Depth2Tree,
    fit_professor_model,
    score_section_professors,
)
from src.utils_normalize import (
    allocate_int_by_shares,
    infer_course_specialty_shares,
)

MODEL_NAMES = (
    "M1_ESTABLE_LOGIT_SHRINK",
    "M2_DOCENTE_NO_LINEAL_GBDT",
    "M3_LOGIT_TENDENCIA_NO_LINEAL",
    "M4_ESTACIONAL_PARIDAD_NL",
    "M5_CONJUNTO_REGULARIZADO_ESP",
    "M6_EQUIVALENCIA_MALLA",
    "M7_PRIOR_CARRERA_PREFIJO",
)


def _logit(p: float | np.ndarray) -> float | np.ndarray:
    p_c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p_c / (1.0 - p_c))


def _sigmoid(z: float | np.ndarray) -> float | np.ndarray:
    z_c = np.clip(z, -6.0, 6.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _prefijo(codcur: str) -> str:
    m = re.match(r"^([A-Z]+)", str(codcur).upper())
    return m.group(1) if m else "OTR"


def _ewm_rate_from_series(
    df_sub: pd.DataFrame,
    num_col: str,
    den_col: str,
    target_paridad: str = "-2",
    decay: float = 0.72,
    paridad_boost: float = 1.35,
) -> tuple[float, float, int]:
    """Calcula tasa EWM ponderada por recencia, paridad y tamaño √n."""
    if df_sub.empty:
        return (np.nan, 0.0, 0)
    valid = df_sub[(df_sub[den_col] > 0) & df_sub[num_col].notna()].sort_values("periodo_ord")
    if valid.empty:
        return (np.nan, 0.0, 0)
    # Agrupar por periodo primero para no sobrepesar cursos con muchas secciones
    agg = (
        valid.groupby(["periodo", "periodo_ord"], as_index=False)
        .agg(num=(num_col, "sum"), den=(den_col, "sum"))
        .sort_values("periodo_ord")
    )
    n = len(agg)
    rec_w = np.array([decay ** (n - 1 - i) for i in range(n)], dtype=float)
    sea_w = np.where(agg["periodo"].str.endswith(target_paridad), paridad_boost, 1.0)
    size_w = np.sqrt(agg["den"].astype(float).values)
    w = rec_w * sea_w * size_w
    rates = np.clip(agg["num"].astype(float).values / agg["den"].astype(float).values, 0.0, 1.0)
    est = float(np.average(rates, weights=w))
    return (est, float(agg["den"].sum()), n)


def _ewm_logit_from_series(
    df_sub: pd.DataFrame,
    num_col: str,
    den_col: str,
    target_paridad: str = "-2",
    decay: float = 0.72,
    paridad_boost: float = 1.35,
) -> tuple[float, float, int]:
    """Calcula promedio EWM en espacio logit con suavizado de Laplace."""
    if df_sub.empty:
        return (np.nan, 0.0, 0)
    valid = df_sub[(df_sub[den_col] > 0) & df_sub[num_col].notna()].sort_values("periodo_ord")
    if valid.empty:
        return (np.nan, 0.0, 0)
    agg = (
        valid.groupby(["periodo", "periodo_ord"], as_index=False)
        .agg(num=(num_col, "sum"), den=(den_col, "sum"))
        .sort_values("periodo_ord")
    )
    n = len(agg)
    rec_w = np.array([decay ** (n - 1 - i) for i in range(n)], dtype=float)
    sea_w = np.where(agg["periodo"].str.endswith(target_paridad), paridad_boost, 1.0)
    den_v = agg["den"].astype(float).values
    num_v = agg["num"].astype(float).values
    w = rec_w * sea_w * np.sqrt(den_v)
    p_s = (num_v + 0.5) / (den_v + 1.0)
    z_v = _logit(p_s)
    return (float(np.average(z_v, weights=w)), float(den_v.sum()), n)


def _fit_damped_logit_trend(
    df_sub: pd.DataFrame,
    num_col: str,
    den_col: str,
    target_ord_idx: float,
    decay: float = 0.78,
    damping: float = 0.65,
    max_slope: float = 0.35,
    ridge_slope: float = 18.0,
) -> tuple[float, float, int]:
    """Ajusta tendencia lineal regularizada en espacio logit (no lineal en probabilidad)."""
    if df_sub.empty:
        return (np.nan, 0.0, 0)
    valid = df_sub[(df_sub[den_col] > 0) & df_sub[num_col].notna()]
    if valid.empty:
        return (np.nan, 0.0, 0)
    agg = (
        valid.groupby(["periodo", "periodo_ord"], as_index=False)
        .agg(num=(num_col, "sum"), den=(den_col, "sum"))
        .sort_values("periodo_ord")
    )
    n = len(agg)
    if n < 2:
        p_s = (float(agg["num"].iloc[0]) + 0.5) / (float(agg["den"].iloc[0]) + 1.0)
        return (float(_logit(p_s)), 0.0, n)

    t = np.arange(n, dtype=float)
    t_mean = float(np.mean(t))
    tc = t - t_mean
    den_v = agg["den"].astype(float).values
    num_v = agg["num"].astype(float).values
    p_s = (num_v + 0.5) / (den_v + 1.0)
    z = _logit(p_s)
    rec_w = np.array([decay ** (n - 1 - i) for i in range(n)], dtype=float)
    w = rec_w * np.sqrt(den_v)

    # Regresión ponderada ridge sobre la pendiente (evita extrapolaciones inestables)
    sw = float(np.sum(w))
    t_wmean = float(np.sum(w * tc) / sw)
    z_wmean = float(np.sum(w * z) / sw)
    num_s = float(np.sum(w * (tc - t_wmean) * (z - z_wmean)))
    den_s = float(np.sum(w * (tc - t_wmean) ** 2)) + ridge_slope
    slope = float(np.clip(num_s / den_s, -max_slope, max_slope))

    last_t_c = tc[-1] - t_wmean
    dt = max(1.0, float(target_ord_idx))
    z_pred = z_wmean + slope * (last_t_c + damping * dt)
    return (float(z_pred), slope, n)


def build_equiv_map(dim_equiv: pd.DataFrame | None) -> dict[str, list[str]]:
    """Construye mapa `codcur_nuevo -> [codcur_antiguo, ...]` combinando equivalencias y CND-002."""
    eq_map: dict[str, set[str]] = {}
    if dim_equiv is not None and not dim_equiv.empty:
        for cod_n, grp in dim_equiv.groupby("codcur_nuevo"):
            eq_map.setdefault(str(cod_n), set()).update(str(c) for c in grp["codcur_antiguo"].dropna().unique())
    for cod_n, olds in getattr(config, "CURSO_EQUIV_HIST_MAP_I3", {}).items():
        eq_map.setdefault(str(cod_n), set()).update(str(c) for c in olds)
    return {k: sorted(v) for k, v in eq_map.items()}


def prepare_curriculum_aligned_history(
    actas_sec: pd.DataFrame,
    dim_equiv: pd.DataFrame | None = None,
    max_periodo_ord: int = 261,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Normaliza el historial regular no consolidado por `(periodo, especialidad, codcur, seccion)`
    respetando los cambios curriculares:
      - CND-001: excluye `SW601` para `I3`.
      - CND-002: proyecta el historial de `SW401` (`<=25-2`) de `I3` como `SI405`.
      - CND-003: conserva `SI501` = IO I y `SI601` = IO II.
    """
    equiv_map = build_equiv_map(dim_equiv)
    esps_valid = set(config.ESPECIALIDADES)
    df = actas_sec[
        (~actas_sec["es_consolidado"])
        & (~actas_sec["es_verano"])
        & (actas_sec["periodo_ord"] <= max_periodo_ord)
        & (actas_sec["matriculados"] > 0)
        & (actas_sec["especialidad"].isin(esps_valid))
    ].copy()
    df["desaprobados"] = df["desaprobados_real"].astype(float)
    df["origen_hist"] = "DIRECTO"

    # CND-001: eliminar SW601 de proyección I3
    df = df[~((df["especialidad"] == "I3") & (df["codcur"] == "SW601"))].copy()

    # CND-002: proyectar historia I3 de SW401 (<=25-2) hacia SI405
    cnd_map = getattr(config, "CURSO_EQUIV_HIST_MAP_I3", {"SI405": ["SW401"]})
    extras: list[pd.DataFrame] = []
    for cod_nuevo, olds in cnd_map.items():
        sub_old = df[
            (df["especialidad"] == "I3")
            & (df["codcur"].isin(olds))
            & (df["periodo_ord"] <= 252)
        ].copy()
        if not sub_old.empty:
            sub_old["codcur"] = cod_nuevo
            sub_old["origen_hist"] = f"CND_002_{'_'.join(olds)}"
            extras.append(sub_old)

    if extras:
        df = pd.concat([df] + extras, ignore_index=True)

    df["pct_desa_esp_sec"] = (df["desaprobados"] / df["matriculados"]).clip(0.0, 1.0)
    df["pct_aprob_esp_sec"] = (df["aprobados"] / df["matriculados"]).clip(0.0, 1.0)
    df["prefijo"] = df["codcur"].map(_prefijo)
    return df.reset_index(drop=True), equiv_map


def align_doc_actas_esp(
    doc_actas_esp: pd.DataFrame,
    max_periodo_ord: int = 261,
) -> pd.DataFrame:
    """Alinea `fact_docente_seccion_esp_actas` con `CND-001` y `CND-002` (SW401→SI405 en I3)."""
    if doc_actas_esp.empty:
        return doc_actas_esp.copy()
    df = doc_actas_esp[
        (~doc_actas_esp["es_verano"])
        & (doc_actas_esp["periodo_ord"] <= max_periodo_ord)
        & (doc_actas_esp["matriculados"] > 0)
    ].copy()
    df = df[~((df["especialidad"] == "I3") & (df["codcur"] == "SW601"))].copy()
    cnd_map = getattr(config, "CURSO_EQUIV_HIST_MAP_I3", {"SI405": ["SW401"]})
    extras: list[pd.DataFrame] = []
    for cod_nuevo, olds in cnd_map.items():
        sub_old = df[
            (df["especialidad"] == "I3")
            & (df["codcur"].isin(olds))
            & (df["periodo_ord"] <= 252)
        ].copy()
        if not sub_old.empty:
            sub_old["codcur"] = cod_nuevo
            extras.append(sub_old)
    if extras:
        df = pd.concat([df] + extras, ignore_index=True)
    return df.reset_index(drop=True)


def infer_section_specialty_shares(
    v_target_sec: pd.DataFrame,
    actas_sec_aligned: pd.DataFrame,
    dim_planes: pd.DataFrame,
    dim_cursos: pd.DataFrame,
    pop_weights: dict[str, float],
    target_periodo: str = "26-2",
    max_periodo_ord: int = 261,
    i4_cohort: float = 26.0,
    max_ciclo_by_esp: dict[str, int] | None = None,
    decay: float = config.ESP_SECTION_SHARE_DECAY,
) -> pd.DataFrame:
    """
    Asigna `mat_esp_sec` por `(codcur, seccion, especialidad)` usando:
      1. Composición histórica exacta de la misma `(codcur, seccion)` (`>= 24-1`, `<= max_periodo_ord`).
         En cursos de 1er ciclo, si la sección existe en el último ciclo (`26-1`), prioriza
         `0.85` en el último ciclo + `0.15` en historial anterior (refleja reorganización por `I4`).
      2. Fallback a `infer_course_specialty_shares` (historial curso / equivalente / malla).
      3. Inyección controlada de cohorte `I4` en cursos de 2do ciclo de `I4` para `26-2`.
      4. Reconciliación entera exacta (`sum_e mat_{e,c,s} == mat_seccion`).
    """
    esps = config.ESPECIALIDADES
    max_ciclo_by_esp = max_ciclo_by_esp if max_ciclo_by_esp is not None else {"I4": 2}

    hist = actas_sec_aligned[
        (actas_sec_aligned["periodo_ord"] >= 241)
        & (actas_sec_aligned["periodo_ord"] <= max_periodo_ord)
    ].copy()
    last_per_ord = int(hist["periodo_ord"].max()) if not hist.empty else max_periodo_ord
    periodos_ord = sorted(hist["periodo_ord"].unique())
    per_rank = {p: len(periodos_ord) - 1 - i for i, p in enumerate(periodos_ord)}

    # Ciclos mínimos y pertenencia exclusiva por plan
    ciclo_cols = [c for c in ["ciclo_i1", "ciclo_i2", "ciclo_i3", "ciclo_i4"] if c in dim_cursos.columns]
    curso_ciclo_min: dict[str, float] = {}
    if not dim_cursos.empty and ciclo_cols:
        for _, r in dim_cursos.iterrows():
            vals = [float(r[c]) for c in ciclo_cols if pd.notna(r[c])]
            curso_ciclo_min[str(r["codcur"])] = min(vals) if vals else 10.0

    # Cursos de ciclo 2 en I4 y cursos permitidos en I4 hasta max_ciclo
    i4_max_c = max_ciclo_by_esp.get("I4")
    i4_allowed_courses: set[str] = set()
    i4_c2_courses: set[str] = set()
    plan_esps_by_cur: dict[str, set[str]] = {}
    if dim_planes is not None and not dim_planes.empty:
        for _, pr in dim_planes.iterrows():
            c = str(pr["codcur"])
            e = str(pr["especialidad"])
            if e in esps:
                plan_esps_by_cur.setdefault(c, set()).add(e)
            if e == "I4" and pd.notna(pr.get("ciclo")):
                cv = int(pr["ciclo"])
                if i4_max_c is None or cv <= i4_max_c:
                    i4_allowed_courses.add(c)
                if cv == 2:
                    i4_c2_courses.add(c)

    # Precalcular shares históricos por (codcur, seccion) y por curso
    sec_hist_map: dict[tuple[str, str], dict[str, float]] = {}
    sec_last_map: dict[tuple[str, str], dict[str, float]] = {}
    sec_older_map: dict[tuple[str, str], dict[str, float]] = {}
    sec_in_last: set[tuple[str, str]] = set()
    cur_hist_esps: dict[str, set[str]] = {}
    cur_hist_shares: dict[str, dict[str, float]] = {}

    if not hist.empty:
        for (c, s), grp in hist.groupby(["codcur", "seccion"]):
            key = (str(c), str(s))
            ws_all = {e: 0.0 for e in esps}
            ws_last = {e: 0.0 for e in esps}
            ws_old = {e: 0.0 for e in esps}
            for _, gr in grp.iterrows():
                e = str(gr["especialidad"])
                m = float(gr["matriculados"])
                po = int(gr["periodo_ord"])
                if e not in esps:
                    continue
                cur_hist_esps.setdefault(str(c), set()).add(e)
                wr = (decay ** per_rank[po]) * m
                ws_all[e] += wr
                if po == last_per_ord:
                    ws_last[e] += m
                    sec_in_last.add(key)
                else:
                    ws_old[e] += wr
            sa = sum(ws_all.values())
            if sa > 0:
                sec_hist_map[key] = {e: ws_all[e] / sa for e in esps}
            sl = sum(ws_last.values())
            if sl > 0:
                sec_last_map[key] = {e: ws_last[e] / sl for e in esps}
            so = sum(ws_old.values())
            if so > 0:
                sec_older_map[key] = {e: ws_old[e] / so for e in esps}

        # Shares a nivel curso (último ciclo con historia del curso)
        for c, grp in hist.groupby("codcur"):
            l_po = int(grp["periodo_ord"].max())
            g_l = grp[grp["periodo_ord"] == l_po]
            tot_m = float(g_l["matriculados"].sum())
            if tot_m > 0:
                sums = g_l.groupby("especialidad")["matriculados"].sum().to_dict()
                cur_hist_shares[str(c)] = {e: float(sums.get(e, 0.0)) / tot_m for e in esps}

    # También mapear cursos con equivalencias para fallback histórico
    all_rows: list[dict[str, object]] = []
    for codcur, grp_c in v_target_sec.groupby("codcur"):
        cod = str(codcur)
        c_min = curso_ciclo_min.get(cod, 10.0)
        tot_mat_cur = float(grp_c["matriculados"].sum())
        if tot_mat_cur <= 0:
            continue

        sec_shares_dict: dict[str, tuple[dict[str, float], str]] = {}
        for _, sr in grp_c.iterrows():
            sec = str(sr["seccion"])
            key = (cod, sec)
            if key in sec_hist_map:
                if c_min <= 1.0 and key in sec_last_map:
                    sl = sec_last_map[key]
                    if key in sec_older_map:
                        so = sec_older_map[key]
                        sh = {e: 0.85 * sl[e] + 0.15 * so[e] for e in esps}
                    else:
                        sh = dict(sl)
                    origen = "SECCION_HIST_26_1_PRIOR"
                else:
                    sh = dict(sec_hist_map[key])
                    origen = "SECCION_HIST_EXACTA"
            else:
                h_sh = cur_hist_shares.get(cod, {})
                sh = infer_course_specialty_shares(
                    codcur=cod,
                    hist_shares=h_sh,
                    planes_df=dim_planes,
                    pop_weights=pop_weights,
                    max_ciclo_by_esp=max_ciclo_by_esp,
                    total_mat=tot_mat_cur,
                    keys=esps,
                )
                origen = "FALLBACK_CURSO_MALLA"

            # Restricción: si el curso es exclusivo de 1 carrera en plan y nunca tuvo otras en actas
            pl_esps = plan_esps_by_cur.get(cod, set())
            h_esps = cur_hist_esps.get(cod, set())
            if len(pl_esps) == 1 and (not h_esps or h_esps.issubset(pl_esps)):
                only_e = next(iter(pl_esps))
                sh = {e: (1.0 if e == only_e else 0.0) for e in esps}

            # Restricción max_ciclo_by_esp para I4 (en 26-2 no puede haber I4 fuera de ciclos 1..2)
            if i4_max_c is not None and cod not in i4_allowed_courses and sh.get("I4", 0.0) > 0.0:
                sh["I4"] = 0.0

            s_sum = sum(sh.values())
            if s_sum <= 0:
                sh = infer_course_specialty_shares(
                    codcur=cod,
                    hist_shares={},
                    planes_df=dim_planes,
                    pop_weights=pop_weights,
                    max_ciclo_by_esp=max_ciclo_by_esp,
                    total_mat=tot_mat_cur,
                    keys=esps,
                )
            else:
                sh = {e: sh[e] / s_sum for e in esps}
            sec_shares_dict[sec] = (sh, origen)

        # Inyección controlada de cohorte I4 en cursos de 2do ciclo en 26-2
        if target_periodo == "26-2" and cod in i4_c2_courses and i4_cohort > 0:
            has_any_i4 = any(sh.get("I4", 0.0) > 0.01 for sh, _ in sec_shares_dict.values())
            if not has_any_i4:
                inj_total = min(float(i4_cohort), 0.40 * tot_mat_cur)
                # Priorizar secciones nuevas no presentes en el último ciclo (ej. 26-1)
                new_secs = [
                    str(sr["seccion"])
                    for _, sr in grp_c.iterrows()
                    if (cod, str(sr["seccion"])) not in sec_in_last
                ]
                if new_secs:
                    rem_inj = inj_total
                    for sec in sorted(new_secs):
                        m_s = float(grp_c.loc[grp_c["seccion"] == sec, "matriculados"].iloc[0])
                        if m_s <= 0 or rem_inj <= 0:
                            continue
                        take = min(rem_inj, 0.85 * m_s)
                        frac = take / m_s
                        sh, orig = sec_shares_dict[sec]
                        non_i4 = sum(v for k, v in sh.items() if k != "I4")
                        if non_i4 > 0:
                            sh_new = {
                                k: (frac if k == "I4" else v * (1.0 - frac) / non_i4)
                                for k, v in sh.items()
                            }
                            sec_shares_dict[sec] = (sh_new, f"{orig}+I4_SECC_NUEVA")
                            rem_inj -= take
                    # Si quedó remanente, repartir proporcionalmente en el resto
                    if rem_inj > 0.5:
                        other_secs = [
                            str(sr["seccion"])
                            for _, sr in grp_c.iterrows()
                            if str(sr["seccion"]) not in new_secs
                        ]
                        rem_mat = sum(
                            float(grp_c.loc[grp_c["seccion"] == sec, "matriculados"].iloc[0])
                            for sec in other_secs
                        )
                        if rem_mat > 0:
                            frac = min(0.35, rem_inj / rem_mat)
                            for sec in other_secs:
                                sh, orig = sec_shares_dict[sec]
                                non_i4 = sum(v for k, v in sh.items() if k != "I4")
                                if non_i4 > 0:
                                    sh_new = {
                                        k: (frac if k == "I4" else v * (1.0 - frac) / non_i4)
                                        for k, v in sh.items()
                                    }
                                    sec_shares_dict[sec] = (sh_new, f"{orig}+I4_INYECTADO")
                else:
                    # Sin sección nueva: repartir proporcionalmente en todas las secciones del curso
                    frac = min(0.40, inj_total / tot_mat_cur)
                    for sec in list(sec_shares_dict.keys()):
                        sh, orig = sec_shares_dict[sec]
                        non_i4 = sum(v for k, v in sh.items() if k != "I4")
                        if non_i4 > 0:
                            sh_new = {
                                k: (frac if k == "I4" else v * (1.0 - frac) / non_i4)
                                for k, v in sh.items()
                            }
                            sec_shares_dict[sec] = (sh_new, f"{orig}+I4_INYECTADO")

        # Reconciliar enteros por sección
        for _, sr in grp_c.iterrows():
            sec = str(sr["seccion"])
            m_s = int(sr["matriculados"])
            sh, orig = sec_shares_dict[sec]
            alloc = allocate_int_by_shares(m_s, sh, esps)
            n_esp = sum(1 for e in esps if alloc[e] > 0)
            for e in esps:
                me = alloc[e]
                if me <= 0:
                    continue
                all_rows.append(
                    {
                        "periodo": target_periodo,
                        "codcur": cod,
                        "nombre_curso": sr["nombre_curso"],
                        "seccion": sec,
                        "vacantes": int(sr["vacantes"]),
                        "mat_seccion": m_s,
                        "especialidad": e,
                        "matriculados": me,
                        "share_esp_en_seccion": round(me / m_s, 6) if m_s > 0 else 0.0,
                        "n_esp_en_seccion": n_esp,
                        "origen_share_seccion": orig,
                    }
                )

    return pd.DataFrame(all_rows).sort_values(["codcur", "seccion", "especialidad"]).reset_index(drop=True)


def build_real_section_specialty_counts_26_2(
    v_target_sec: pd.DataFrame,
    df_mat_pdf_esp_sec: pd.DataFrame,
    dim_planes: pd.DataFrame,
    pop_weights: dict[str, float],
    target_periodo: str = "26-2",
    max_ciclo_by_esp: dict[str, int] | None = None,
) -> pd.DataFrame:
    """
    Construye la asignación `(codcur, seccion, especialidad)` usando los conteos **reales**
    del Informe Oficial de Postmatrícula `2026-II` (PDF `07/09/2026`) conciliados con los
    totales actualizados de `vacantes_2026-2_consolidado.md` (`24/09/2026`, `11,505` mat.):

      - Caso A (`mat_pdf == mat_vac`): conteo entero **exacto** del PDF (`PDF_OFICIAL_EXACTO`).
      - Caso B (`mat_pdf > 0` y `mat_vac != mat_pdf`):
          * Si `mat_vac > mat_pdf`: fija el piso real en `matriculados_pdf` y reparte solo
            `delta = mat_vac - mat_pdf` según los shares exactos del PDF.
          * Si `0 < mat_vac < mat_pdf`: reescala los conteos del PDF a `mat_vac`.
          (`PDF_OFICIAL_AJUSTADO_24SEP`).
      - Caso C (`mat_pdf == 0` y `mat_vac > 0`):
          * Si el curso existe en otras secciones del PDF: usa sus shares reales del PDF
            (`PDF_OFICIAL_CURSO_SECC_NUEVA`).
          * Si el curso entero no figura en el PDF: fallback a malla (`FALLBACK_CURSO_MALLA`).
    """
    esps = config.ESPECIALIDADES
    max_ciclo_by_esp = max_ciclo_by_esp if max_ciclo_by_esp is not None else {"I4": 2}

    pdf_sec_map: dict[tuple[str, str], dict[str, int]] = {}
    pdf_cur_shares: dict[str, dict[str, float]] = {}
    if not df_mat_pdf_esp_sec.empty:
        for (c, s), grp in df_mat_pdf_esp_sec.groupby(["codcur", "seccion"]):
            pdf_sec_map[(str(c), str(s))] = {
                str(r["especialidad"]): int(r["matriculados_pdf"]) for _, r in grp.iterrows()
            }
        for c, grp in df_mat_pdf_esp_sec.groupby("codcur"):
            sums = grp.groupby("especialidad")["matriculados_pdf"].sum().to_dict()
            tot_c = float(sum(sums.values()))
            if tot_c > 0:
                pdf_cur_shares[str(c)] = {e: float(sums.get(e, 0.0)) / tot_c for e in esps}

    all_rows: list[dict[str, object]] = []
    for _, sr in v_target_sec.iterrows():
        cod = str(sr["codcur"])
        sec = str(sr["seccion"])
        m_vac = int(sr["matriculados"])
        if m_vac <= 0:
            continue

        key = (cod, sec)
        pdf_counts = pdf_sec_map.get(key, {})
        m_pdf = int(sum(pdf_counts.values()))

        if m_pdf > 0 and m_pdf == m_vac:
            alloc = {e: int(pdf_counts.get(e, 0)) for e in esps}
            origen = "PDF_OFICIAL_EXACTO"
        elif m_pdf > 0:
            sh = {e: float(pdf_counts.get(e, 0)) / m_pdf for e in esps}
            if m_vac > m_pdf:
                delta = m_vac - m_pdf
                add_alloc = allocate_int_by_shares(delta, sh, esps)
                alloc = {e: int(pdf_counts.get(e, 0)) + int(add_alloc[e]) for e in esps}
            else:
                alloc = allocate_int_by_shares(m_vac, sh, esps)
            origen = "PDF_OFICIAL_AJUSTADO_24SEP"
        elif cod in pdf_cur_shares:
            alloc = allocate_int_by_shares(m_vac, pdf_cur_shares[cod], esps)
            origen = "PDF_OFICIAL_CURSO_SECC_NUEVA"
        else:
            sh = infer_course_specialty_shares(
                codcur=cod,
                hist_shares={},
                planes_df=dim_planes,
                pop_weights=pop_weights,
                max_ciclo_by_esp=max_ciclo_by_esp,
                total_mat=float(m_vac),
                keys=esps,
            )
            alloc = allocate_int_by_shares(m_vac, sh, esps)
            origen = "FALLBACK_CURSO_MALLA"

        n_esp = sum(1 for e in esps if alloc[e] > 0)
        for e in esps:
            me = int(alloc[e])
            if me <= 0:
                continue
            all_rows.append(
                {
                    "periodo": target_periodo,
                    "codcur": cod,
                    "nombre_curso": sr["nombre_curso"],
                    "seccion": sec,
                    "vacantes": int(sr["vacantes"]),
                    "mat_seccion": m_vac,
                    "especialidad": e,
                    "matriculados": me,
                    "matriculados_pdf_07sep": int(pdf_counts.get(e, 0)),
                    "share_esp_en_seccion": round(me / m_vac, 6) if m_vac > 0 else 0.0,
                    "n_esp_en_seccion": n_esp,
                    "origen_share_seccion": origen,
                }
            )

    return pd.DataFrame(all_rows).sort_values(["codcur", "seccion", "especialidad"]).reset_index(drop=True)


def fit_specialty_within_section_effects(
    doc_actas_esp: pd.DataFrame,
    max_periodo_ord: int = 261,
    lam_global: float = config.ESP_DELTA_LAM_GLOBAL,
    lam_curso: float = config.ESP_DELTA_LAM_CURSO,
    clip_abs: float = config.ESP_DELTA_CLIP,
    decay: float = config.DOCENTE_DECAY_RECENCIA,
) -> tuple[dict[str, float], dict[tuple[str, str], float], pd.DataFrame]:
    """
    Estima diferenciales intra-sección `δ_e` y `δ_{e,c}` usando secciones mixtas
    donde 2+ carreras comparten **el mismo docente y el mismo examen**.
    """
    esps = config.ESPECIALIDADES
    if doc_actas_esp.empty:
        return {e: 0.0 for e in esps}, {}, pd.DataFrame()

    mixed = doc_actas_esp[
        (~doc_actas_esp["es_verano"])
        & (doc_actas_esp["periodo_ord"] <= max_periodo_ord)
        & (doc_actas_esp["matriculados"] >= 3)
        & (doc_actas_esp["n_esp_en_seccion"] >= 2)
    ].copy()
    if mixed.empty:
        return {e: 0.0 for e in esps}, {}, pd.DataFrame()

    periodos_ord = sorted(mixed["periodo_ord"].unique())
    per_rank = {p: len(periodos_ord) - 1 - i for i, p in enumerate(periodos_ord)}
    mixed["w"] = mixed["periodo_ord"].map(lambda p: decay ** per_rank[p]).values * mixed["matriculados"].astype(float).values
    mixed["resid"] = mixed["pct_desa_esp_sec"].astype(float) - mixed["pct_desa_sec"].astype(float)

    # Nivel 1: efecto global por carrera δ_e
    raw_de: dict[str, float] = {}
    w_de: dict[str, float] = {}
    for e in esps:
        sub = mixed[mixed["especialidad"] == e]
        if sub.empty:
            raw_de[e] = 0.0
            w_de[e] = 0.0
        else:
            ws = float(sub["w"].sum())
            raw_de[e] = float(np.sum(sub["w"].values * sub["resid"].values) / (ws + lam_global))
            w_de[e] = ws

    w_tot = sum(w_de.values())
    mean_de = sum(raw_de[e] * w_de[e] for e in esps) / w_tot if w_tot > 0 else 0.0
    delta_esp = {e: float(raw_de[e] - mean_de) for e in esps}

    # Nivel 2: efecto carrera × curso δ_{e,c} encogido hacia δ_e
    delta_ec: dict[tuple[str, str], float] = {}
    rows: list[dict[str, object]] = []
    for (e, c), grp in mixed.groupby(["especialidad", "codcur"]):
        e_s, c_s = str(e), str(c)
        w = grp["w"].values
        r = grp["resid"].values
        ws = float(np.sum(w))
        diff_raw = float(np.average(r, weights=w))
        d_base = delta_esp.get(e_s, 0.0)
        d_ec = d_base + float(np.sum(w * (r - d_base)) / (ws + lam_curso))
        d_ec_clip = float(np.clip(d_ec, -clip_abs, clip_abs))
        delta_ec[(e_s, c_s)] = d_ec_clip
        rows.append(
            {
                "especialidad": e_s,
                "codcur": c_s,
                "nombre_curso": grp["nombre_curso"].iloc[-1],
                "n_secc_mixtas": int(len(grp)),
                "total_mat_mixtas": int(grp["matriculados"].sum()),
                "peso_efectivo": round(ws, 1),
                "diff_desa_raw": round(diff_raw, 4),
                "delta_esp_global": round(d_base, 4),
                "delta_eb_final": round(d_ec_clip, 4),
            }
        )

    df_prof = (
        pd.DataFrame(rows)
        .sort_values(["codcur", "especialidad"])
        .reset_index(drop=True)
        if rows
        else pd.DataFrame()
    )
    return delta_esp, delta_ec, df_prof


def _build_gbdt_esp_features(
    df_scored: pd.DataFrame,
    dim_cursos: pd.DataFrame,
) -> np.ndarray:
    """Features no lineales (16) para el corrector residual GBDT consciente de carrera."""
    ciclo_cols = [c for c in ["ciclo_i1", "ciclo_i2", "ciclo_i3", "ciclo_i4"] if c in dim_cursos.columns]
    c_map: dict[str, dict[str, float]] = {}
    if not dim_cursos.empty:
        for _, r in dim_cursos.iterrows():
            cm: dict[str, float] = {"creditos": float(r["creditos"]) if pd.notna(r.get("creditos")) else 3.0}
            vals = []
            for e in config.ESPECIALIDADES:
                col = f"ciclo_{e.lower()}"
                if col in ciclo_cols and pd.notna(r.get(col)):
                    v = float(r[col])
                    cm[e] = v
                    vals.append(v)
            cm["min"] = min(vals) if vals else 5.0
            c_map[str(r["codcur"])] = cm

    feats: list[list[float]] = []
    for _, r in df_scored.iterrows():
        cod = str(r["codcur"])
        esp = str(r["especialidad"])
        ci = c_map.get(cod, {"creditos": 3.0, "min": 5.0})
        ciclo_e = float(ci.get(esp, ci["min"]))
        es_impar = 1.0 if str(r.get("periodo", "")).endswith("-1") else 0.0
        pred_b = float(r["pred_base"])
        dif_c = float(r["dificultad_curso_intrinseca"]) if pd.notna(r.get("dificultad_curso_intrinseca")) else pred_b
        mat_e = float(r["matriculados"])
        mat_s = float(r["mat_seccion"]) if pd.notna(r.get("mat_seccion")) else mat_e
        sh_e = float(r["share_esp_en_seccion"]) if pd.notna(r.get("share_esp_en_seccion")) else 1.0
        d_ec = float(r["delta_carrera_curso"]) if pd.notna(r.get("delta_carrera_curso")) else 0.0
        feats.append([
            mat_e,
            mat_s,
            sh_e,
            pred_b,
            dif_c,
            float(r["efecto_docente_aplicado"]),
            d_ec,
            float(r["n_secciones_doc_en_curso"]),
            1.0 if r["estado_docente"] == "PRIMERA_VEZ_EN_CURSO" else 0.0,
            1.0 if r["estado_docente"] == "DOCENTE_NUEVO" else 0.0,
            ciclo_e,
            float(ci["creditos"]),
            es_impar,
            1.0 if esp == "I1" else 0.0,
            1.0 if esp == "I2" else 0.0,
            1.0 if esp == "I3" else 0.0,
        ])
    return np.array(feats, dtype=float)


def _cache_ord(doc_actas_sec: pd.DataFrame, max_periodo_ord: int) -> int:
    """Normaliza la clave de caché al último periodo regular disponible en `doc_actas_sec <= max_periodo_ord`."""
    sub = doc_actas_sec[(~doc_actas_sec["es_verano"]) & (doc_actas_sec["periodo_ord"] <= max_periodo_ord)]
    return int(sub["periodo_ord"].max()) if not sub.empty else int(max_periodo_ord)


def fit_residual_gbdt_esp(
    doc_actas_sec: pd.DataFrame,
    doc_actas_esp: pd.DataFrame,
    dim_cursos: pd.DataFrame,
    max_periodo_ord: int = 261,
    n_trees: int = 35,
    lr: float = 0.04,
    min_leaf: int = 30,
    l2: float = 50.0,
    cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Entrena un GBDT regularizado de prof. 2 sobre residuos out-of-fold `(esp, curso, secc)`."""
    ck = _cache_ord(doc_actas_sec, max_periodo_ord)
    if cache is not None and ("gbdt", ck) in cache:
        return cache[("gbdt", ck)]
    if doc_actas_esp.empty or doc_actas_sec.empty:
        return {"trees": [], "lr": lr, "n_oof": 0}
    reg_pers = sorted(
        doc_actas_esp[(doc_actas_esp["periodo_ord"] <= max_periodo_ord) & (~doc_actas_esp["es_verano"])][
            ["periodo_ord", "periodo"]
        ]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    if len(reg_pers) < 2:
        return {"trees": [], "lr": lr, "n_oof": 0}

    oof_frames: list[pd.DataFrame] = []
    for idx in range(1, len(reg_pers)):
        train_max = reg_pers[idx - 1][0]
        tck = _cache_ord(doc_actas_sec, train_max)
        val_per = reg_pers[idx][1]
        if cache is not None and ("prof", tck) in cache:
            td, tdc, tcur = cache[("prof", tck)]
        else:
            td, tdc, tcur = fit_professor_model(doc_actas_sec, max_periodo_ord=tck, solo_regulares=True)
            if cache is not None:
                cache[("prof", tck)] = (td, tdc, tcur)
        if cache is not None and ("delta", tck) in cache:
            de_g, de_c, d_prof = cache[("delta", tck)]
        else:
            de_g, de_c, d_prof = fit_specialty_within_section_effects(doc_actas_esp, max_periodo_ord=tck)
            if cache is not None:
                cache[("delta", tck)] = (de_g, de_c, d_prof)

        h_sub = doc_actas_esp[(doc_actas_esp["periodo_ord"] <= train_max) & (~doc_actas_esp["es_verano"])]
        cb = h_sub.groupby("codcur", as_index=False).agg(mh=("matriculados", "sum"), dh=("desaprobados", "sum"))
        cb["p_desa_curso"] = cb["dh"] / cb["mh"]

        val_df = doc_actas_esp[
            (doc_actas_esp["periodo"] == val_per) & (doc_actas_esp["matriculados"] >= 5)
        ].copy()
        if val_df.empty:
            continue
        val_df["tiene_carga"] = True
        val_df = val_df.merge(cb[["codcur", "p_desa_curso"]], on="codcur", how="inner")
        if val_df.empty:
            continue
        sc = score_section_professors(val_df, td, tdc, tcur)
        sc["delta_carrera_curso"] = [
            float(de_c.get((str(e), str(c)), de_g.get(str(e), 0.0)))
            for e, c in zip(sc["especialidad"], sc["codcur"])
        ]
        bi = sc["dificultad_curso_intrinseca"].fillna(sc["p_desa_curso"]).values
        sc["pred_base"] = np.clip(bi + sc["efecto_docente_aplicado"].values + 0.50 * sc["delta_carrera_curso"].values, 0.0, 1.0)
        sc["resid"] = sc["pct_desa_esp_sec"].values - sc["pred_base"].values
        oof_frames.append(sc)

    if not oof_frames:
        return {"trees": [], "lr": lr, "n_oof": 0}

    oof_df = pd.concat(oof_frames, ignore_index=True)
    X_oof = _build_gbdt_esp_features(oof_df, dim_cursos)
    r_oof = oof_df["resid"].values.copy()
    w_oof = oof_df["matriculados"].astype(float).values

    trees: list[_Depth2Tree] = []
    for _ in range(n_trees):
        t = _Depth2Tree(min_leaf=min_leaf, l2=l2).fit(X_oof, r_oof, w_oof, depth=2)
        r_oof -= lr * t.predict(X_oof)
        trees.append(t)

    res = {"trees": trees, "lr": lr, "n_oof": int(len(oof_df))}
    if cache is not None:
        cache[("gbdt", ck)] = res
    return res


def predict_residual_gbdt_esp(
    gbdt_model: dict[str, Any],
    df_scored: pd.DataFrame,
    dim_cursos: pd.DataFrame,
    clip_abs: float = config.DOCENTE_GBDT_CLIP,
) -> np.ndarray:
    """Predice corrección no lineal acotada (±clip_abs) sobre la predicción base por `(esp, secc)`."""
    trees = gbdt_model.get("trees", [])
    lr = float(gbdt_model.get("lr", config.DOCENTE_GBDT_LR))
    if not trees or df_scored.empty:
        return np.zeros(len(df_scored), dtype=float)
    X = _build_gbdt_esp_features(df_scored, dim_cursos)
    out = np.zeros(len(df_scored), dtype=float)
    for t in trees:
        out += lr * t.predict(X)
    return np.clip(out, -clip_abs, clip_abs)


def _compute_priors(hist_esp: pd.DataFrame) -> dict[str, Any]:
    """Calcula priors Empirical Bayes por `(esp, prefijo)`, `prefijo`, `esp` y `global`."""
    mat_g = float(hist_esp["matriculados"].sum())
    p_desa_g = float(hist_esp["desaprobados"].sum() / mat_g) if mat_g > 0 else 0.15

    ret_v = hist_esp[hist_esp["retiros_total"].notna() & (hist_esp["periodo"] != "24-1")]
    rm_g = float(ret_v["matriculados"].sum())
    p_ret_g = float(ret_v["retiros_total"].sum() / rm_g) if rm_g > 0 else 0.03

    pref_desa: dict[str, float] = {}
    pref_ret: dict[str, float] = {}
    for p, grp in hist_esp.groupby("prefijo"):
        mg = float(grp["matriculados"].sum())
        pref_desa[str(p)] = float(grp["desaprobados"].sum() / mg) if mg > 0 else p_desa_g
        rv = grp[grp["retiros_total"].notna() & (grp["periodo"] != "24-1")]
        rm = float(rv["matriculados"].sum())
        pref_ret[str(p)] = float(rv["retiros_total"].sum() / rm) if rm > 0 else p_ret_g

    esp_pref_desa: dict[tuple[str, str], float] = {}
    for (e, p), grp in hist_esp.groupby(["especialidad", "prefijo"]):
        mg = float(grp["matriculados"].sum())
        base_p = pref_desa.get(str(p), p_desa_g)
        esp_pref_desa[(str(e), str(p))] = float((grp["desaprobados"].sum() + 25.0 * base_p) / (mg + 25.0))

    return {
        "global_desa": p_desa_g,
        "global_ret": p_ret_g,
        "pref_desa": pref_desa,
        "pref_ret": pref_ret,
        "esp_pref_desa": esp_pref_desa,
    }


def _compute_mean_hist_eff_doc(
    doc_actas_sec: pd.DataFrame,
    perfil_doc: pd.DataFrame,
    perfil_dc: pd.DataFrame,
    perfil_cursos: pd.DataFrame,
    max_periodo_ord: int,
) -> dict[str, float]:
    """Calcula el efecto docente promedio histórico por curso para centrar `M3` y `M4`."""
    sub = doc_actas_sec[
        (~doc_actas_sec["es_verano"])
        & (doc_actas_sec["periodo_ord"] <= max_periodo_ord)
        & (doc_actas_sec["matriculados"] >= 5)
    ].copy()
    if sub.empty:
        return {}
    sub["tiene_carga"] = True
    sc = score_section_professors(sub, perfil_doc, perfil_dc, perfil_cursos)
    out: dict[str, float] = {}
    for c, grp in sc.groupby("codcur"):
        out[str(c)] = float(np.average(grp["efecto_docente_aplicado"].values, weights=grp["matriculados"].values))
    return out


def _predict_single_family(
    family: str,
    cod: str,
    esp: str,
    target_periodo: str,
    hist_cur: pd.DataFrame,
    hist_esp_cur: pd.DataFrame,
    priors: dict[str, Any],
    p_intrinseco: float,
    eff_doc: float,
    mean_eff_doc_cur: float,
    delta_ec: float,
    gbdt_adj: float,
    p_ret: float,
    equiv_hist_esp_cur: pd.DataFrame | None = None,
    equiv_hist_cur: pd.DataFrame | None = None,
    target_ord_gap: float = 1.0,
) -> float:
    """Genera la predicción puntual `p_desa` para una fila `(esp, codcur, secc)` bajo la familia dada."""
    pref = _prefijo(cod)
    prior_d = priors["esp_pref_desa"].get((esp, pref), priors["pref_desa"].get(pref, priors["global_desa"]))
    target_par = "-1" if str(target_periodo).endswith("-1") else "-2"
    cap_hi = max(0.0, 1.0 - p_ret)

    if family == "M7_PRIOR_CARRERA_PREFIJO":
        return float(np.clip(prior_d + eff_doc, 0.0, cap_hi))

    if family == "M6_EQUIVALENCIA_MALLA":
        h_c = equiv_hist_cur if (equiv_hist_cur is not None and not equiv_hist_cur.empty) else hist_cur
        h_e = equiv_hist_esp_cur if (equiv_hist_esp_cur is not None and not equiv_hist_esp_cur.empty) else hist_esp_cur
        zc, mc, _ = _ewm_logit_from_series(h_c, "desaprobados", "matriculados", target_paridad=target_par)
        if np.isnan(zc):
            return float(np.clip(prior_d + eff_doc, 0.0, cap_hi))
        z_cur = (mc / (mc + 35.0)) * zc + (35.0 / (mc + 35.0)) * float(_logit(prior_d))
        ze, me, _ = _ewm_logit_from_series(h_e, "desaprobados", "matriculados", target_paridad=target_par)
        z_fin = z_cur if np.isnan(ze) else ((me / (me + 30.0)) * ze + (30.0 / (me + 30.0)) * z_cur)
        base_p = float(_sigmoid(z_fin))
        return float(np.clip(base_p + 0.75 * eff_doc + delta_ec, 0.0, cap_hi))

    # Familias sobre historial directo
    zc, mc, _ = _ewm_logit_from_series(hist_cur, "desaprobados", "matriculados", target_paridad=target_par)
    p_cur_ewm, mc_r, _ = _ewm_rate_from_series(hist_cur, "desaprobados", "matriculados", target_paridad=target_par)
    if np.isnan(zc):
        return float(np.clip(prior_d + eff_doc, 0.0, cap_hi))
    z_cur = (mc / (mc + 35.0)) * zc + (35.0 / (mc + 35.0)) * float(_logit(prior_d))
    p_cur_shr = (mc_r / (mc_r + 35.0)) * p_cur_ewm + (35.0 / (mc_r + 35.0)) * prior_d

    ze, me, _ = _ewm_logit_from_series(hist_esp_cur, "desaprobados", "matriculados", target_paridad=target_par)
    z_esp = z_cur if np.isnan(ze) else ((me / (me + 35.0)) * ze + (35.0 / (me + 35.0)) * z_cur)

    if family == "M1_ESTABLE_LOGIT_SHRINK":
        p_es = float(_sigmoid(z_esp))
        p_b = (0.60 * p_es + 0.40 * p_intrinseco) if not np.isnan(p_intrinseco) else p_es
        return float(np.clip(p_b + 0.60 * eff_doc + 0.50 * delta_ec + 0.35 * gbdt_adj, 0.0, cap_hi))

    if family == "M2_DOCENTE_NO_LINEAL_GBDT":
        p_base = p_intrinseco if not np.isnan(p_intrinseco) else p_cur_shr
        return float(np.clip(p_base + eff_doc + 0.50 * delta_ec + gbdt_adj, 0.0, cap_hi))

    if family == "M3_LOGIT_TENDENCIA_NO_LINEAL":
        p_base_m2 = p_intrinseco if not np.isnan(p_intrinseco) else p_cur_shr
        zt_c, _, nc = _fit_damped_logit_trend(hist_cur, "desaprobados", "matriculados", target_ord_idx=target_ord_gap)
        if nc < 2 or np.isnan(zt_c):
            delta_tr = 0.0
        else:
            z_tr = 0.70 * zt_c + 0.30 * z_cur
            delta_tr = float(np.clip(float(_sigmoid(z_tr)) - float(_sigmoid(z_cur)), -0.08, 0.08))
        return float(np.clip(p_base_m2 + eff_doc + 0.50 * delta_ec + gbdt_adj + delta_tr, 0.0, cap_hi))

    if family == "M4_ESTACIONAL_PARIDAD_NL":
        p_base_m2 = p_intrinseco if not np.isnan(p_intrinseco) else p_cur_shr
        zp_c, mp_c, _ = _ewm_logit_from_series(
            hist_cur, "desaprobados", "matriculados", target_paridad=target_par, decay=0.78, paridad_boost=3.0
        )
        if np.isnan(zp_c):
            delta_par = 0.0
        else:
            z_par = (mp_c / (mp_c + 35.0)) * zp_c + (35.0 / (mp_c + 35.0)) * z_cur
            delta_par = float(np.clip(float(_sigmoid(z_par)) - float(_sigmoid(z_cur)), -0.07, 0.07))
        return float(np.clip(p_base_m2 + eff_doc + 0.50 * delta_ec + gbdt_adj + delta_par, 0.0, cap_hi))

    # M5_CONJUNTO_REGULARIZADO_ESP (híbrido EWM + Two-Way + GBDT)
    p_base_m5 = (0.35 * p_cur_shr + 0.65 * p_intrinseco) if not np.isnan(p_intrinseco) else float(_sigmoid(z_esp))
    return float(np.clip(p_base_m5 + eff_doc + 0.50 * delta_ec + gbdt_adj, 0.0, cap_hi))


def predict_retiros_esp(
    cod: str,
    esp: str,
    hist_cur: pd.DataFrame,
    hist_esp_cur: pd.DataFrame,
    priors: dict[str, Any],
    target_periodo: str = "26-2",
    m_prior: float = 30.0,
) -> float:
    """Estima tasa de retiro por `(especialidad, codcur)` excluyendo `24-1`."""
    pref = _prefijo(cod)
    prior_pref = priors["pref_ret"].get(pref, priors["global_ret"])
    target_par = "-1" if str(target_periodo).endswith("-1") else "-2"

    if not hist_cur.empty:
        h_cr = hist_cur[hist_cur["retiros_total"].notna() & (hist_cur["periodo"] != "24-1")]
        p_rc, m_rc, _ = _ewm_rate_from_series(h_cr, "retiros_total", "matriculados", target_paridad=target_par)
    else:
        p_rc, m_rc = np.nan, 0.0
    p_cur = prior_pref if np.isnan(p_rc) else ((m_rc / (m_rc + m_prior)) * p_rc + (m_prior / (m_rc + m_prior)) * prior_pref)

    if not hist_esp_cur.empty:
        h_er = hist_esp_cur[hist_esp_cur["retiros_total"].notna() & (hist_esp_cur["periodo"] != "24-1")]
        p_re, m_re, _ = _ewm_rate_from_series(h_er, "retiros_total", "matriculados", target_paridad=target_par)
    else:
        p_re, m_re = np.nan, 0.0
    p_esp = p_cur if np.isnan(p_re) else ((m_re / (m_re + m_prior)) * p_re + (m_prior / (m_re + m_prior)) * p_cur)
    return float(np.clip(p_esp, 0.0, 0.25))


def _build_fold_artifact(
    hist_esp_full: pd.DataFrame,
    doc_actas_sec: pd.DataFrame,
    doc_actas_esp: pd.DataFrame,
    dim_cursos: pd.DataFrame,
    train_max_ord: int,
    val_per: str,
    cache: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Precalcula todos los modelos del fold `<= train_max_ord` una sola vez para CV rápida y sin fuga."""
    h_tr = hist_esp_full[hist_esp_full["periodo_ord"] <= train_max_ord].copy()
    val_df = hist_esp_full[hist_esp_full["periodo"] == val_per].copy()
    if h_tr.empty or val_df.empty:
        return None

    # Unir docente real de val_per si existe
    cd_val = doc_actas_sec[doc_actas_sec["periodo"] == val_per][
        ["codcur", "seccion", "docente_id", "es_placeholder"]
    ].drop_duplicates(["codcur", "seccion"])
    cd_val["tiene_carga"] = True
    val_m = val_df.merge(cd_val, on=["codcur", "seccion"], how="left")
    val_m["tiene_carga"] = val_m["tiene_carga"].fillna(False).astype(bool)
    val_m["es_placeholder"] = val_m["es_placeholder"].fillna(False).astype(bool)

    tck = _cache_ord(doc_actas_sec, train_max_ord)
    if cache is not None and ("prof", tck) in cache:
        td, tdc, tcur = cache[("prof", tck)]
    else:
        td, tdc, tcur = fit_professor_model(doc_actas_sec, max_periodo_ord=tck, solo_regulares=True)
        if cache is not None:
            cache[("prof", tck)] = (td, tdc, tcur)
    if cache is not None and ("delta", tck) in cache:
        de_g, de_c, d_prof = cache[("delta", tck)]
    else:
        de_g, de_c, d_prof = fit_specialty_within_section_effects(doc_actas_esp, max_periodo_ord=tck)
        if cache is not None:
            cache[("delta", tck)] = (de_g, de_c, d_prof)
    gbdt_f = fit_residual_gbdt_esp(
        doc_actas_sec, doc_actas_esp, dim_cursos, max_periodo_ord=tck, cache=cache
    )
    priors_f = _compute_priors(h_tr)
    mean_eff_f = _compute_mean_hist_eff_doc(doc_actas_sec, td, tdc, tcur, tck)

    sc = score_section_professors(val_m, td, tdc, tcur)
    sc["delta_carrera_curso"] = [
        float(de_c.get((str(e), str(c)), de_g.get(str(e), 0.0)))
        for e, c in zip(sc["especialidad"], sc["codcur"])
    ]
    sec_tot = sc.groupby(["codcur", "seccion"])["matriculados"].transform("sum").astype(float)
    sc["mat_seccion"] = sec_tot
    sc["share_esp_en_seccion"] = sc["matriculados"] / np.maximum(sec_tot, 1.0)
    bi = sc["dificultad_curso_intrinseca"].fillna(priors_f["global_desa"]).values
    sc["pred_base"] = np.clip(bi + sc["efecto_docente_aplicado"].values + 0.50 * sc["delta_carrera_curso"].values, 0.0, 1.0)
    sc["gbdt_adj"] = predict_residual_gbdt_esp(gbdt_f, sc, dim_cursos)

    # Indexar historial por codcur y (codcur, esp)
    hist_by_cur = {str(c): g for c, g in h_tr.groupby("codcur")}
    hist_by_ce = {(str(c), str(e)): g for (c, e), g in h_tr.groupby(["codcur", "especialidad"])}

    return {
        "val_per": val_per,
        "train_max_ord": train_max_ord,
        "val_scored": sc,
        "priors": priors_f,
        "delta_g": de_g,
        "delta_ec": de_c,
        "mean_eff": mean_eff_f,
        "hist_by_cur": hist_by_cur,
        "hist_by_ce": hist_by_ce,
    }


def select_and_fit_course_models(
    target_courses: list[str],
    hist_esp_full: pd.DataFrame,
    doc_actas_sec: pd.DataFrame,
    doc_actas_esp: pd.DataFrame,
    dim_cursos: pd.DataFrame,
    equiv_map: dict[str, list[str]],
    max_periodo_ord: int = 261,
    n_cv_folds: int = 3,
    cache: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Evalúa las familias candidatas por curso con validación cruzada temporal estricta
    y selecciona el modelo óptimo individualizado para cada curso.
    """
    if cache is None:
        cache = {}
    h_all = hist_esp_full[hist_esp_full["periodo_ord"] <= max_periodo_ord].copy()
    pers_info = (
        h_all[["periodo_ord", "periodo"]]
        .drop_duplicates()
        .sort_values("periodo_ord")
        .reset_index(drop=True)
    )
    all_pers = list(zip(pers_info["periodo_ord"].astype(int), pers_info["periodo"].astype(str)))

    # Usar solo periodos regulares presentes en `doc_actas_sec` (con historia previa >= 24-1)
    doc_pers_info = (
        doc_actas_sec[(~doc_actas_sec["es_verano"]) & (doc_actas_sec["periodo_ord"] <= max_periodo_ord)][
            ["periodo_ord", "periodo"]
        ]
        .drop_duplicates()
        .sort_values("periodo_ord")
        .reset_index(drop=True)
    )
    doc_pers = list(zip(doc_pers_info["periodo_ord"].astype(int), doc_pers_info["periodo"].astype(str)))
    cand_folds = [
        (doc_pers[i - 1][0], doc_pers[i][1])
        for i in range(max(1, len(doc_pers) - n_cv_folds), len(doc_pers))
    ]
    fold_artifacts = []
    for tmax, vper in cand_folds:
        art = _build_fold_artifact(h_all, doc_actas_sec, doc_actas_esp, dim_cursos, tmax, vper, cache=cache)
        if art is not None:
            fold_artifacts.append(art)

    # Artefactos finales entrenados hasta `max_periodo_ord` (con clave normalizada)
    ck_fin = _cache_ord(doc_actas_sec, max_periodo_ord)
    if ("prof", ck_fin) in cache:
        perfil_doc, perfil_dc, perfil_cursos = cache[("prof", ck_fin)]
    else:
        perfil_doc, perfil_dc, perfil_cursos = fit_professor_model(
            doc_actas_sec, max_periodo_ord=ck_fin, solo_regulares=True
        )
        cache[("prof", ck_fin)] = (perfil_doc, perfil_dc, perfil_cursos)
    if ("delta", ck_fin) in cache:
        delta_g, delta_ec, df_perfil_ec = cache[("delta", ck_fin)]
    else:
        delta_g, delta_ec, df_perfil_ec = fit_specialty_within_section_effects(
            doc_actas_esp, max_periodo_ord=ck_fin
        )
        cache[("delta", ck_fin)] = (delta_g, delta_ec, df_perfil_ec)
    gbdt_esp = fit_residual_gbdt_esp(
        doc_actas_sec, doc_actas_esp, dim_cursos, max_periodo_ord=ck_fin, cache=cache
    )
    priors_final = _compute_priors(h_all)
    mean_eff_final = _compute_mean_hist_eff_doc(
        doc_actas_sec, perfil_doc, perfil_dc, perfil_cursos, ck_fin
    )

    hist_cur_map = {str(c): g for c, g in h_all.groupby("codcur")}
    hist_ce_map = {(str(c), str(e)): g for (c, e), g in h_all.groupby(["codcur", "especialidad"])}

    # Pre-indexar filas de validación por curso en cada fold
    fold_val_by_cur: list[tuple[dict[str, Any], dict[str, pd.DataFrame]]] = []
    for art in fold_artifacts:
        by_c = {str(c): g for c, g in art["val_scored"].groupby("codcur")}
        fold_val_by_cur.append((art, by_c))

    cv_margin = float(getattr(config, "MODELO_CURSO_CV_MARGIN", 0.005))
    sel_rows: list[dict[str, object]] = []
    for cod in sorted(set(target_courses)):
        h_c = hist_cur_map.get(cod, pd.DataFrame())
        n_ciclos = int(h_c["periodo"].nunique()) if not h_c.empty else 0

        # Diagnósticos de dinámica del curso
        if not h_c.empty:
            per_agg = h_c.groupby(["periodo", "periodo_ord"], as_index=False).agg(
                mat=("matriculados", "sum"), desa=("desaprobados", "sum"), aprob=("aprobados", "sum")
            )
            per_agg = per_agg.sort_values("periodo_ord")
            rates = per_agg["desa"].values / per_agg["mat"].values
            ap_rates = per_agg["aprob"].values / per_agg["mat"].values
            mean_aprob = float(np.mean(ap_rates))
            std_ciclo = float(np.std(rates, ddof=1)) if len(rates) >= 2 else 0.0
            _, slope_l, _ = _fit_damped_logit_trend(h_c, "desaprobados", "matriculados", 1.0)
            r1 = rates[per_agg["periodo"].str.endswith("-1").values]
            r2 = rates[per_agg["periodo"].str.endswith("-2").values]
            n_imp, n_par = int(len(r1)), int(len(r2))
            par_diff = float(np.mean(r1) - np.mean(r2)) if (n_imp >= 2 and n_par >= 2) else 0.0

            sec_agg = h_c.groupby(["periodo", "seccion"], as_index=False).agg(
                m=("matriculados", "sum"), d=("desaprobados", "sum")
            )
            sec_agg = sec_agg[sec_agg["m"] >= 10]
            if len(sec_agg) >= 3:
                sec_agg["p"] = sec_agg["d"] / sec_agg["m"]
                std_sec_intra = float(sec_agg.groupby("periodo")["p"].std().mean())
                if np.isnan(std_sec_intra):
                    std_sec_intra = 0.0
            else:
                std_sec_intra = 0.0
        else:
            mean_aprob = np.nan
            std_ciclo = 0.0
            slope_l = 0.0
            n_imp = n_par = 0
            par_diff = 0.0
            std_sec_intra = 0.0

        # Sin actas directas: equivalencia o prior carrera-prefijo
        if n_ciclos == 0:
            eq_cands = equiv_map.get(cod, [])
            has_eq = any(eq_c in hist_cur_map for eq_c in eq_cands)
            fam = "M6_EQUIVALENCIA_MALLA" if has_eq else "M7_PRIOR_CARRERA_PREFIJO"
            eq_used = "+".join([eq_c for eq_c in eq_cands if eq_c in hist_cur_map]) if has_eq else ""
            sel_rows.append(
                {
                    "codcur": cod,
                    "modelo_curso": fam,
                    "n_ciclos_hist": 0,
                    "n_obs_cv": 0,
                    "cv_mae_modelo_curso": np.nan,
                    "cv_mae_baseline_curso": np.nan,
                    "std_ciclo": 0.0,
                    "std_sec_intra": 0.0,
                    "slope_logit": 0.0,
                    "paridad_diff": 0.0,
                    "mean_aprob_hist": np.nan,
                    "equivalencia_usada": eq_used,
                }
            )
            continue

        if n_ciclos == 1:
            sel_rows.append(
                {
                    "codcur": cod,
                    "modelo_curso": "M5_CONJUNTO_REGULARIZADO_ESP",
                    "n_ciclos_hist": 1,
                    "n_obs_cv": 0,
                    "cv_mae_modelo_curso": np.nan,
                    "cv_mae_baseline_curso": np.nan,
                    "std_ciclo": 0.0,
                    "std_sec_intra": round(std_sec_intra, 4),
                    "slope_logit": 0.0,
                    "paridad_diff": 0.0,
                    "mean_aprob_hist": round(mean_aprob, 4),
                    "equivalencia_usada": "",
                }
            )
            continue

        # Candidatas para CV temporal estricta (todas ancladas en Two-Way + GBDT)
        is_stable = (pd.notna(mean_aprob) and mean_aprob >= 0.92) and (std_ciclo < 0.06)
        allow_m3 = (n_ciclos >= 4) and (abs(slope_l) >= 0.15)
        allow_m4 = (n_imp >= 2 and n_par >= 2) and (abs(par_diff) >= 0.06)

        cands = [
            "M2_DOCENTE_NO_LINEAL_GBDT",
            "M5_CONJUNTO_REGULARIZADO_ESP",
        ]
        if is_stable:
            cands.append("M1_ESTABLE_LOGIT_SHRINK")
        if allow_m3:
            cands.append("M3_LOGIT_TENDENCIA_NO_LINEAL")
        if allow_m4:
            cands.append("M4_ESTACIONAL_PARIDAD_NL")

        err_sum: dict[str, float] = {f: 0.0 for f in cands}
        base_err_sum = 0.0
        w_tot_cv = 0.0
        n_obs_cv = 0

        # Precalcular métricas base una vez por curso / par (cod, esp) por fold
        for art, by_c in fold_val_by_cur:
            vrows = by_c.get(cod)
            if vrows is None or vrows.empty:
                continue
            hc_f = art["hist_by_cur"].get(cod, pd.DataFrame())
            if hc_f.empty:
                continue
            base_rate_f = float(hc_f["desaprobados"].sum() / max(1.0, hc_f["matriculados"].sum()))
            val_per = art["val_per"]
            target_par = "-1" if str(val_per).endswith("-1") else "-2"
            pref = _prefijo(cod)

            zc_f, mc_f, _ = _ewm_logit_from_series(hc_f, "desaprobados", "matriculados", target_paridad=target_par)
            p_cur_ewm_f, mc_r_f, _ = _ewm_rate_from_series(hc_f, "desaprobados", "matriculados", target_paridad=target_par)
            zt_c_f, _, nc_f = (
                _fit_damped_logit_trend(hc_f, "desaprobados", "matriculados", target_ord_idx=1.0)
                if allow_m3
                else (np.nan, 0.0, 0)
            )
            zp_c_f, mp_c_f, _ = (
                _ewm_logit_from_series(hc_f, "desaprobados", "matriculados", target_paridad=target_par, decay=0.78, paridad_boost=3.0)
                if allow_m4
                else (np.nan, 0.0, 0)
            )
            h_cr_f = hc_f[hc_f["retiros_total"].notna() & (hc_f["periodo"] != "24-1")]
            p_rc_f, m_rc_f, _ = _ewm_rate_from_series(h_cr_f, "retiros_total", "matriculados", target_paridad=target_par)
            prior_ret_f = art["priors"]["pref_ret"].get(pref, art["priors"]["global_ret"])
            p_ret_cur_f = prior_ret_f if np.isnan(p_rc_f) else ((m_rc_f / (m_rc_f + 30.0)) * p_rc_f + (30.0 / (m_rc_f + 30.0)) * prior_ret_f)

            esp_stats_f: dict[str, tuple[float, float, float, float, float]] = {}
            for esp_u in vrows["especialidad"].astype(str).unique():
                hec_f = art["hist_by_ce"].get((cod, esp_u), pd.DataFrame())
                prior_d = art["priors"]["esp_pref_desa"].get(
                    (esp_u, pref), art["priors"]["pref_desa"].get(pref, art["priors"]["global_desa"])
                )
                z_cur = (mc_f / (mc_f + 35.0)) * zc_f + (35.0 / (mc_f + 35.0)) * float(_logit(prior_d))
                p_cur_shr = (mc_r_f / (mc_r_f + 35.0)) * p_cur_ewm_f + (35.0 / (mc_r_f + 35.0)) * prior_d
                if not hec_f.empty:
                    ze_f, me_f, _ = _ewm_logit_from_series(hec_f, "desaprobados", "matriculados", target_paridad=target_par)
                    h_er_f = hec_f[hec_f["retiros_total"].notna() & (hec_f["periodo"] != "24-1")]
                    p_re_f, m_re_f, _ = _ewm_rate_from_series(h_er_f, "retiros_total", "matriculados", target_paridad=target_par)
                    p_ret_e = p_ret_cur_f if np.isnan(p_re_f) else ((m_re_f / (m_re_f + 30.0)) * p_re_f + (30.0 / (m_re_f + 30.0)) * p_ret_cur_f)
                else:
                    ze_f, me_f = np.nan, 0.0
                    p_ret_e = p_ret_cur_f
                p_ret_e = float(np.clip(p_ret_e, 0.0, 0.25))
                z_esp = z_cur if np.isnan(ze_f) else ((me_f / (me_f + 35.0)) * ze_f + (35.0 / (me_f + 35.0)) * z_cur)
                p_es = float(_sigmoid(z_esp))
                sig_zc = float(_sigmoid(z_cur))
                d_tr = (
                    float(np.clip(float(_sigmoid(0.70 * zt_c_f + 0.30 * z_cur)) - sig_zc, -0.08, 0.08))
                    if (allow_m3 and nc_f >= 2 and not np.isnan(zt_c_f))
                    else 0.0
                )
                d_par = (
                    float(np.clip(float(_sigmoid((mp_c_f / (mp_c_f + 35.0)) * zp_c_f + (35.0 / (mp_c_f + 35.0)) * z_cur)) - sig_zc, -0.07, 0.07))
                    if (allow_m4 and not np.isnan(zp_c_f))
                    else 0.0
                )
                esp_stats_f[esp_u] = (p_es, p_cur_shr, d_tr, d_par, p_ret_e)

            for _, vr in vrows.iterrows():
                esp = str(vr["especialidad"])
                m_v = float(vr["matriculados"])
                y_v = float(vr["pct_desa_esp_sec"])
                p_int = float(vr["dificultad_curso_intrinseca"]) if pd.notna(vr["dificultad_curso_intrinseca"]) else np.nan
                eff_d = float(vr["efecto_docente_aplicado"])
                d_ec = float(vr["delta_carrera_curso"])
                g_adj = float(vr["gbdt_adj"])
                p_es, p_cur_shr, d_tr, d_par, p_ret_f = esp_stats_f[esp]
                cap_hi = max(0.0, 1.0 - p_ret_f)

                base_err_sum += m_v * abs(base_rate_f - y_v)
                p_b2 = p_int if not np.isnan(p_int) else p_cur_shr
                p_m2 = float(np.clip(p_b2 + eff_d + 0.50 * d_ec + g_adj, 0.0, cap_hi))
                err_sum["M2_DOCENTE_NO_LINEAL_GBDT"] += m_v * abs(p_m2 - y_v)

                p_b5 = (0.35 * p_cur_shr + 0.65 * p_int) if not np.isnan(p_int) else p_es
                p_m5 = float(np.clip(p_b5 + eff_d + 0.50 * d_ec + g_adj, 0.0, cap_hi))
                err_sum["M5_CONJUNTO_REGULARIZADO_ESP"] += m_v * abs(p_m5 - y_v)

                if is_stable:
                    p_b1 = (0.60 * p_es + 0.40 * p_int) if not np.isnan(p_int) else p_es
                    p_m1 = float(np.clip(p_b1 + 0.60 * eff_d + 0.50 * d_ec + 0.35 * g_adj, 0.0, cap_hi))
                    err_sum["M1_ESTABLE_LOGIT_SHRINK"] += m_v * abs(p_m1 - y_v)
                if allow_m3:
                    p_m3 = float(np.clip(p_b2 + eff_d + 0.50 * d_ec + g_adj + d_tr, 0.0, cap_hi))
                    err_sum["M3_LOGIT_TENDENCIA_NO_LINEAL"] += m_v * abs(p_m3 - y_v)
                if allow_m4:
                    p_m4 = float(np.clip(p_b2 + eff_d + 0.50 * d_ec + g_adj + d_par, 0.0, cap_hi))
                    err_sum["M4_ESTACIONAL_PARIDAD_NL"] += m_v * abs(p_m4 - y_v)
                w_tot_cv += m_v
                n_obs_cv += 1

        if w_tot_cv <= 0:
            chosen = (
                "M1_ESTABLE_LOGIT_SHRINK"
                if is_stable
                else ("M2_DOCENTE_NO_LINEAL_GBDT" if std_sec_intra >= 0.08 else "M5_CONJUNTO_REGULARIZADO_ESP")
            )
            cv_best = np.nan
            cv_base = np.nan
        else:
            maes = {f: err_sum[f] / w_tot_cv for f in cands}
            cv_base = base_err_sum / w_tot_cv
            # Ancla principal: M2 vs M5 (M5 gana si mejora >= 0.3 pp sobre M2)
            anchor = "M5_CONJUNTO_REGULARIZADO_ESP" if (maes["M2_DOCENTE_NO_LINEAL_GBDT"] - maes["M5_CONJUNTO_REGULARIZADO_ESP"]) >= 0.003 else "M2_DOCENTE_NO_LINEAL_GBDT"
            if is_stable:
                best_non_m1 = min([f for f in cands if f != "M1_ESTABLE_LOGIT_SHRINK"], key=lambda f: maes[f])
                if (maes["M1_ESTABLE_LOGIT_SHRINK"] - maes[best_non_m1]) >= 0.005:
                    chosen = best_non_m1
                else:
                    chosen = "M1_ESTABLE_LOGIT_SHRINK"
            else:
                chosen = anchor
                for ext_f in ("M3_LOGIT_TENDENCIA_NO_LINEAL", "M4_ESTACIONAL_PARIDAD_NL"):
                    if ext_f in maes and (maes[anchor] - maes[ext_f]) >= cv_margin:
                        if maes[ext_f] < maes[chosen]:
                            chosen = ext_f
            cv_best = maes[chosen]

        sel_rows.append(
            {
                "codcur": cod,
                "modelo_curso": chosen,
                "n_ciclos_hist": n_ciclos,
                "n_obs_cv": n_obs_cv,
                "cv_mae_modelo_curso": round(cv_best, 4) if pd.notna(cv_best) else np.nan,
                "cv_mae_baseline_curso": round(cv_base, 4) if pd.notna(cv_base) else np.nan,
                "std_ciclo": round(std_ciclo, 4),
                "std_sec_intra": round(std_sec_intra, 4),
                "slope_logit": round(slope_l, 4),
                "paridad_diff": round(par_diff, 4),
                "mean_aprob_hist": round(mean_aprob, 4),
                "equivalencia_usada": "",
            }
        )

    df_sel = pd.DataFrame(sel_rows).sort_values("codcur").reset_index(drop=True)
    artifacts = {
        "perfil_doc": perfil_doc,
        "perfil_dc": perfil_dc,
        "perfil_cursos": perfil_cursos,
        "delta_g": delta_g,
        "delta_ec": delta_ec,
        "perfil_ec": df_perfil_ec,
        "gbdt_esp": gbdt_esp,
        "priors": priors_final,
        "mean_eff": mean_eff_final,
        "hist_cur_map": hist_cur_map,
        "hist_ce_map": hist_ce_map,
        "equiv_map": equiv_map,
        "sel_map": df_sel.set_index("codcur")["modelo_curso"].to_dict(),
        "sel_df": df_sel,
    }
    return df_sel, artifacts


def reconcile_section_specialty_counts(df_pred_esp_sec: pd.DataFrame) -> pd.DataFrame:
    """
    Reconcilia conteos enteros `(aprobados, desaprobados, retiros)` por sección
    preservando las tasas diferenciadas de cada carrera y garantizando error contable 0.
    """
    out = df_pred_esp_sec.copy()
    rets_out = np.zeros(len(out), dtype=int)
    desas_out = np.zeros(len(out), dtype=int)
    aprobs_out = np.zeros(len(out), dtype=int)

    for (_cod, _sec), grp in out.groupby(["codcur", "seccion"]):
        idxs = grp.index.tolist()
        esps = [str(out.loc[i, "especialidad"]) for i in idxs]
        mats = {str(out.loc[i, "especialidad"]): int(out.loc[i, "matriculados"]) for i in idxs}
        mat_tot = sum(mats.values())

        exp_ret = {
            str(out.loc[i, "especialidad"]): float(out.loc[i, "matriculados"]) * float(out.loc[i, "p_ret_pred"])
            for i in idxs
        }
        exp_desa = {
            str(out.loc[i, "especialidad"]): float(out.loc[i, "matriculados"]) * float(out.loc[i, "p_desa_pred"])
            for i in idxs
        }

        ret_sec = min(mat_tot, int(round(sum(exp_ret.values()))))
        desa_sec = min(mat_tot - ret_sec, int(round(sum(exp_desa.values()))))

        r_alloc = allocate_int_by_shares(ret_sec, exp_ret, tuple(esps))
        ov_r = 0
        for e in esps:
            if r_alloc[e] > mats[e]:
                ov_r += r_alloc[e] - mats[e]
                r_alloc[e] = mats[e]
        while ov_r > 0:
            cands = [e for e in esps if r_alloc[e] < mats[e]]
            if not cands:
                break
            best = max(cands, key=lambda e: (exp_ret[e] - r_alloc[e], mats[e] - r_alloc[e]))
            r_alloc[best] += 1
            ov_r -= 1

        d_alloc = allocate_int_by_shares(desa_sec, exp_desa, tuple(esps))
        ov_d = 0
        for e in esps:
            cap = mats[e] - r_alloc[e]
            if d_alloc[e] > cap:
                ov_d += d_alloc[e] - cap
                d_alloc[e] = cap
        while ov_d > 0:
            cands = [e for e in esps if d_alloc[e] < mats[e] - r_alloc[e]]
            if not cands:
                break
            best = max(cands, key=lambda e: (exp_desa[e] - d_alloc[e], mats[e] - r_alloc[e] - d_alloc[e]))
            d_alloc[best] += 1
            ov_d -= 1

        for i in idxs:
            e = str(out.loc[i, "especialidad"])
            ri = int(r_alloc[e])
            di = int(d_alloc[e])
            mi = int(mats[e])
            rets_out[i] = ri
            desas_out[i] = di
            aprobs_out[i] = mi - ri - di

    out["est_retiros_p50"] = rets_out
    out["est_desaprobados_p50"] = desas_out
    out["est_aprobados_p50"] = aprobs_out
    out["est_pct_aprob"] = np.where(
        out["matriculados"] > 0, (out["est_aprobados_p50"] / out["matriculados"]).round(4), 0.0
    )
    out["est_pct_desa"] = np.where(
        out["matriculados"] > 0, (out["est_desaprobados_p50"] / out["matriculados"]).round(4), 0.0
    )
    return out


def predict_esp_sections(
    df_esp_sec_with_doc: pd.DataFrame,
    artifacts: dict[str, Any],
    dim_cursos: pd.DataFrame,
    target_periodo: str = "26-2",
) -> pd.DataFrame:
    """Puntúa y reconcilia todas las filas `(codcur, seccion, especialidad)` del periodo objetivo."""
    sc = score_section_professors(
        df_esp_sec_with_doc,
        artifacts["perfil_doc"],
        artifacts["perfil_dc"],
        artifacts["perfil_cursos"],
    )
    sc["delta_carrera_curso"] = [
        float(artifacts["delta_ec"].get((str(e), str(c)), artifacts["delta_g"].get(str(e), 0.0)))
        for e, c in zip(sc["especialidad"], sc["codcur"])
    ]
    priors = artifacts["priors"]
    bi = sc["dificultad_curso_intrinseca"].fillna(
        sc["codcur"].map(lambda c: priors["pref_desa"].get(_prefijo(str(c)), priors["global_desa"]))
    ).values
    sc["pred_base"] = np.clip(bi + sc["efecto_docente_aplicado"].values + 0.50 * sc["delta_carrera_curso"].values, 0.0, 1.0)
    sc["ajuste_no_lineal_gbdt"] = predict_residual_gbdt_esp(artifacts["gbdt_esp"], sc, dim_cursos)

    sel_map = artifacts["sel_map"]
    hist_cur_map = artifacts["hist_cur_map"]
    hist_ce_map = artifacts["hist_ce_map"]
    equiv_map = artifacts["equiv_map"]
    target_par = "-1" if str(target_periodo).endswith("-1") else "-2"

    # Precalcular series agregadas una sola vez por curso y (curso, especialidad)
    cur_agg_cache: dict[str, tuple[float, float, float, float, float, int, float, float, float, pd.DataFrame]] = {}
    ce_agg_cache: dict[tuple[str, str], tuple[float, float, float]] = {}

    unique_pairs = sc[["codcur", "especialidad"]].drop_duplicates().itertuples(index=False, name=None)
    for cod_u, esp_u in unique_pairs:
        cod = str(cod_u)
        esp = str(esp_u)
        fam = str(sel_map.get(cod, "M5_CONJUNTO_REGULARIZADO_ESP"))
        if cod not in cur_agg_cache:
            h_c = hist_cur_map.get(cod, pd.DataFrame())
            use_hc = h_c
            if h_c.empty and cod in equiv_map:
                eq_frames_c = [hist_cur_map[ec] for ec in equiv_map[cod] if ec in hist_cur_map]
                if eq_frames_c:
                    use_hc = pd.concat(eq_frames_c, ignore_index=True)
            zc, mc, _ = _ewm_logit_from_series(use_hc, "desaprobados", "matriculados", target_paridad=target_par)
            p_c_ewm, mc_r, _ = _ewm_rate_from_series(use_hc, "desaprobados", "matriculados", target_paridad=target_par)
            zt_c, _, nc = (
                _fit_damped_logit_trend(use_hc, "desaprobados", "matriculados", target_ord_idx=1.0)
                if fam == "M3_LOGIT_TENDENCIA_NO_LINEAL"
                else (np.nan, 0.0, 0)
            )
            zp_c, mp_c, _ = (
                _ewm_logit_from_series(use_hc, "desaprobados", "matriculados", target_paridad=target_par, decay=0.78, paridad_boost=3.0)
                if fam == "M4_ESTACIONAL_PARIDAD_NL"
                else (np.nan, 0.0, 0)
            )
            pref = _prefijo(cod)
            prior_ret = priors["pref_ret"].get(pref, priors["global_ret"])
            if not use_hc.empty:
                h_cr = use_hc[use_hc["retiros_total"].notna() & (use_hc["periodo"] != "24-1")]
                p_rc, m_rc, _ = _ewm_rate_from_series(h_cr, "retiros_total", "matriculados", target_paridad=target_par)
            else:
                p_rc, m_rc = np.nan, 0.0
            p_ret_cur = prior_ret if np.isnan(p_rc) else ((m_rc / (m_rc + 30.0)) * p_rc + (30.0 / (m_rc + 30.0)) * prior_ret)
            cur_agg_cache[cod] = (zc, mc, p_c_ewm, mc_r, zt_c, nc, zp_c, mp_c, p_ret_cur, use_hc)

        if (cod, esp) not in ce_agg_cache:
            h_c_orig = hist_cur_map.get(cod, pd.DataFrame())
            use_he = hist_ce_map.get((cod, esp), pd.DataFrame())
            if h_c_orig.empty and cod in equiv_map:
                eq_frames_e = [hist_ce_map[(ec, esp)] for ec in equiv_map[cod] if (ec, esp) in hist_ce_map]
                if eq_frames_e:
                    use_he = pd.concat(eq_frames_e, ignore_index=True)
            ze, me, _ = _ewm_logit_from_series(use_he, "desaprobados", "matriculados", target_paridad=target_par)
            p_ret_cur = cur_agg_cache[cod][8]
            if not use_he.empty:
                h_er = use_he[use_he["retiros_total"].notna() & (use_he["periodo"] != "24-1")]
                p_re, m_re, _ = _ewm_rate_from_series(h_er, "retiros_total", "matriculados", target_paridad=target_par)
            else:
                p_re, m_re = np.nan, 0.0
            p_ret_e = p_ret_cur if np.isnan(p_re) else ((m_re / (m_re + 30.0)) * p_re + (30.0 / (m_re + 30.0)) * p_ret_cur)
            ce_agg_cache[(cod, esp)] = (ze, me, float(np.clip(p_ret_e, 0.0, 0.25)))

    modelos: list[str] = []
    p_ret_list: list[float] = []
    p_desa_list: list[float] = []
    p_desa_sin_doc_list: list[float] = []

    for _, r in sc.iterrows():
        cod = str(r["codcur"])
        esp = str(r["especialidad"])
        pref = _prefijo(cod)
        fam = str(sel_map.get(cod, "M5_CONJUNTO_REGULARIZADO_ESP"))
        prior_d = priors["esp_pref_desa"].get((esp, pref), priors["pref_desa"].get(pref, priors["global_desa"]))
        zc, mc, p_c_ewm, mc_r, zt_c, nc, zp_c, mp_c, _, _ = cur_agg_cache[cod]
        ze, me, p_ret = ce_agg_cache[(cod, esp)]
        cap_hi = max(0.0, 1.0 - p_ret)

        p_int = float(r["dificultad_curso_intrinseca"]) if pd.notna(r["dificultad_curso_intrinseca"]) else np.nan
        eff_d = float(r["efecto_docente_aplicado"])
        d_ec = float(r["delta_carrera_curso"])
        g_adj = float(r["ajuste_no_lineal_gbdt"])

        if fam == "M7_PRIOR_CARRERA_PREFIJO" or np.isnan(zc):
            p_d = float(np.clip(prior_d + eff_d, 0.0, cap_hi))
            p_d_sin = float(np.clip(prior_d, 0.0, cap_hi))
        elif fam == "M6_EQUIVALENCIA_MALLA":
            z_cur = (mc / (mc + 35.0)) * zc + (35.0 / (mc + 35.0)) * float(_logit(prior_d))
            z_fin = z_cur if np.isnan(ze) else ((me / (me + 30.0)) * ze + (30.0 / (me + 30.0)) * z_cur)
            base_p = float(_sigmoid(z_fin))
            p_d = float(np.clip(base_p + 0.75 * eff_d + d_ec, 0.0, cap_hi))
            p_d_sin = float(np.clip(base_p, 0.0, cap_hi))
        else:
            z_cur = (mc / (mc + 35.0)) * zc + (35.0 / (mc + 35.0)) * float(_logit(prior_d))
            p_cur_shr = (mc_r / (mc_r + 35.0)) * p_c_ewm + (35.0 / (mc_r + 35.0)) * prior_d
            z_esp = z_cur if np.isnan(ze) else ((me / (me + 35.0)) * ze + (35.0 / (me + 35.0)) * z_cur)
            p_es = float(_sigmoid(z_esp))
            sig_zc = float(_sigmoid(z_cur))
            p_b2 = p_int if not np.isnan(p_int) else p_cur_shr

            if fam == "M1_ESTABLE_LOGIT_SHRINK":
                p_b1 = (0.60 * p_es + 0.40 * p_int) if not np.isnan(p_int) else p_es
                p_d = float(np.clip(p_b1 + 0.60 * eff_d + 0.50 * d_ec + 0.35 * g_adj, 0.0, cap_hi))
                p_d_sin = float(np.clip(p_b1, 0.0, cap_hi))
            elif fam == "M2_DOCENTE_NO_LINEAL_GBDT":
                p_d = float(np.clip(p_b2 + eff_d + 0.50 * d_ec + g_adj, 0.0, cap_hi))
                p_d_sin = float(np.clip(p_b2, 0.0, cap_hi))
            elif fam == "M3_LOGIT_TENDENCIA_NO_LINEAL":
                d_tr = float(np.clip(float(_sigmoid(0.70 * zt_c + 0.30 * z_cur)) - sig_zc, -0.08, 0.08)) if (nc >= 2 and not np.isnan(zt_c)) else 0.0
                p_d = float(np.clip(p_b2 + eff_d + 0.50 * d_ec + g_adj + d_tr, 0.0, cap_hi))
                p_d_sin = float(np.clip(p_b2 + d_tr, 0.0, cap_hi))
            elif fam == "M4_ESTACIONAL_PARIDAD_NL":
                d_par = float(np.clip(float(_sigmoid((mp_c / (mp_c + 35.0)) * zp_c + (35.0 / (mp_c + 35.0)) * z_cur)) - sig_zc, -0.07, 0.07)) if not np.isnan(zp_c) else 0.0
                p_d = float(np.clip(p_b2 + eff_d + 0.50 * d_ec + g_adj + d_par, 0.0, cap_hi))
                p_d_sin = float(np.clip(p_b2 + d_par, 0.0, cap_hi))
            else:
                p_b5 = (0.35 * p_cur_shr + 0.65 * p_int) if not np.isnan(p_int) else p_es
                p_d = float(np.clip(p_b5 + eff_d + 0.50 * d_ec + g_adj, 0.0, cap_hi))
                p_d_sin = float(np.clip(p_b5, 0.0, cap_hi))

        modelos.append(fam)
        p_ret_list.append(p_ret)
        p_desa_list.append(p_d)
        p_desa_sin_doc_list.append(p_d_sin)

    sc["modelo_curso"] = modelos
    sc["p_ret_pred"] = p_ret_list
    sc["p_desa_pred"] = p_desa_list
    sc["p_aprob_pred"] = np.clip(1.0 - sc["p_ret_pred"].values - sc["p_desa_pred"].values, 0.0, 1.0)
    sc["est_desa_sin_docente"] = np.round(sc["matriculados"].values * np.array(p_desa_sin_doc_list)).astype(int)

    sc = reconcile_section_specialty_counts(sc)
    sc["delta_docente"] = sc["est_desaprobados_p50"] - sc["est_desa_sin_docente"]
    return sc


def _calc_metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    yt = np.asarray(yt, dtype=float)
    yp = np.asarray(yp, dtype=float)
    if len(yt) == 0:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0}
    err = yp - yt
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return {
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(math.sqrt(float(np.mean(err ** 2))), 4),
        "r2": round(1.0 - ss_res / ss_tot, 4) if ss_tot > 0 else 0.0,
    }


def backtest_career_section_26_1(
    hist_esp_full: pd.DataFrame,
    doc_actas_sec: pd.DataFrame,
    doc_actas_esp: pd.DataFrame,
    dim_cursos: pd.DataFrame,
    equiv_map: dict[str, list[str]],
    cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Validación temporal estricta (`<= 25-2 → 26-1`) evaluando en los 3 niveles:
      1. `(especialidad, codcur, seccion)`
      2. `(especialidad, codcur)` — nuevo vs. reparto uniforme de tasa del curso (global y cursos generales)
      3. `(codcur, seccion)` — tasa agregada de sección vs. baseline sin docente
    """
    test_esp = hist_esp_full[hist_esp_full["periodo"] == "26-1"].copy()
    cd_261 = doc_actas_sec[doc_actas_sec["periodo"] == "26-1"][
        ["codcur", "seccion", "docente_id", "docente_canonico", "es_placeholder", "es_codocencia"]
    ].drop_duplicates(["codcur", "seccion"])
    cd_261["tiene_carga"] = True

    test_in = test_esp.merge(cd_261, on=["codcur", "seccion"], how="inner")
    test_in["tiene_carga"] = test_in["tiene_carga"].fillna(False).astype(bool)
    test_in["es_placeholder"] = test_in["es_placeholder"].fillna(False).astype(bool)
    sec_tot = test_in.groupby(["codcur", "seccion"])["matriculados"].transform("sum").astype(float)
    test_in["mat_seccion"] = sec_tot
    test_in["share_esp_en_seccion"] = test_in["matriculados"] / np.maximum(sec_tot, 1.0)
    test_in["n_esp_en_seccion"] = test_in.groupby(["codcur", "seccion"])["especialidad"].transform("nunique")

    # Guardar valores reales antes de predecir
    test_in["real_aprob"] = test_in["aprobados"].astype(float)
    test_in["real_desa"] = test_in["desaprobados"].astype(float)
    test_in["real_ret"] = test_in["retiros_total"].fillna(0.0).astype(float)
    test_in["real_pct_desa"] = test_in["real_desa"] / test_in["matriculados"]
    test_in["real_pct_aprob"] = test_in["real_aprob"] / test_in["matriculados"]

    target_courses = sorted(test_in["codcur"].unique().tolist())
    df_sel_tr, art_tr = select_and_fit_course_models(
        target_courses=target_courses,
        hist_esp_full=hist_esp_full,
        doc_actas_sec=doc_actas_sec,
        doc_actas_esp=doc_actas_esp,
        dim_cursos=dim_cursos,
        equiv_map=equiv_map,
        max_periodo_ord=252,
        n_cv_folds=3,
        cache=cache,
    )
    preds = predict_esp_sections(test_in, art_tr, dim_cursos, target_periodo="26-1")

    # Baseline antiguo: tasa uniforme histórica del curso (<= 25-2)
    h_252 = hist_esp_full[hist_esp_full["periodo_ord"] <= 252]
    cur_base = h_252.groupby("codcur", as_index=False).agg(mh=("matriculados", "sum"), dh=("desaprobados", "sum"), ah=("aprobados", "sum"))
    cur_base["base_pct_desa"] = cur_base["dh"] / cur_base["mh"]
    cur_base["base_pct_aprob"] = cur_base["ah"] / cur_base["mh"]
    preds = preds.merge(cur_base[["codcur", "base_pct_desa", "base_pct_aprob"]], on="codcur", how="left")
    glob_d = float(h_252["desaprobados"].sum() / h_252["matriculados"].sum())
    glob_a = float(h_252["aprobados"].sum() / h_252["matriculados"].sum())
    preds["base_pct_desa"] = preds["base_pct_desa"].fillna(glob_d)
    preds["base_pct_aprob"] = preds["base_pct_aprob"].fillna(glob_a)

    # Nivel 1: (especialidad, codcur, seccion) con matriculados >= 5
    ev1 = preds[preds["matriculados"] >= 5]
    lvl1_base_p = _calc_metrics(ev1["real_pct_desa"], ev1["base_pct_desa"])
    lvl1_new_p = _calc_metrics(ev1["real_pct_desa"], ev1["p_desa_pred"])
    lvl1_base_ap = _calc_metrics(ev1["real_pct_aprob"], ev1["base_pct_aprob"])
    lvl1_new_ap = _calc_metrics(ev1["real_pct_aprob"], ev1["p_aprob_pred"])

    # Nivel 2: (especialidad, codcur)
    ec_agg = preds.groupby(["especialidad", "codcur"], as_index=False).agg(
        mat=("matriculados", "sum"),
        real_desa=("real_desa", "sum"),
        real_aprob=("real_aprob", "sum"),
        pred_desa=("est_desaprobados_p50", "sum"),
        pred_aprob=("est_aprobados_p50", "sum"),
        base_pct_desa=("base_pct_desa", "first"),
        base_pct_aprob=("base_pct_aprob", "first"),
    )
    ec_agg["real_pct_desa"] = ec_agg["real_desa"] / ec_agg["mat"]
    ec_agg["real_pct_aprob"] = ec_agg["real_aprob"] / ec_agg["mat"]
    ec_agg["pred_pct_desa"] = ec_agg["pred_desa"] / ec_agg["mat"]
    ec_agg["pred_pct_aprob"] = ec_agg["pred_aprob"] / ec_agg["mat"]
    ec_agg["base_desa_n"] = ec_agg["base_pct_desa"] * ec_agg["mat"]
    ec_agg["n_esp_cur"] = ec_agg.groupby("codcur")["especialidad"].transform("nunique")

    ev2 = ec_agg[ec_agg["mat"] >= 5]
    ev2_gen = ev2[ev2["n_esp_cur"] >= 2]
    lvl2_base_p = _calc_metrics(ev2["real_pct_desa"], ev2["base_pct_desa"])
    lvl2_new_p = _calc_metrics(ev2["real_pct_desa"], ev2["pred_pct_desa"])
    lvl2_base_n = _calc_metrics(ev2["real_desa"], ev2["base_desa_n"])
    lvl2_new_n = _calc_metrics(ev2["real_desa"], ev2["pred_desa"])
    lvl2_gen_base = _calc_metrics(ev2_gen["real_pct_desa"], ev2_gen["base_pct_desa"])
    lvl2_gen_new = _calc_metrics(ev2_gen["real_pct_desa"], ev2_gen["pred_pct_desa"])

    # Nivel 3: (codcur, seccion)
    sec_agg = preds.groupby(["codcur", "seccion"], as_index=False).agg(
        mat=("matriculados", "sum"),
        real_desa=("real_desa", "sum"),
        pred_desa=("est_desaprobados_p50", "sum"),
        base_pct_desa=("base_pct_desa", "first"),
    )
    sec_agg["real_pct_desa"] = sec_agg["real_desa"] / sec_agg["mat"]
    sec_agg["pred_pct_desa"] = sec_agg["pred_desa"] / sec_agg["mat"]
    sec_agg["base_desa_n"] = sec_agg["base_pct_desa"] * sec_agg["mat"]
    ev3 = sec_agg[sec_agg["mat"] >= 10]
    lvl3_base_p = _calc_metrics(ev3["real_pct_desa"], ev3["base_pct_desa"])
    lvl3_new_p = _calc_metrics(ev3["real_pct_desa"], ev3["pred_pct_desa"])
    lvl3_base_n = _calc_metrics(ev3["real_desa"], ev3["base_desa_n"])
    lvl3_new_n = _calc_metrics(ev3["real_desa"], ev3["pred_desa"])

    return {
        "n_esp_sec_eval": int(len(ev1)),
        "n_esp_cur_eval": int(len(ev2)),
        "n_esp_cur_generales_eval": int(len(ev2_gen)),
        "n_secciones_eval": int(len(ev3)),
        "modelos_elegidos_bt": df_sel_tr["modelo_curso"].value_counts().to_dict(),
        "nivel_esp_sec": {
            "baseline_pct_desa": lvl1_base_p,
            "nuevo_pct_desa": lvl1_new_p,
            "baseline_pct_aprob": lvl1_base_ap,
            "nuevo_pct_aprob": lvl1_new_ap,
        },
        "nivel_esp_curso": {
            "baseline_pct_desa": lvl2_base_p,
            "nuevo_pct_desa": lvl2_new_p,
            "baseline_conteo_desa": lvl2_base_n,
            "nuevo_conteo_desa": lvl2_new_n,
            "generales_baseline_pct_desa": lvl2_gen_base,
            "generales_nuevo_pct_desa": lvl2_gen_new,
        },
        "nivel_seccion": {
            "baseline_pct_desa": lvl3_base_p,
            "nuevo_pct_desa": lvl3_new_p,
            "baseline_conteo_desa": lvl3_base_n,
            "nuevo_conteo_desa": lvl3_new_n,
        },
    }
