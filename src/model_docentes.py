"""Modelo de Efectos Fijos Conjuntos Regularizados (Two-Way Fixed Effects Ridge)
para separar explícitamente la **dificultad intrínseca del curso** (α_c)
de la **exigencia intrínseca del profesor** (β_j), el efecto ciclo (τ_t)
y la interacción específica docente × curso (γ_{j,c}).

Ecuación:
    pct_desa_{j,c,t} = μ + α_c + β_j + τ_t + γ_{j,c} + ε_{j,c,t}

Ventajas frente a la estimación en 1 paso:
1. Aísla la dificultad real del curso (μ + α_c) sin que un colega outlier
   (ultra-accesible o ultra-estricto) distorsione la referencia del curso.
2. Usa ponderación balanceada por curso (n_secciones_doc_curso^{-p}) para que
   un profesor con muchas secciones en un curso difícil no pierda su perfil real
   en otros cursos.
3. Entrega doble clasificación explícita: `categoria_curso_intrinseca` (curso)
   y `categoria_docente` (profesor puro).

Reglas para secciones objetivo (`26-2`):
- Docente nuevo / placeholder (`NN`): `DOCENTE_BONUS_NUEVO` (-3.5 pp en desap. = +3.5 pp aprob.).
- Docente conocido dictando el curso por 1ra vez: `0.50 * β_j + DOCENTE_BONUS_PRIMERA_VEZ_CURSO`.
- Docente con historia en el curso: `β_j + γ_{j,c}` sobre la dificultad intrínseca `μ + α_c`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config


def _classify_professor(efecto: float) -> str:
    u = config.DOCENTE_UMBRALES
    if efecto >= u["MUY_COMPLICADO"]:
        return "MUY_COMPLICADO"
    if efecto >= u["COMPLICADO"]:
        return "COMPLICADO"
    if efecto <= u["ACCESIBLE"]:
        return "MUY_ACCESIBLE"
    if efecto <= u["ESTANDAR"]:
        return "ACCESIBLE"
    return "ESTANDAR"


def _classify_course_difficulty(p_intrinseco: float) -> str:
    u = config.CURSO_DIFICULTAD_UMBRALES
    if p_intrinseco >= u["CURSO_MUY_DIFICIL"]:
        return "CURSO_MUY_DIFICIL"
    if p_intrinseco >= u["CURSO_DIFICIL"]:
        return "CURSO_DIFICIL"
    if p_intrinseco >= u["CURSO_MODERADO"]:
        return "CURSO_MODERADO"
    return "CURSO_ACCESIBLE"


def _solve_twoway_ridge(
    df: pd.DataFrame,
    lam_c: float,
    lam_j: float,
    lam_t: float,
    lam_jc: float,
    decay: float,
    balance_power: float,
) -> tuple[float, dict[str, float], dict[str, float], dict[str, float], dict[tuple[str, str], float], pd.DataFrame]:
    """Resuelve simultáneamente μ + α_c + β_j + τ_t (Etapa 1) y γ_{j,c} (Etapa 2)."""
    work = df.copy()
    y = work["pct_desa_sec"].astype(float).values
    n = work["matriculados"].astype(float).values

    periodos_ord = sorted(work["periodo_ord"].unique())
    per_rank = {p: len(periodos_ord) - 1 - i for i, p in enumerate(periodos_ord)}
    w_rec = work["periodo_ord"].map(lambda p: decay ** per_rank[p]).values

    # Ponderación balanceada por curso para estimar β_j sin sesgo por concentración en un solo curso
    jc_counts = work.groupby(["docente_id", "codcur"])["seccion"].transform("count").values.astype(float)
    w_bal = jc_counts ** (-balance_power)
    w_stage1 = w_rec * n * w_bal
    w_full = w_rec * n

    courses = sorted(work["codcur"].unique())
    profs = sorted(work["docente_id"].unique())
    pers = sorted(work["periodo"].unique())

    c_idx = {c: i for i, c in enumerate(courses)}
    j_idx = {j: i for i, j in enumerate(profs)}
    t_idx = {t: i for i, t in enumerate(pers)}

    nc, nj, nt = len(courses), len(profs), len(pers)
    dim = 1 + nc + nj + nt
    X = np.zeros((len(work), dim), dtype=float)
    X[:, 0] = 1.0
    for row_i, (c, j, t) in enumerate(zip(work["codcur"], work["docente_id"], work["periodo"])):
        X[row_i, 1 + c_idx[c]] = 1.0
        X[row_i, 1 + nc + j_idx[j]] = 1.0
        X[row_i, 1 + nc + nj + t_idx[t]] = 1.0

    P = np.zeros(dim, dtype=float)
    P[1 : 1 + nc] = lam_c
    P[1 + nc : 1 + nc + nj] = lam_j
    P[1 + nc + nj :] = lam_t

    Xw = X * w_stage1[:, None]
    theta = np.linalg.solve(Xw.T @ X + np.diag(P), Xw.T @ y)

    mu = float(theta[0])
    alpha = {c: float(theta[1 + c_idx[c]]) for c in courses}
    beta = {j: float(theta[1 + nc + j_idx[j]]) for j in profs}
    tau = {t: float(theta[1 + nc + nj + t_idx[t]]) for t in pers}

    # Centrar β y τ a media 0 (absorbiendo en μ) para identificabilidad exacta: β_j=0 = docente promedio
    b_mean = float(np.mean(list(beta.values()))) if beta else 0.0
    t_mean = float(np.mean(list(tau.values()))) if tau else 0.0
    beta = {j: float(np.clip(v - b_mean, -0.35, 0.35)) for j, v in beta.items()}
    tau = {t: v - t_mean for t, v in tau.items()}
    mu = mu + b_mean + t_mean

    # Etapa 2: interacción específica docente × curso γ_{j,c} sobre residuos de Etapa 1
    work["w_comb"] = w_full
    work["w_bal"] = w_stage1
    work["p_curso_intrinseco"] = work["codcur"].map(lambda c: float(np.clip(mu + alpha[c], 0.0, 1.0)))
    work["beta_docente"] = work["docente_id"].map(beta)
    work["tau_periodo"] = work["periodo"].map(tau)
    work["delta_vs_curso_puro"] = work["pct_desa_sec"] - work["p_curso_intrinseco"] - work["tau_periodo"]
    work["resid_stage1"] = work["delta_vs_curso_puro"] - work["beta_docente"]

    gamma: dict[tuple[str, str], float] = {}
    for (j, c), grp in work.groupby(["docente_id", "codcur"]):
        num = float(np.sum(grp["w_comb"].values * grp["resid_stage1"].values))
        den = float(np.sum(grp["w_comb"].values) + lam_jc)
        gamma[(j, c)] = float(np.clip(num / den, -0.25, 0.25))

    return mu, alpha, beta, tau, gamma, work


def fit_professor_model(
    df_doc_actas: pd.DataFrame,
    max_periodo_ord: int = 261,
    solo_regulares: bool = True,
    lam_c: float = config.DOCENTE_TWOWAY_LAM_CURSO,
    lam_j: float = config.DOCENTE_TWOWAY_LAM_DOCENTE,
    lam_t: float = config.DOCENTE_TWOWAY_LAM_PERIODO,
    lam_jc: float = config.DOCENTE_TWOWAY_LAM_INTERACCION,
    decay: float = config.DOCENTE_DECAY_RECENCIA,
    balance_power: float = config.DOCENTE_TWOWAY_BALANCE_POWER,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Entrena el modelo conjunto Two-Way Fixed Effects sin fuga temporal.

    Retorna:
      - `perfil_docentes`: efecto puro β_j por profesor (independiente de dificultad del curso).
      - `perfil_docentes_curso`: efecto total β_j + γ_{j,c} e interacción por par (docente, curso).
      - `perfil_cursos`: dificultad intrínseca pura μ + α_c por curso (con docente promedio β=0).
    """
    df = df_doc_actas.copy()
    df = df[
        (df["periodo_ord"] <= max_periodo_ord)
        & (~df["es_placeholder"])
        & df["docente_id"].notna()
        & (df["matriculados"] >= 5)
    ].copy()
    if solo_regulares:
        df = df[~df["es_verano"]].copy()

    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    mu, alpha, beta, _tau, gamma, work = _solve_twoway_ridge(
        df,
        lam_c=lam_c,
        lam_j=lam_j,
        lam_t=lam_t,
        lam_jc=lam_jc,
        decay=decay,
        balance_power=balance_power,
    )

    # Tabla 0: Dificultad intrínseca pura por curso (μ + α_c)
    curso_rows: list[dict[str, object]] = []
    for codcur, grp in work.groupby("codcur"):
        w = grp["w_comb"].values
        p_raw = float(np.average(grp["pct_desa_sec"].values, weights=w))
        p_int = float(np.clip(mu + alpha[codcur], 0.0, 1.0))
        beta_prom_curso = float(np.average(grp["beta_docente"].values, weights=w))
        curso_rows.append(
            {
                "codcur": codcur,
                "nombre_curso": grp["nombre_curso"].iloc[-1],
                "n_secciones_hist": int(len(grp)),
                "n_docentes_distintos": int(grp["docente_id"].nunique()),
                "total_alumnos_hist": int(grp["matriculados"].sum()),
                "pct_desa_raw_prom": round(p_raw, 4),
                "dificultad_curso_intrinseca": round(p_int, 4),
                "alpha_curso": round(alpha[codcur], 4),
                "sesgo_composicion_docente": round(p_raw - p_int, 4),
                "efecto_docente_promedio_en_curso": round(beta_prom_curso, 4),
                "categoria_curso_intrinseca": _classify_course_difficulty(p_int),
            }
        )
    perfil_cursos = (
        pd.DataFrame(curso_rows)
        .sort_values("dificultad_curso_intrinseca", ascending=False)
        .reset_index(drop=True)
    )
    curso_int_map = perfil_cursos.set_index("codcur")["dificultad_curso_intrinseca"].to_dict()
    curso_cat_map = perfil_cursos.set_index("codcur")["categoria_curso_intrinseca"].to_dict()

    # Tabla 1: Perfil Global Puro del Docente (β_j)
    global_rows: list[dict[str, object]] = []
    for doc_id, grp in work.groupby("docente_id"):
        w = grp["w_comb"].values
        w_bal = grp["w_bal"].values
        mat_sum = float(grp["matriculados"].sum())
        w_sum = float(w.sum())
        efecto_global = float(beta[doc_id])
        delta_raw_bal = float(np.average(grp["delta_vs_curso_puro"].values, weights=w_bal))
        pct_desa_prom = float(np.average(grp["pct_desa_sec"].values, weights=w))
        pct_aprob_prom = float(np.average(grp["pct_aprob_sec"].values, weights=w))
        dif_cursos_prom = float(np.average(grp["p_curso_intrinseco"].values, weights=w))
        std_res = float(grp["delta_vs_curso_puro"].std()) if len(grp) >= 2 else 0.0
        indice = float(np.clip(50.0 + 150.0 * efecto_global, 0.0, 100.0))

        global_rows.append(
            {
                "docente_id": doc_id,
                "docente_canonico": grp["docente_canonico"].iloc[-1],
                "dni": grp["dni"].dropna().iloc[-1] if grp["dni"].notna().any() else None,
                "n_secciones_hist": int(len(grp)),
                "n_periodos_hist": int(grp["periodo"].nunique()),
                "n_cursos_distintos": int(grp["codcur"].nunique()),
                "total_alumnos_hist": int(mat_sum),
                "peso_efectivo": round(w_sum, 1),
                "ultimo_periodo": grp.sort_values("periodo_ord")["periodo"].iloc[-1],
                "pct_aprob_raw_prom": round(pct_aprob_prom, 4),
                "pct_desa_raw_prom": round(pct_desa_prom, 4),
                "dificultad_cursos_dictados_prom": round(dif_cursos_prom, 4),
                "delta_desa_raw": round(delta_raw_bal, 4),
                "efecto_docente_global": round(efecto_global, 4),
                "std_residuo_docente": round(std_res, 4),
                "indice_dificultad_0_100": round(indice, 1),
                "categoria_docente": _classify_professor(efecto_global),
            }
        )

    perfil_doc = (
        pd.DataFrame(global_rows)
        .sort_values("efecto_docente_global", ascending=False)
        .reset_index(drop=True)
    )

    # Tabla 2: Perfil Docente × Curso (β_j + γ_{j,c})
    pc_rows: list[dict[str, object]] = []
    for (doc_id, codcur), grp in work.groupby(["docente_id", "codcur"]):
        w = grp["w_comb"].values
        mat_sum = float(grp["matriculados"].sum())
        delta_pc = float(np.average(grp["delta_vs_curso_puro"].values, weights=w))
        eff_g = float(beta[doc_id])
        inter_jc = float(gamma.get((doc_id, codcur), 0.0))
        eff_pc = float(np.clip(eff_g + inter_jc, -0.35, 0.35))

        pc_rows.append(
            {
                "docente_id": doc_id,
                "docente_canonico": grp["docente_canonico"].iloc[-1],
                "codcur": codcur,
                "nombre_curso": grp["nombre_curso"].iloc[-1],
                "dificultad_curso_intrinseca": curso_int_map.get(codcur),
                "categoria_curso_intrinseca": curso_cat_map.get(codcur),
                "n_secciones_curso": int(len(grp)),
                "total_alumnos_curso": int(mat_sum),
                "pct_aprob_curso_prom": round(float(np.average(grp["pct_aprob_sec"].values, weights=w)), 4),
                "pct_desa_curso_prom": round(float(np.average(grp["pct_desa_sec"].values, weights=w)), 4),
                "delta_desa_curso_raw": round(delta_pc, 4),
                "efecto_docente_global": round(eff_g, 4),
                "interaccion_docente_curso": round(inter_jc, 4),
                "efecto_docente_curso": round(eff_pc, 4),
                "categoria_docente_puro": _classify_professor(eff_g),
                "categoria_docente_curso": _classify_professor(eff_pc),
                "ultimo_periodo_curso": grp.sort_values("periodo_ord")["periodo"].iloc[-1],
            }
        )

    perfil_dc = (
        pd.DataFrame(pc_rows)
        .sort_values(["codcur", "efecto_docente_curso"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return perfil_doc, perfil_dc, perfil_cursos


def score_section_professors(
    df_target_sections: pd.DataFrame,
    perfil_docentes: pd.DataFrame,
    perfil_doc_curso: pd.DataFrame,
    perfil_cursos: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Asigna efecto puro docente, interacción en curso y dificultad intrínseca del curso a cada sección."""
    g_map = (
        perfil_docentes.set_index("docente_id")[
            ["efecto_docente_global", "categoria_docente", "indice_dificultad_0_100", "n_secciones_hist"]
        ].to_dict("index")
        if not perfil_docentes.empty
        else {}
    )
    dc_map = (
        perfil_doc_curso.set_index(["docente_id", "codcur"])[
            [
                "efecto_docente_curso",
                "efecto_docente_global",
                "interaccion_docente_curso",
                "categoria_docente_puro",
                "categoria_docente_curso",
                "n_secciones_curso",
            ]
        ].to_dict("index")
        if not perfil_doc_curso.empty
        else {}
    )
    c_map = (
        perfil_cursos.set_index("codcur")[
            ["dificultad_curso_intrinseca", "categoria_curso_intrinseca"]
        ].to_dict("index")
        if perfil_cursos is not None and not perfil_cursos.empty
        else {}
    )

    out_rows: list[dict[str, object]] = []
    for _, r in df_target_sections.iterrows():
        doc_id = r.get("docente_id")
        codcur = r["codcur"]
        has_carga = bool(r.get("tiene_carga", True))
        es_ph = bool(r.get("es_placeholder", False))
        cinfo = c_map.get(codcur, {})
        dif_c = cinfo.get("dificultad_curso_intrinseca", np.nan)
        cat_c = cinfo.get("categoria_curso_intrinseca", "SIN_HISTORIA_CURSO")

        if not has_carga:
            estado = "SIN_CARGA_ASIGNADA"
            cat_puro = "SIN_CARGA"
            cat = "SIN_CARGA"
            eff = 0.0
            ind = 50.0
            n_hist_cur = 0
        elif es_ph or pd.isna(doc_id) or doc_id not in g_map:
            estado = "DOCENTE_NUEVO"
            cat_puro = "NUEVO_SIN_HISTORIA"
            cat = "NUEVO_SIN_HISTORIA"
            eff = float(config.DOCENTE_BONUS_NUEVO)
            ind = round(50.0 + 150.0 * eff, 1)
            n_hist_cur = 0
        elif (doc_id, codcur) in dc_map:
            info = dc_map[(doc_id, codcur)]
            estado = "CON_HISTORIA_EN_CURSO"
            cat_puro = str(info["categoria_docente_puro"])
            cat = str(info["categoria_docente_curso"])
            eff = float(info["efecto_docente_curso"])
            ind = round(float(np.clip(50.0 + 150.0 * float(info["efecto_docente_global"]), 0.0, 100.0)), 1)
            n_hist_cur = int(info["n_secciones_curso"])
        else:
            ginfo = g_map[doc_id]
            estado = "PRIMERA_VEZ_EN_CURSO"
            cat_puro = str(ginfo["categoria_docente"])
            eff = float(
                np.clip(
                    0.50 * float(ginfo["efecto_docente_global"]) + config.DOCENTE_BONUS_PRIMERA_VEZ_CURSO,
                    -0.15,
                    0.15,
                )
            )
            cat = f"{cat_puro}_1RA_VEZ"
            ind = round(float(np.clip(50.0 + 150.0 * float(ginfo["efecto_docente_global"]), 0.0, 100.0)), 1)
            n_hist_cur = 0

        out_rows.append(
            {
                "dificultad_curso_intrinseca": dif_c,
                "categoria_curso_intrinseca": cat_c,
                "estado_docente": estado,
                "categoria_docente_puro": cat_puro,
                "categoria_docente": cat,
                "efecto_docente_aplicado": round(eff, 4),
                "indice_dificultad_docente": ind,
                "n_secciones_doc_en_curso": n_hist_cur,
            }
        )

    return pd.concat(
        [df_target_sections.reset_index(drop=True), pd.DataFrame(out_rows)], axis=1
    )


def backtest_professor_effect_26_1(df_doc_actas: pd.DataFrame) -> dict[str, object]:
    """
    Validación temporal estricta: entrena solo con `<= 25-2` y evalúa sobre `26-1`
    comparando Baseline (solo tasa del curso) vs. Two-Way Fixed Effects (Curso + Docente).
    """
    train_doc, train_dc, train_cur = fit_professor_model(
        df_doc_actas, max_periodo_ord=252, solo_regulares=True
    )

    hist_reg = df_doc_actas[(df_doc_actas["periodo_ord"] <= 252) & (~df_doc_actas["es_verano"])]
    cur_base = (
        hist_reg.groupby("codcur", as_index=False)
        .agg(mat_h=("matriculados", "sum"), desa_h=("desaprobados", "sum"))
    )
    cur_base["p_desa_curso"] = cur_base["desa_h"] / cur_base["mat_h"]

    test = df_doc_actas[
        (df_doc_actas["periodo"] == "26-1") & (df_doc_actas["matriculados"] >= 10)
    ].copy()
    test["tiene_carga"] = True
    test = test.merge(cur_base[["codcur", "p_desa_curso"]], on="codcur", how="inner")
    scored = score_section_professors(test, train_doc, train_dc, train_cur)

    y_true_p = scored["pct_desa_sec"].values
    y_base_p = scored["p_desa_curso"].values
    base_intrinseco = scored["dificultad_curso_intrinseca"].fillna(scored["p_desa_curso"]).values
    y_adj_p = np.clip(base_intrinseco + scored["efecto_docente_aplicado"].values, 0.0, 1.0)

    mat = scored["matriculados"].values
    y_true_n = scored["desaprobados"].values
    y_base_n = y_base_p * mat
    y_adj_n = y_adj_p * mat

    def _stats(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
        err = yp - yt
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        return {
            "mae": round(float(np.mean(np.abs(err))), 4),
            "rmse": round(math.sqrt(float(np.mean(err ** 2))), 4),
            "r2": round(1.0 - ss_res / ss_tot, 4) if ss_tot > 0 else 0.0,
        }

    con_hist = scored["estado_docente"] == "CON_HISTORIA_EN_CURSO"
    return {
        "n_secciones_eval": int(len(scored)),
        "n_con_historia_en_curso": int(con_hist.sum()),
        "n_primera_vez": int((scored["estado_docente"] == "PRIMERA_VEZ_EN_CURSO").sum()),
        "n_nuevos": int((scored["estado_docente"] == "DOCENTE_NUEVO").sum()),
        "baseline_pct_desa": _stats(y_true_p, y_base_p),
        "con_docente_pct_desa": _stats(y_true_p, y_adj_p),
        "baseline_conteo": _stats(y_true_n, y_base_n),
        "con_docente_conteo": _stats(y_true_n, y_adj_n),
        "con_hist_baseline_pct": _stats(y_true_p[con_hist], y_base_p[con_hist]) if con_hist.any() else {},
        "con_hist_docente_pct": _stats(y_true_p[con_hist], y_adj_p[con_hist]) if con_hist.any() else {},
    }
