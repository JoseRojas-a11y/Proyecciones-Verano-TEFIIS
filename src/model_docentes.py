"""Modelo de Efectos Fijos Conjuntos Robusto (Two-Way Fixed Effects Huber-IRLS Ridge — Opción A)
para separar explícitamente la **dificultad intrínseca del curso** (α_c)
de la **exigencia intrínseca del profesor** (β_j), el efecto ciclo (τ_t)
y la interacción específica docente × curso (γ_{j,c}).

Ecuación:
    pct_desa_{j,c,t} = μ + α_c + β_j + τ_t + γ_{j,c} + ε_{j,c,t}

Ventajas (Opción A):
1. Regresión robusta Huber IRLS en Etapa 1: amortigua secciones atípicas extremas
   (|residuo| > δ) para que no distorsionen la dificultad intrínseca del curso (μ + α_c)
   ni afecten a otros profesores.
2. Ponderación estricta por cantidad de alumnos (w = w_recencia × matriculados) en Etapa 1,
   evitando amplificar secciones pequeñas.
3. Etapa 2 con pesos reales preserva la interacción específica γ_{j,c} cuando un docente
   extremo vuelve a dictar el mismo curso.
4. Entrega doble clasificación explícita: `categoria_curso_intrinseca` (curso)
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
    huber_delta: float,
    n_irls: int,
) -> tuple[float, dict[str, float], dict[str, float], dict[str, float], dict[tuple[str, str], float], pd.DataFrame]:
    """Resuelve simultáneamente μ + α_c + β_j + τ_t con Huber IRLS (Etapa 1) y γ_{j,c} (Etapa 2)."""
    work = df.copy()
    y = work["pct_desa_sec"].astype(float).values
    n = work["matriculados"].astype(float).values

    periodos_ord = sorted(work["periodo_ord"].unique())
    per_rank = {p: len(periodos_ord) - 1 - i for i, p in enumerate(periodos_ord)}
    w_rec = work["periodo_ord"].map(lambda p: decay ** per_rank[p]).values

    # Ponderación estricta por cantidad de alumnos y recencia (Opción A)
    w_base = w_rec * n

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
    P_mat = np.diag(P)

    # Etapa 1 robusta: Huber IRLS para amortiguar secciones extremas sin eliminarlas
    w_rob = w_base.copy()
    theta = np.zeros(dim, dtype=float)
    for _ in range(n_irls):
        Xw = X * w_rob[:, None]
        theta = np.linalg.solve(Xw.T @ X + P_mat, Xw.T @ y)
        resid = y - (X @ theta)
        abs_r = np.abs(resid)
        huber_scale = np.where(abs_r <= huber_delta, 1.0, huber_delta / np.maximum(abs_r, 1e-6))
        w_rob = w_base * huber_scale

    mu = float(theta[0])
    alpha = {c: float(theta[1 + c_idx[c]]) for c in courses}
    beta = {j: float(theta[1 + nc + j_idx[j]]) for j in profs}
    tau = {t: float(theta[1 + nc + nj + t_idx[t]]) for t in pers}

    # Centrar β_1 y τ a media 0 (absorbiendo en μ) para identificabilidad exacta de α_c
    b_mean = float(np.mean(list(beta.values()))) if beta else 0.0
    t_mean = float(np.mean(list(tau.values()))) if tau else 0.0
    beta = {j: float(np.clip(v - b_mean, -0.35, 0.35)) for j, v in beta.items()}
    tau = {t: v - t_mean for t, v in tau.items()}
    mu = mu + b_mean + t_mean

    work["w_comb"] = w_base
    work["w_huber"] = w_rob
    work["p_curso_intrinseco"] = work["codcur"].map(lambda c: float(np.clip(mu + alpha[c], 0.0, 1.0)))
    work["tau_periodo"] = work["periodo"].map(tau)
    work["delta_vs_curso_puro"] = work["pct_desa_sec"] - work["p_curso_intrinseco"] - work["tau_periodo"]

    # Desacoplamiento Alt 4: β_j puro como promedio equitativo entre los cursos distintos que dicta el docente
    # (ponderado solo por confiabilidad interna de cada curso: mat_jc / (mat_jc + prior))
    mat_prior = config.DOCENTE_BETA_COURSE_MAT_PRIOR
    k_courses = config.DOCENTE_BETA_K_COURSES
    pc_deltas: dict[str, list[tuple[float, float]]] = {j: [] for j in profs}
    for (j, _c), grp in work.groupby(["docente_id", "codcur"]):
        d_jc = float(np.average(grp["delta_vs_curso_puro"].values, weights=grp["w_comb"].values))
        mat_jc = float(grp["matriculados"].sum())
        rel_jc = mat_jc / (mat_jc + mat_prior)
        pc_deltas[j].append((d_jc, rel_jc))

    beta_eq: dict[str, float] = {}
    for j in profs:
        pairs = pc_deltas[j]
        if not pairs:
            beta_eq[j] = 0.0
            continue
        vals = np.array([p[0] for p in pairs])
        ws = np.array([p[1] for p in pairs])
        d_mean = float(np.average(vals, weights=ws))
        n_eff = float(np.sum(ws))
        shrink = n_eff / (n_eff + k_courses)
        beta_eq[j] = float(np.clip(shrink * d_mean, -0.35, 0.35))

    bm_eq = float(np.mean(list(beta_eq.values()))) if beta_eq else 0.0
    beta = {j: float(np.clip(v - bm_eq, -0.35, 0.35)) for j, v in beta_eq.items()}

    # Etapa 2: interacción específica docente × curso γ_{j,c} sobre pesos reales (sin recortar Huber)
    work["beta_docente"] = work["docente_id"].map(beta)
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
    huber_delta: float = config.DOCENTE_TWOWAY_HUBER_DELTA,
    n_irls: int = config.DOCENTE_TWOWAY_N_IRLS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Entrena el modelo conjunto Two-Way Fixed Effects Huber-IRLS (Opción A) sin fuga temporal.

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
        huber_delta=huber_delta,
        n_irls=n_irls,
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
        mat_sum = float(grp["matriculados"].sum())
        w_sum = float(w.sum())
        efecto_global = float(beta[doc_id])
        delta_raw_w = float(np.average(grp["delta_vs_curso_puro"].values, weights=w))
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
                "delta_desa_raw": round(delta_raw_w, 4),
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


def backtest_professor_effect_26_1(
    df_doc_actas: pd.DataFrame,
    dim_cursos: pd.DataFrame | None = None,
) -> dict[str, object]:
    """
    Validación temporal estricta: entrena solo con `<= 25-2` y evalúa sobre `26-1`
    comparando Baseline (solo curso) vs. Two-Way Huber (Opción A) vs. Opción A + GBDT Residual.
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
    y_lin_p = np.clip(base_intrinseco + scored["efecto_docente_aplicado"].values, 0.0, 1.0)

    if dim_cursos is not None and not dim_cursos.empty:
        scored_tmp = scored.copy()
        scored_tmp["pred_base"] = y_lin_p
        gbdt = fit_residual_gbdt(df_doc_actas, dim_cursos, max_periodo_ord=252)
        adj_gbdt = predict_residual_gbdt(gbdt, scored_tmp, dim_cursos)
        y_adj_p = np.clip(y_lin_p + adj_gbdt, 0.0, 1.0)
    else:
        y_adj_p = y_lin_p

    mat = scored["matriculados"].values
    y_true_n = scored["desaprobados"].values
    y_base_n = y_base_p * mat
    y_lin_n = y_lin_p * mat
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
        "lineal_pct_desa": _stats(y_true_p, y_lin_p),
        "con_docente_pct_desa": _stats(y_true_p, y_adj_p),
        "baseline_conteo": _stats(y_true_n, y_base_n),
        "lineal_conteo": _stats(y_true_n, y_lin_n),
        "con_docente_conteo": _stats(y_true_n, y_adj_n),
        "con_hist_baseline_pct": _stats(y_true_p[con_hist], y_base_p[con_hist]) if con_hist.any() else {},
        "con_hist_docente_pct": _stats(y_true_p[con_hist], y_adj_p[con_hist]) if con_hist.any() else {},
    }


class _Depth2Tree:
    """Árbol de decisión regularizado de profundidad 2 (numpy puro, sin dependencias externas)."""

    def __init__(self, min_leaf: int = 25, l2: float = 40.0):
        self.min_leaf = min_leaf
        self.l2 = l2
        self.root: tuple | None = None

    def _leaf_val(self, y: np.ndarray, w: np.ndarray) -> float:
        return float(np.sum(w * y) / (np.sum(w) + self.l2))

    def _best_split(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[int, float, float]:
        best_gain, best_f, best_thr = 0.0, -1, 0.0
        g_tot = float(np.sum(w * y))
        h_tot = float(np.sum(w))
        base_score = (g_tot ** 2) / (h_tot + self.l2)
        for f in range(X.shape[1]):
            col = X[:, f]
            for thr in np.unique(np.quantile(col, np.linspace(0.1, 0.9, 9))):
                left = col <= thr
                n_l = int(np.sum(left))
                if n_l < self.min_leaf or (len(col) - n_l) < self.min_leaf:
                    continue
                g_l = float(np.sum(w[left] * y[left]))
                h_l = float(np.sum(w[left]))
                g_r, h_r = g_tot - g_l, h_tot - h_l
                gain = (g_l ** 2) / (h_l + self.l2) + (g_r ** 2) / (h_r + self.l2) - base_score
                if gain > best_gain:
                    best_gain, best_f, best_thr = gain, f, float(thr)
        return best_f, best_thr, best_gain

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, depth: int = 2) -> "_Depth2Tree":
        def _build(idx: np.ndarray, d: int) -> tuple:
            if d == 0 or len(idx) < 2 * self.min_leaf:
                return ("leaf", self._leaf_val(y[idx], w[idx]))
            f, thr, gain = self._best_split(X[idx], y[idx], w[idx])
            if f == -1 or gain <= 1e-6:
                return ("leaf", self._leaf_val(y[idx], w[idx]))
            mask = X[idx, f] <= thr
            return ("node", f, thr, _build(idx[mask], d - 1), _build(idx[~mask], d - 1))

        self.root = _build(np.arange(len(y)), depth)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X), dtype=float)
        if self.root is None:
            return out
        for i in range(len(X)):
            node = self.root
            while node[0] == "node":
                _, f, thr, lc, rc = node
                node = lc if X[i, f] <= thr else rc
            out[i] = float(node[1])
        return out


def _build_gbdt_features(df_scored: pd.DataFrame, dim_cursos: pd.DataFrame) -> np.ndarray:
    """Construye features no lineales por sección (tamaño, ciclo malla, créditos, paridad, etc.)."""
    ciclo_cols = [c for c in ["ciclo_i1", "ciclo_i2", "ciclo_i3", "ciclo_i4"] if c in dim_cursos.columns]
    dim_c = dim_cursos[["codcur", "creditos"] + ciclo_cols].copy()
    dim_c["ciclo_min"] = dim_c[ciclo_cols].min(axis=1).fillna(10.0) if ciclo_cols else 5.0
    dim_c["creditos"] = dim_c["creditos"].fillna(3.0)
    c_map = dim_c.set_index("codcur")[["ciclo_min", "creditos"]].to_dict("index")

    n_sec_per = df_scored.groupby(["periodo", "codcur"])["seccion"].transform("count").values.astype(float)
    feats: list[list[float]] = []
    for i, (_, r) in enumerate(df_scored.iterrows()):
        ci = c_map.get(r["codcur"], {"ciclo_min": 5.0, "creditos": 3.0})
        es_impar = 1.0 if str(r.get("periodo", "")).endswith("-1") else 0.0
        pred_b = float(r["pred_base"])
        dif_c = float(r["dificultad_curso_intrinseca"]) if pd.notna(r.get("dificultad_curso_intrinseca")) else pred_b
        feats.append([
            float(r["matriculados"]),
            pred_b,
            dif_c,
            float(r["efecto_docente_aplicado"]),
            float(r["n_secciones_doc_en_curso"]),
            1.0 if r["estado_docente"] == "PRIMERA_VEZ_EN_CURSO" else 0.0,
            1.0 if r["estado_docente"] == "DOCENTE_NUEVO" else 0.0,
            float(ci["ciclo_min"]),
            float(ci["creditos"]),
            es_impar,
            float(n_sec_per[i]),
        ])
    return np.array(feats, dtype=float)


def fit_residual_gbdt(
    df_doc_actas: pd.DataFrame,
    dim_cursos: pd.DataFrame,
    max_periodo_ord: int = 261,
    n_trees: int = config.DOCENTE_GBDT_N_TREES,
    lr: float = config.DOCENTE_GBDT_LR,
    min_leaf: int = config.DOCENTE_GBDT_MIN_LEAF,
    l2: float = config.DOCENTE_GBDT_L2,
) -> dict[str, object]:
    """Entrena un GBDT regularizado de prof. 2 sobre residuos estrictamente out-of-fold (<= max_periodo_ord)."""
    reg_pers = sorted(
        df_doc_actas[(df_doc_actas["periodo_ord"] <= max_periodo_ord) & (~df_doc_actas["es_verano"])][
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
        val_per = reg_pers[idx][1]
        td, tdc, tcur = fit_professor_model(df_doc_actas, max_periodo_ord=train_max, solo_regulares=True)
        h_sub = df_doc_actas[(df_doc_actas["periodo_ord"] <= train_max) & (~df_doc_actas["es_verano"])]
        cb = h_sub.groupby("codcur", as_index=False).agg(mh=("matriculados", "sum"), dh=("desaprobados", "sum"))
        cb["p_desa_curso"] = cb["dh"] / cb["mh"]

        val_df = df_doc_actas[(df_doc_actas["periodo"] == val_per) & (df_doc_actas["matriculados"] >= 10)].copy()
        if val_df.empty:
            continue
        val_df["tiene_carga"] = True
        val_df = val_df.merge(cb[["codcur", "p_desa_curso"]], on="codcur", how="inner")
        if val_df.empty:
            continue
        sc = score_section_professors(val_df, td, tdc, tcur)
        bi = sc["dificultad_curso_intrinseca"].fillna(sc["p_desa_curso"]).values
        sc["pred_base"] = np.clip(bi + sc["efecto_docente_aplicado"].values, 0.0, 1.0)
        sc["resid"] = sc["pct_desa_sec"].values - sc["pred_base"].values
        oof_frames.append(sc)

    if not oof_frames:
        return {"trees": [], "lr": lr, "n_oof": 0}

    oof_df = pd.concat(oof_frames, ignore_index=True)
    X_oof = _build_gbdt_features(oof_df, dim_cursos)
    r_oof = oof_df["resid"].values.copy()
    w_oof = oof_df["matriculados"].astype(float).values

    trees: list[_Depth2Tree] = []
    for _ in range(n_trees):
        t = _Depth2Tree(min_leaf=min_leaf, l2=l2).fit(X_oof, r_oof, w_oof, depth=2)
        r_oof -= lr * t.predict(X_oof)
        trees.append(t)

    return {"trees": trees, "lr": lr, "n_oof": int(len(oof_df))}


def predict_residual_gbdt(
    gbdt_model: dict[str, object],
    df_scored: pd.DataFrame,
    dim_cursos: pd.DataFrame,
    clip_abs: float = config.DOCENTE_GBDT_CLIP,
) -> np.ndarray:
    """Predice la corrección no lineal acotada (±clip_abs) sobre la predicción base de Opción A."""
    trees = gbdt_model.get("trees", [])
    lr = float(gbdt_model.get("lr", config.DOCENTE_GBDT_LR))
    if not trees or df_scored.empty:
        return np.zeros(len(df_scored), dtype=float)
    X = _build_gbdt_features(df_scored, dim_cursos)
    out = np.zeros(len(df_scored), dtype=float)
    for t in trees:
        out += lr * t.predict(X)
    return np.clip(out, -clip_abs, clip_abs)
