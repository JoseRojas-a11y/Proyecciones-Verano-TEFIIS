"""Estimación estadística individualizada por curso y sección de actas 2026-2,
integrando el **efecto del profesor** (Two-Way Fixed Effects Huber-IRLS Ridge — Opción A).

Salidas principales:
- `outputs/docentes/perfil_docentes.csv` (.parquet)
- `outputs/docentes/perfil_docentes_curso.csv` (.parquet)
- `outputs/docentes/resumen_docentes.md`
- `outputs/estimado_26_2/estimado_actas_2026_2.csv` (.parquet)
- `outputs/estimado_26_2/estimado_actas_2026_2_seccion.csv` (.parquet)
- `outputs/estimado_26_2/resumen_estimado_26_2.md`
- `data/gold/features_verano_26_3_base.parquet` (+ csv/)

Uso:
    .venv\\Scripts\\python.exe estimate_actas_26_2.py
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config
from src.model_docentes import (
    backtest_professor_effect_26_1,
    fit_professor_model,
    fit_residual_gbdt,
    predict_residual_gbdt,
    score_section_professors,
)
from src.utils_normalize import save_table

OUT_DIR = config.BASE_DIR / "outputs" / "estimado_26_2"
DOC_OUT_DIR = config.DOCENTES_OUT_DIR


def _weighted_ewm_rate(
    df_hist: pd.DataFrame,
    num_col: str,
    den_col: str,
    target_paridad: str = "-2",
    decay: float = 0.72,
    paridad_boost: float = 1.35,
) -> tuple[float, float, int]:
    """Calcula tasa ponderada por recencia (EWM) y estacionalidad par/impar."""
    valid = df_hist[(df_hist[den_col] > 0) & df_hist[num_col].notna()].sort_values("periodo_ord")
    if valid.empty:
        return (np.nan, np.nan, 0)

    n = len(valid)
    recency_w = np.array([decay ** (n - 1 - i) for i in range(n)], dtype=float)
    season_w = np.where(valid["periodo"].str.endswith(target_paridad), paridad_boost, 1.0)
    size_w = np.sqrt(valid[den_col].astype(float).values)
    w = recency_w * season_w * size_w

    rates = (valid[num_col].astype(float).values / valid[den_col].astype(float).values).clip(0.0, 1.0)
    est = float(np.average(rates, weights=w))
    std = math.sqrt(max(float(np.average((rates - est) ** 2, weights=w)), 0.0)) if n >= 2 else np.nan
    return (est, std, n)


def _classify_difficulty_profile(
    pct_aprob: float,
    pct_desa: float,
    std_sec: float,
    std_ciclo: float,
    n_ciclos: int,
) -> str:
    if n_ciclos <= 1:
        return "NUEVO_POCA_HISTORIA"
    if pct_aprob >= 0.92 and (std_sec < 0.12) and (std_ciclo < 0.08):
        return "SIEMPRE_APRUEBA"
    if pct_desa >= 0.35:
        return "CUELLO_DE_BOTELLA"
    if std_sec >= 0.22 or std_ciclo >= 0.14:
        return "ALTA_VARIABILIDAD_DOCENTE"
    if pct_aprob >= 0.80:
        return "APROBACION_ALTA_ESTABLE"
    return "MODERADO"


def _write_docentes_report(
    perfil_doc: pd.DataFrame,
    perfil_cursos: pd.DataFrame,
    df_est_sec: pd.DataFrame,
    bt: dict[str, object],
) -> None:
    DOC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat_counts = perfil_doc["categoria_docente"].value_counts().to_dict()
    est_262_counts = df_est_sec["estado_docente"].value_counts().to_dict()

    # Filtrar docentes con >= 3 secciones para rankings representativos
    rep = perfil_doc[perfil_doc["n_secciones_hist"] >= 3].copy()
    top_comp = rep.sort_values("efecto_docente_global", ascending=False).head(15)
    top_acc = rep.sort_values("efecto_docente_global", ascending=True).head(15)
    nuevos_262 = df_est_sec[df_est_sec["estado_docente"] == "DOCENTE_NUEVO"][
        ["codcur", "seccion", "docente_canonico", "matriculados", "efecto_docente_aplicado"]
    ]

    bp = bt["baseline_pct_desa"]
    lp = bt.get("lineal_pct_desa", {})
    dp = bt["con_docente_pct_desa"]
    bc = bt["baseline_conteo"]
    lc = bt.get("lineal_conteo", {})
    dc = bt["con_docente_conteo"]
    hbp = bt.get("con_hist_baseline_pct", {})
    hdp = bt.get("con_hist_docente_pct", {})

    lines = [
        "# Clasificación y Efecto Docente — FIIS-UNI (2024-1 a 2026-1 → 2026-2)",
        "",
        "> **Metodología:** Modelo híbrido **Two-Way Huber-IRLS Ridge (`α_c` por alumnos) + `β_j` equitativo por curso (Alt 4) + GBDT Residual regularizado**: `pct_desa = μ + α_c (curso) + β_j (docente puro) + τ_t (ciclo) + γ_{j,c} (interacción) + g_GBDT(x)`.",
        f"> Parámetros: `λ_curso={config.DOCENTE_TWOWAY_LAM_CURSO}`, `λ_docente={config.DOCENTE_TWOWAY_LAM_DOCENTE}`, `λ_periodo={config.DOCENTE_TWOWAY_LAM_PERIODO}`, `λ_interacción={config.DOCENTE_TWOWAY_LAM_INTERACCION}`, `huber_delta={config.DOCENTE_TWOWAY_HUBER_DELTA}`, `GBDT(trees={config.DOCENTE_GBDT_N_TREES}, lr={config.DOCENTE_GBDT_LR}, l2={config.DOCENTE_GBDT_L2}, clip=±{config.DOCENTE_GBDT_CLIP*100:.0f}pp)`, `decay={config.DOCENTE_DECAY_RECENCIA}`, bonus nuevo `={config.DOCENTE_BONUS_NUEVO:+.3f}`, 1ra vez `={config.DOCENTE_BONUS_PRIMERA_VEZ_CURSO:+.3f}`.",
        "",
        "## 1. Resumen de Clasificación",
        "",
        f"- **Docentes históricos perfilados:** `{len(perfil_doc)}`",
        f"- **Distribución por categoría global:** `{cat_counts}`",
        f"- **Cobertura en `26-2` (377 secciones):** `{est_262_counts}`",
        "",
        "## 2. Validación Temporal (`<= 25-2` → `26-1`)",
        "",
        f"Evaluado sobre **`{bt['n_secciones_eval']}` secciones** de `26-1` (`con_historia_en_curso={bt['n_con_historia_en_curso']}`, `primera_vez={bt['n_primera_vez']}`, `nuevos={bt['n_nuevos']}`).",
        "",
        "| Modelo | MAE `% desa` | RMSE `% desa` | R² `% desa` | MAE `# desap` | RMSE `# desap` | R² `# desap` |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Baseline (solo curso) | {bp['mae']*100:.2f} pp | {bp['rmse']*100:.2f} pp | {bp['r2']:.4f} | {bc['mae']:.2f} | {bc['rmse']:.2f} | {bc['r2']:.4f} |",
        f"| Two-Way Huber + β_j equitativo (Alt 4 lineal) | {lp.get('mae', dp['mae'])*100:.2f} pp | {lp.get('rmse', dp['rmse'])*100:.2f} pp | {lp.get('r2', dp['r2']):.4f} | {lc.get('mae', dc['mae']):.2f} | {lc.get('rmse', dc['rmse']):.2f} | {lc.get('r2', dc['r2']):.4f} |",
        f"| **Alt 4 + GBDT Residual (Prod.)** | **{dp['mae']*100:.2f} pp** | **{dp['rmse']*100:.2f} pp** | **{dp['r2']:.4f}** | **{dc['mae']:.2f}** | **{dc['rmse']:.2f}** | **{dc['r2']:.4f}** |",
    ]
    if hbp and hdp:
        lines.extend([
            "",
            f"- **Solo secciones con historia previa en el mismo curso ({bt['n_con_historia_en_curso']}):** "
            f"MAE `% desa` baja de `{hbp['mae']*100:.2f} pp` → **`{hdp['mae']*100:.2f} pp`** "
            f"(RMSE `{hbp['rmse']*100:.2f}` → **`{hdp['rmse']*100:.2f} pp`**, R² `{hbp['r2']:.4f}` → **`{hdp['r2']:.4f}`**).",
        ])

    lines.extend([
        "",
        "## 3. Top 15 Docentes Más Complicados (`>= 3` secciones históricas)",
        "",
        "| Docente | Secc | Alumnos | `% Aprob` | `% Desap` | Efecto vs Media | Índice (0-100) | Categoría |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for _, r in top_comp.iterrows():
        lines.append(
            f"| {r['docente_canonico']} | {int(r['n_secciones_hist'])} | {int(r['total_alumnos_hist'])} | "
            f"{r['pct_aprob_raw_prom']*100:.1f}% | {r['pct_desa_raw_prom']*100:.1f}% | "
            f"**{r['efecto_docente_global']*100:+.1f} pp** | {r['indice_dificultad_0_100']:.1f} | `{r['categoria_docente']}` |"
        )

    lines.extend([
        "",
        "## 4. Top 15 Docentes Más Accesibles (`>= 3` secciones históricas)",
        "",
        "| Docente | Secc | Alumnos | `% Aprob` | `% Desap` | Efecto vs Media | Índice (0-100) | Categoría |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for _, r in top_acc.iterrows():
        lines.append(
            f"| {r['docente_canonico']} | {int(r['n_secciones_hist'])} | {int(r['total_alumnos_hist'])} | "
            f"{r['pct_aprob_raw_prom']*100:.1f}% | {r['pct_desa_raw_prom']*100:.1f}% | "
            f"**{r['efecto_docente_global']*100:+.1f} pp** | {r['indice_dificultad_0_100']:.1f} | `{r['categoria_docente']}` |"
        )

    lines.extend([
        "",
        "## 5. Top 15 Cursos por Dificultad Intrínseca Pura (`μ + α_c`, con docente promedio `β = 0`)",
        "",
        "| Código | Curso | Secc | Docentes | `% Desap Crudo` | `Dif. Intrínseca` | Sesgo Composición | Categoría Curso |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    top_cur_dif = perfil_cursos[perfil_cursos["n_secciones_hist"] >= 3].head(15)
    for _, r in top_cur_dif.iterrows():
        lines.append(
            f"| `{r['codcur']}` | {r['nombre_curso']} | {int(r['n_secciones_hist'])} | {int(r['n_docentes_distintos'])} | "
            f"{r['pct_desa_raw_prom']*100:.1f}% | **{r['dificultad_curso_intrinseca']*100:.1f}%** | "
            f"{r['sesgo_composicion_docente']*100:+.1f} pp | `{r['categoria_curso_intrinseca']}` |"
        )

    lines.extend([
        "",
        f"## 6. Secciones con Docente Nuevo / Placeholder en `26-2` (`{len(nuevos_262)}` secciones)",
        "",
        "| Curso | Secc | Docente | Matriculados | Ajuste aplicado (`% desa`) |",
        "|---|---|---|---:|---:|",
    ])
    for _, r in nuevos_262.sort_values(["codcur", "seccion"]).iterrows():
        nm = r["docente_canonico"] if pd.notna(r["docente_canonico"]) and r["docente_canonico"] else "(NN / Placeholder)"
        lines.append(
            f"| `{r['codcur']}` | `{r['seccion']}` | {nm} | {int(r['matriculados'])} | {r['efecto_docente_aplicado']*100:+.1f} pp |"
        )

    (DOC_OUT_DIR / "resumen_docentes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOC_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cargar datos limpios
    dim = pd.read_parquet(config.SILVER_DIR / "dim_cursos.parquet")
    df_equiv = (
        pd.read_parquet(config.SILVER_DIR / "dim_equivalencias.parquet")
        if (config.SILVER_DIR / "dim_equivalencias.parquet").exists()
        else pd.DataFrame()
    )
    actas_cur = pd.read_parquet(config.SILVER_DIR / "fact_actas_curso.parquet")
    actas_sec = pd.read_parquet(config.SILVER_DIR / "fact_actas_seccion.parquet")
    vac = pd.read_parquet(config.SILVER_DIR / "fact_vacantes_seccion.parquet")
    carga_doc = pd.read_parquet(config.SILVER_DIR / "fact_carga_docentes.parquet")
    doc_actas = pd.read_parquet(config.SILVER_DIR / "fact_docente_seccion_actas.parquet")

    # Mapa de equivalencias: codcur_nuevo -> lista de codcur_antiguo
    equiv_map: dict[str, list[str]] = (
        df_equiv.groupby("codcur_nuevo")["codcur_antiguo"]
        .apply(lambda s: sorted(set(s)))
        .to_dict()
        if not df_equiv.empty
        else {}
    )

    # 2. Entrenar modelo conjunto Two-Way Huber-IRLS + GBDT Residual (<= 26-1) + backtest <= 25-2 -> 26-1
    perfil_doc, perfil_dc, perfil_cursos = fit_professor_model(
        doc_actas, max_periodo_ord=261, solo_regulares=True
    )
    gbdt_resid = fit_residual_gbdt(doc_actas, dim, max_periodo_ord=261)
    bt_doc = backtest_professor_effect_26_1(doc_actas, dim_cursos=dim)

    perfil_doc.to_parquet(DOC_OUT_DIR / "perfil_docentes.parquet", index=False)
    perfil_doc.to_csv(DOC_OUT_DIR / "perfil_docentes.csv", index=False, encoding="utf-8-sig")
    perfil_dc.to_parquet(DOC_OUT_DIR / "perfil_docentes_curso.parquet", index=False)
    perfil_dc.to_csv(DOC_OUT_DIR / "perfil_docentes_curso.csv", index=False, encoding="utf-8-sig")
    perfil_cursos.to_parquet(DOC_OUT_DIR / "perfil_cursos_dificultad.parquet", index=False)
    perfil_cursos.to_csv(DOC_OUT_DIR / "perfil_cursos_dificultad.csv", index=False, encoding="utf-8-sig")

    # 3. Estimación base por curso (22-2 .. 26-1, sin efecto docente aún)
    reg_cur = actas_cur[(~actas_cur["es_verano"]) & (actas_cur["periodo_ord"] <= 261)].copy()
    reg_sec = actas_sec[
        (~actas_sec["es_verano"]) & (~actas_sec["es_consolidado"]) & (actas_sec["periodo_ord"] <= 261)
    ].copy()
    reg_cur["prefijo"] = reg_cur["codcur"].str.extract(r"^([A-Z]+)")

    def _group_prior(df_g: pd.DataFrame) -> dict[str, float]:
        mat_sum = float(df_g["matriculados"].sum())
        ret_valid = df_g[df_g["retiros_total"].notna() & (df_g["periodo"] != "24-1")]
        ret_mat = float(ret_valid["matriculados"].sum())
        p_ret = float(ret_valid["retiros_total"].sum() / ret_mat) if ret_mat > 0 else 0.03
        p_desa = float(df_g["desaprobados"].sum() / mat_sum) if mat_sum > 0 else 0.15
        return {"p_ret": p_ret, "p_desa": p_desa}

    global_prior = _group_prior(reg_cur)
    prefix_priors = {p: _group_prior(grp) for p, grp in reg_cur.groupby("prefijo")}

    v262_sec = vac[vac["periodo"] == "26-2"].copy()
    v262_cur = (
        v262_sec.groupby("codcur", as_index=False)
        .agg(
            nombre_26_2=("nombre_curso", "first"),
            secciones_26_2=("seccion", "nunique"),
            vacantes_26_2=("vacantes", "sum"),
            matriculados_26_2=("matriculados", "sum"),
        )
    )
    v262_cur["ocupacion_26_2"] = np.where(
        v262_cur["vacantes_26_2"] > 0,
        (v262_cur["matriculados_26_2"] / v262_cur["vacantes_26_2"]).round(4),
        0.0,
    )
    dim_keep = [
        c for c in [
            "codcur", "nombre_norm", "prefijo", "departamento",
            "prereq_1", "prereq_2", "creditos", "arquetipo_verano",
            "ciclo_i1", "ciclo_i2", "ciclo_i3", "ciclo_i4", "codcur_equivalente_antiguo",
        ]
        if c in dim.columns
    ]
    v262_cur = v262_cur.merge(dim[dim_keep], on="codcur", how="left")
    v262_cur["prefijo"] = v262_cur["prefijo"].fillna(v262_cur["codcur"].str.extract(r"^([A-Z]+)")[0])
    v262_cur["arquetipo_verano"] = v262_cur["arquetipo_verano"].fillna("F_NULA_ESTRUCTURAL")

    sec_filt = reg_sec[reg_sec["matriculados"] >= 10].copy()
    sec_disp = (
        sec_filt.groupby("codcur", as_index=False)
        .agg(
            n_secciones_hist=("seccion", "count"),
            std_aprob_secciones=("pct_aprob_calc", "std"),
            min_aprob_seccion=("pct_aprob_calc", "min"),
            max_aprob_seccion=("pct_aprob_calc", "max"),
        )
    )

    M_PRIOR = 40.0
    course_base_rows = []
    for _, row in v262_cur.iterrows():
        cod = row["codcur"]
        pref = str(row["prefijo"])
        mat_262 = int(row["matriculados_26_2"])
        prior = prefix_priors.get(pref, global_prior)

        hist = reg_cur[reg_cur["codcur"] == cod].sort_values("periodo_ord")
        eq_codes_used: list[str] = []
        # Si es curso de nueva malla sin actas directas, heredar historial de equivalentes oficiales
        if hist.empty and cod in equiv_map:
            eq_candidates = equiv_map[cod]
            hist_eq_raw = reg_cur[reg_cur["codcur"].isin(eq_candidates)].copy()
            if not hist_eq_raw.empty:
                eq_codes_used = sorted(hist_eq_raw["codcur"].unique().tolist())
                hist = (
                    hist_eq_raw.groupby(["periodo", "periodo_ord"], as_index=False)
                    .agg(
                        matriculados=("matriculados", "sum"),
                        aprobados=("aprobados", "sum"),
                        desaprobados=("desaprobados", "sum"),
                        retiros_total=("retiros_total", lambda s: s.sum(min_count=1)),
                        mat_i1=("mat_i1", "sum"),
                        mat_i2=("mat_i2", "sum"),
                        mat_i3=("mat_i3", "sum"),
                        mat_i4=("mat_i4", "sum"),
                    )
                    .sort_values("periodo_ord")
                )
                hist["pct_aprob"] = hist["aprobados"] / hist["matriculados"]
                hist["pct_desa"] = hist["desaprobados"] / hist["matriculados"]

        hist_ret = hist[hist["retiros_total"].notna() & (hist["periodo"] != "24-1")]
        total_mat_hist = float(hist["matriculados"].sum()) if not hist.empty else 0.0

        p_ret_raw, _, n_ret = _weighted_ewm_rate(hist_ret, "retiros_total", "matriculados")
        if n_ret == 0 or np.isnan(p_ret_raw):
            p_ret_est = prior["p_ret"]
        else:
            w_data = total_mat_hist / (total_mat_hist + M_PRIOR)
            p_ret_est = w_data * p_ret_raw + (1.0 - w_data) * prior["p_ret"]
        p_ret_est = float(np.clip(p_ret_est, 0.0, 0.25))

        p_desa_raw, std_desa, n_desa = _weighted_ewm_rate(hist, "desaprobados", "matriculados")
        if n_desa == 0 or np.isnan(p_desa_raw):
            p_desa_est = prior["p_desa"]
            std_desa = 0.12
            metodo = f"prior_prefijo({pref})+docente"
        else:
            w_data = total_mat_hist / (total_mat_hist + M_PRIOR)
            p_desa_est = w_data * p_desa_raw + (1.0 - w_data) * prior["p_desa"]
            if np.isnan(std_desa):
                std_desa = 0.10
            if eq_codes_used:
                metodo = f"equivalencia({'+'.join(eq_codes_used)})+docente"
            else:
                metodo = (
                    f"ewm_paridad(n={n_desa})+docente"
                    if w_data >= 0.85
                    else f"bayes(w={w_data:.2f},n={n_desa})+docente"
                )

        p_desa_est = float(np.clip(p_desa_est, 0.0, 1.0 - p_ret_est))
        disp_row = sec_disp[sec_disp["codcur"] == cod]
        std_sec = float(disp_row["std_aprob_secciones"].iloc[0]) if not disp_row.empty and pd.notna(disp_row["std_aprob_secciones"].iloc[0]) else 0.0
        min_sec_ap = float(disp_row["min_aprob_seccion"].iloc[0]) if not disp_row.empty and pd.notna(disp_row["min_aprob_seccion"].iloc[0]) else np.nan
        max_sec_ap = float(disp_row["max_aprob_seccion"].iloc[0]) if not disp_row.empty and pd.notna(disp_row["max_aprob_seccion"].iloc[0]) else np.nan

        if not hist.empty:
            last_row = hist.iloc[-1]
            last_per = str(last_row["periodo"])
            last_pct_ap = float(last_row["pct_aprob"])
            last_pct_de = float(last_row["pct_desa"])
            lm = float(last_row["matriculados"]) or 1.0
            sh_i1 = float(last_row["mat_i1"]) / lm
            sh_i2 = float(last_row["mat_i2"]) / lm
            sh_i3 = float(last_row["mat_i3"]) / lm
            sh_i4 = float(last_row["mat_i4"]) / lm
        else:
            last_per = None
            last_pct_ap = last_pct_de = np.nan
            sh_i1 = sh_i2 = sh_i3 = sh_i4 = np.nan

        course_base_rows.append(
            {
                "periodo": "26-2",
                "codcur": cod,
                "nombre_curso": row["nombre_26_2"] or row["nombre_norm"],
                "prefijo": pref,
                "departamento": row["departamento"],
                "arquetipo_verano": row["arquetipo_verano"],
                "prereq_1": row["prereq_1"],
                "prereq_2": row["prereq_2"],
                "creditos": row.get("creditos"),
                "ciclo_i1": row.get("ciclo_i1"),
                "ciclo_i2": row.get("ciclo_i2"),
                "ciclo_i3": row.get("ciclo_i3"),
                "ciclo_i4": row.get("ciclo_i4"),
                "codcur_equivalente_antiguo": row.get("codcur_equivalente_antiguo"),
                "secciones_26_2": int(row["secciones_26_2"]),
                "vacantes_26_2": int(row["vacantes_26_2"]),
                "matriculados_26_2": mat_262,
                "ocupacion_26_2": float(row["ocupacion_26_2"]),
                "p_ret_base": p_ret_est,
                "p_desa_base": p_desa_est,
                "std_desa_ciclo": float(std_desa),
                "std_aprob_secciones": float(std_sec),
                "min_aprob_sec_hist": round(min_sec_ap, 4) if pd.notna(min_sec_ap) else None,
                "max_aprob_sec_hist": round(max_sec_ap, 4) if pd.notna(max_sec_ap) else None,
                "n_ciclos_hist": n_desa,
                "total_mat_hist": int(total_mat_hist),
                "ultimo_periodo_hist": last_per,
                "ultimo_pct_aprob": round(last_pct_ap, 4) if pd.notna(last_pct_ap) else None,
                "ultimo_pct_desa": round(last_pct_de, 4) if pd.notna(last_pct_de) else None,
                "share_i1_hist": round(sh_i1, 3) if pd.notna(sh_i1) else None,
                "share_i2_hist": round(sh_i2, 3) if pd.notna(sh_i2) else None,
                "share_i3_hist": round(sh_i3, 3) if pd.notna(sh_i3) else None,
                "share_i4_hist": round(sh_i4, 3) if pd.notna(sh_i4) else None,
                "metodo_modelo": metodo,
            }
        )

    df_base_cur = pd.DataFrame(course_base_rows)
    base_map = df_base_cur.set_index("codcur")

    # 4. Unir secciones 26-2 con carga docente 26-2 y puntuar efecto profesor
    cd_262 = carga_doc[carga_doc["periodo"] == "26-2"][
        ["codcur", "seccion", "docente_id", "docente_canonico", "dni", "es_placeholder", "es_codocencia"]
    ].copy()
    cd_262["tiene_carga"] = True

    sec_merged = v262_sec.merge(cd_262, on=["codcur", "seccion"], how="left")
    sec_merged["tiene_carga"] = sec_merged["tiene_carga"].fillna(False).astype(bool)
    sec_merged["es_placeholder"] = sec_merged["es_placeholder"].fillna(False).astype(bool)
    sec_scored = score_section_professors(sec_merged, perfil_doc, perfil_dc, perfil_cursos)
    # Predicción base Opción A para alimentar al corrector no lineal GBDT residual (Upgrade 2)
    sec_scored["p_desa_base_tmp"] = sec_scored["codcur"].map(base_map["p_desa_base"].to_dict()).fillna(0.15)
    sec_scored["p_ret_base_tmp"] = sec_scored["codcur"].map(base_map["p_ret_base"].to_dict()).fillna(0.03)
    p_int_vec = sec_scored["dificultad_curso_intrinseca"].fillna(sec_scored["p_desa_base_tmp"]).values
    sec_scored["pred_base"] = np.clip(
        p_int_vec + sec_scored["efecto_docente_aplicado"].values,
        0.0,
        1.0 - sec_scored["p_ret_base_tmp"].values,
    )
    sec_scored["ajuste_no_lineal_gbdt"] = predict_residual_gbdt(gbdt_resid, sec_scored, dim)

    # 5. Calcular estimación por sección CON y SIN efecto docente (+ ajuste no lineal GBDT)
    sec_rows = []
    for _, sr in sec_scored.iterrows():
        cod = sr["codcur"]
        m_s = int(sr["matriculados"])
        er = base_map.loc[cod]
        p_r = float(er["p_ret_base"])
        p_d_base = float(er["p_desa_base"])
        p_d_int = float(sr["dificultad_curso_intrinseca"]) if pd.notna(sr["dificultad_curso_intrinseca"]) else p_d_base
        std_s = float(er["std_aprob_secciones"])
        eff = float(sr["efecto_docente_aplicado"])
        adj_nl = float(sr["ajuste_no_lineal_gbdt"])
        estado_doc = str(sr["estado_docente"])

        # Sin docente (baseline curso)
        r_s = int(round(m_s * p_r))
        d_sin = int(round(m_s * p_d_base))
        if r_s + d_sin > m_s:
            d_sin = max(0, m_s - r_s)

        # Con docente + ajuste no lineal GBDT (Opción A + Upgrade 2)
        p_d_adj = float(np.clip(p_d_int + eff + adj_nl, 0.0, 1.0 - p_r))
        d_con = int(round(m_s * p_d_adj))
        if r_s + d_con > m_s:
            d_con = max(0, m_s - r_s)
        a_con = m_s - r_s - d_con

        # Incertidumbre menor cuando conocemos la historia del profesor en el curso
        vol_factor = 0.65 if estado_doc == "CON_HISTORIA_EN_CURSO" else (0.85 if estado_doc == "PRIMERA_VEZ_EN_CURSO" else 1.0)
        std_eff = max(0.03, std_s * vol_factor)

        sec_rows.append(
            {
                "periodo": "26-2",
                "codcur": cod,
                "nombre_curso": sr["nombre_curso"],
                "seccion": sr["seccion"],
                "vacantes": int(sr["vacantes"]),
                "matriculados": m_s,
                "dificultad_curso_intrinseca": round(p_d_int, 4),
                "categoria_curso_intrinseca": sr["categoria_curso_intrinseca"],
                "docente_id": sr["docente_id"],
                "docente_canonico": sr["docente_canonico"],
                "estado_docente": estado_doc,
                "categoria_docente_puro": sr["categoria_docente_puro"],
                "categoria_docente": sr["categoria_docente"],
                "indice_dificultad_docente": sr["indice_dificultad_docente"],
                "n_secciones_doc_en_curso": int(sr["n_secciones_doc_en_curso"]),
                "efecto_docente_aplicado": round(eff, 4),
                "ajuste_no_lineal_gbdt": round(adj_nl, 4),
                "est_retiros_p50": r_s,
                "est_desa_sin_docente": d_sin,
                "est_aprobados_p50": a_con,
                "est_desaprobados_p50": d_con,
                "delta_docente": d_con - d_sin,
                "est_pct_aprob": round(a_con / m_s, 4) if m_s > 0 else 0.0,
                "est_pct_desa": round(d_con / m_s, 4) if m_s > 0 else 0.0,
                "est_desa_p10": int(max(0, math.floor(m_s * max(0.0, p_d_adj - 1.28 * std_eff)))),
                "est_desa_p90": int(min(m_s - r_s, math.ceil(m_s * min(1.0, p_d_adj + 1.28 * std_eff)))),
            }
        )
    df_est_sec = pd.DataFrame(sec_rows).sort_values(["codcur", "seccion"]).reset_index(drop=True)

    # 6. Consolidar de vuelta a nivel curso (154 cursos) preservando exactitud contable
    sec_agg = (
        df_est_sec.groupby("codcur", as_index=False)
        .agg(
            est_retiros_p50=("est_retiros_p50", "sum"),
            est_aprobados_p50=("est_aprobados_p50", "sum"),
            est_desaprobados_p50=("est_desaprobados_p50", "sum"),
            est_desa_sin_docente_p50=("est_desa_sin_docente", "sum"),
            est_desa_p10_sum=("est_desa_p10", "sum"),
            est_desa_p90_sum=("est_desa_p90", "sum"),
            n_secc_docente_nuevo=("estado_docente", lambda s: int((s == "DOCENTE_NUEVO").sum())),
            n_secc_primera_vez=("estado_docente", lambda s: int((s == "PRIMERA_VEZ_EN_CURSO").sum())),
            n_secc_complicado=("categoria_docente", lambda s: int(s.str.contains("COMPLICADO", na=False).sum())),
            n_secc_accesible=("categoria_docente", lambda s: int(s.str.contains("ACCESIBLE", na=False).sum())),
        )
    )
    eff_pond = (
        df_est_sec.groupby("codcur")
        .apply(
            lambda g: float(np.average(g["efecto_docente_aplicado"], weights=g["matriculados"]))
            if g["matriculados"].sum() > 0
            else 0.0,
            include_groups=False,
        )
        .rename("efecto_docente_ponderado")
        .reset_index()
    )

    df_est = (
        df_base_cur.merge(sec_agg, on="codcur", how="left")
        .merge(eff_pond, on="codcur", how="left")
        .merge(
            perfil_cursos[["codcur", "dificultad_curso_intrinseca", "categoria_curso_intrinseca"]],
            on="codcur",
            how="left",
        )
    )
    df_est["delta_efecto_docente"] = df_est["est_desaprobados_p50"] - df_est["est_desa_sin_docente_p50"]
    df_est["est_pct_aprob"] = np.where(
        df_est["matriculados_26_2"] > 0,
        (df_est["est_aprobados_p50"] / df_est["matriculados_26_2"]).round(4),
        0.0,
    )
    df_est["est_pct_desa"] = np.where(
        df_est["matriculados_26_2"] > 0,
        (df_est["est_desaprobados_p50"] / df_est["matriculados_26_2"]).round(4),
        0.0,
    )
    df_est["est_pct_retiro"] = np.where(
        df_est["matriculados_26_2"] > 0,
        (df_est["est_retiros_p50"] / df_est["matriculados_26_2"]).round(4),
        0.0,
    )

    # Banda P10/P90 a nivel curso combinando varianza histórica + ruido binomial
    p10_list, p90_list, sig_list, perf_list = [], [], [], []
    for _, r in df_est.iterrows():
        m = int(r["matriculados_26_2"])
        p_d = float(r["est_pct_desa"])
        p_a = float(r["est_pct_aprob"])
        ret = int(r["est_retiros_p50"])
        std_c = float(r["std_desa_ciclo"])
        std_s = float(r["std_aprob_secciones"])
        if m > 0:
            se_b = math.sqrt(p_d * (1.0 - p_d) / m)
            sigma_p = math.sqrt((0.85 * std_c) ** 2 + se_b ** 2)
            p10 = int(max(0, math.floor(m * max(0.0, p_d - 1.2816 * sigma_p))))
            p90 = int(min(m - ret, math.ceil(m * min(1.0, p_d + 1.2816 * sigma_p))))
        else:
            sigma_p = 0.0
            p10 = p90 = 0
        p10_list.append(p10)
        p90_list.append(p90)
        sig_list.append(round(sigma_p, 4))
        perf_list.append(
            _classify_difficulty_profile(p_a, p_d, std_s, std_c, int(r["n_ciclos_hist"]))
        )

    df_est["est_desa_p10"] = p10_list
    df_est["est_desa_p90"] = p90_list
    df_est["est_aprob_p10"] = (df_est["matriculados_26_2"] - df_est["est_retiros_p50"] - df_est["est_desa_p90"]).clip(lower=0)
    df_est["est_aprob_p90"] = (df_est["matriculados_26_2"] - df_est["est_retiros_p50"] - df_est["est_desa_p10"]).clip(upper=df_est["matriculados_26_2"])
    df_est["sigma_tasa_desa"] = sig_list
    df_est["perfil_dificultad"] = perf_list
    df_est["efecto_docente_ponderado"] = df_est["efecto_docente_ponderado"].round(4)

    # Limpiar columnas internas antes de guardar
    df_est = df_est.drop(columns=["p_ret_base", "p_desa_base", "std_desa_ciclo", "est_desa_p10_sum", "est_desa_p90_sum"])
    df_est = df_est.sort_values("est_desaprobados_p50", ascending=False).reset_index(drop=True)

    # Orden ejecutivo en estimado por curso: identificación + matriculados + resultados finales primero, luego parámetros
    lead_cols_cur = [
        "periodo", "codcur", "nombre_curso", "matriculados_26_2",
        "est_desaprobados_p50", "est_pct_desa",
        "est_aprobados_p50", "est_pct_aprob",
        "est_retiros_p50", "est_pct_retiro",
        "est_desa_p10", "est_desa_p90", "est_aprob_p10", "est_aprob_p90",
        "perfil_dificultad", "categoria_curso_intrinseca", "dificultad_curso_intrinseca",
        "est_desa_sin_docente_p50", "delta_efecto_docente", "efecto_docente_ponderado",
    ]
    ordered_cols_cur = [c for c in lead_cols_cur if c in df_est.columns] + [
        c for c in df_est.columns if c not in lead_cols_cur
    ]
    df_est = df_est[ordered_cols_cur].copy()

    # Añadir perfil de dificultad a nivel sección y reordenar columnas con resultados al inicio
    perf_map = df_est.set_index("codcur")["perfil_dificultad"].to_dict()
    df_est_sec["perfil_dificultad"] = df_est_sec["codcur"].map(perf_map)
    lead_cols_sec = [
        "periodo", "codcur", "nombre_curso", "seccion", "vacantes", "matriculados",
        "est_desaprobados_p50", "est_pct_desa",
        "est_aprobados_p50", "est_pct_aprob",
        "est_retiros_p50",
        "est_desa_p10", "est_desa_p90",
        "perfil_dificultad",
        "docente_canonico", "categoria_docente_puro", "categoria_docente", "estado_docente",
        "efecto_docente_aplicado", "ajuste_no_lineal_gbdt", "est_desa_sin_docente", "delta_docente",
        "dificultad_curso_intrinseca", "categoria_curso_intrinseca",
    ]
    ordered_cols_sec = [c for c in lead_cols_sec if c in df_est_sec.columns] + [
        c for c in df_est_sec.columns if c not in lead_cols_sec
    ]
    df_est_sec = df_est_sec[ordered_cols_sec].copy()

    # 7. Tabla Gold `features_verano_26_3_base` lista para el censo 26-3
    aprob_262_map = df_est.set_index("codcur")["est_aprobados_p50"].to_dict()
    a261 = actas_cur[actas_cur["periodo"] == "26-1"].set_index("codcur")
    aprob_261_map = a261["aprobados"].to_dict()
    desa_261_map = a261["desaprobados"].to_dict()

    def _prereq_val(row: pd.Series, mapping: dict[str, int]) -> int:
        p1, p2 = row["prereq_1"], row["prereq_2"]
        if pd.isna(p1) or not p1:
            return 0
        v1 = int(mapping.get(str(p1), 0) or 0)
        if pd.isna(p2) or not p2 or str(p2) == str(p1):
            return v1
        v2 = int(mapping.get(str(p2), 0) or 0)
        return int(round(0.7 * min(v1, v2) + 0.3 * max(v1, v2)))

    f263 = df_est.copy()
    f263["est_aprob_prereq_26_2"] = f263.apply(lambda r: _prereq_val(r, aprob_262_map), axis=1)
    f263["aprob_prereq_26_1"] = f263.apply(lambda r: _prereq_val(r, aprob_261_map), axis=1)
    f263["desa_rezago_26_1"] = f263["codcur"].map(lambda c: int(desa_261_map.get(c, 0)))
    f263["stock_habilitados_est_26_3"] = np.maximum(
        f263["est_aprob_prereq_26_2"] + 0.55 * f263["aprob_prereq_26_1"] - 0.60 * f263["matriculados_26_2"],
        0.0,
    ).round(1)

    gold_prev = pd.read_parquet(config.DATA_DIR / "gold" / "base_cursos_26_3.parquet")
    keep_summer = [
        "codcur", "actas_24_3", "actas_25_3", "vacantes_25_3", "forms_25_3_total",
        "forms_25_3_desap", "forms_25_3_niv", "forms_25_3_adel", "votos_sondeo_sw_25_3",
    ]
    f263 = f263.merge(gold_prev[[c for c in keep_summer if c in gold_prev.columns]], on="codcur", how="left")
    f263["censo_26_3_total"] = np.nan
    f263["censo_26_3_desap"] = np.nan
    f263["censo_26_3_niv"] = np.nan
    f263["censo_26_3_adel"] = np.nan

    # 8. Guardar outputs
    df_est.to_parquet(OUT_DIR / "estimado_actas_2026_2.parquet", index=False)
    df_est.to_csv(OUT_DIR / "estimado_actas_2026_2.csv", index=False, encoding="utf-8-sig")
    df_est_sec.to_parquet(OUT_DIR / "estimado_actas_2026_2_seccion.parquet", index=False)
    df_est_sec.to_csv(OUT_DIR / "estimado_actas_2026_2_seccion.csv", index=False, encoding="utf-8-sig")
    save_table(f263, "features_verano_26_3_base", out_dir=config.DATA_DIR / "gold")

    _write_docentes_report(perfil_doc, perfil_cursos, df_est_sec, bt_doc)

    # 9. Reporte Markdown estimado 26-2
    tot_m = int(df_est["matriculados_26_2"].sum())
    tot_a = int(df_est["est_aprobados_p50"].sum())
    tot_d = int(df_est["est_desaprobados_p50"].sum())
    tot_d_sin = int(df_est["est_desa_sin_docente_p50"].sum())
    tot_r = int(df_est["est_retiros_p50"].sum())
    tot_d10 = int(df_est["est_desa_p10"].sum())
    tot_d90 = int(df_est["est_desa_p90"].sum())
    perf_cnt = df_est["perfil_dificultad"].value_counts().to_dict()

    top_desa = df_est.head(20)
    top_impact = df_est.reindex(df_est["delta_efecto_docente"].abs().sort_values(ascending=False).index).head(15)

    bp = bt_doc["baseline_pct_desa"]
    dp = bt_doc["con_docente_pct_desa"]

    lines = [
        "# Estimación de Actas Finales `2026-2` (Curso + Efecto Docente)",
        "",
        "> **Base:** `vacantes_2026-2_consolidado.md` (`24/09/2026`: **154 cursos / 377 secciones / 11,505 matrículas-curso / 1,854 alumnos únicos**).  ",
        "> **Efecto profesor:** Modelo híbrido **Two-Way Huber-IRLS + `β_j` equitativo por curso (Alt 4) + GBDT Residual** (`data/raw/cargas_horarias/` `24-1..26-2`) integrado sección por sección antes de consolidar a curso.  ",
        f"> **Validación `<=25-2 → 26-1`:** MAE `% desap` `{bp['mae']*100:.2f} pp` (solo curso) → **`{dp['mae']*100:.2f} pp`** (con docente) | R² `{bp['r2']:.4f}` → **`{dp['r2']:.4f}`**.",
        "",
        "## 1. Totales Proyectados `2026-2`",
        "",
        f"- **Matrículas-curso (`26-2`):** `{tot_m:,}`",
        f"- **Aprobados estimados (P50):** `{tot_a:,}` (`{tot_a/tot_m*100:.1f}%`)",
        f"- **Desaprobados sin docente (baseline):** `{tot_d_sin:,}` (`{tot_d_sin/tot_m*100:.1f}%`)",
        f"- **Desaprobados CON docente (P50):** `{tot_d:,}` (`{tot_d/tot_m*100:.1f}%`, Δ = `{tot_d - tot_d_sin:+d}`) — **banda P10–P90:** `[{tot_d10:,} – {tot_d90:,}]`",
        f"- **Retiros estimados (P50):** `{tot_r:,}` (`{tot_r/tot_m*100:.1f}%`)",
        f"- **Perfiles de dificultad:** `{perf_cnt}`",
        "",
        "## 2. Top 20 Cursos con Más Desaprobados Estimados (Con Efecto Docente)",
        "",
        "| Curso | Nombre | Arq | Mat | Ret | Aprob | Sin Doc | **Con Doc P50** | Δ Doc | P10–P90 | `% Desap` | Ef. Pond. |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in top_desa.iterrows():
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:45]} | `{r['arquetipo_verano'][:1]}` | "
            f"{int(r['matriculados_26_2'])} | {int(r['est_retiros_p50'])} | {int(r['est_aprobados_p50'])} | "
            f"{int(r['est_desa_sin_docente_p50'])} | **{int(r['est_desaprobados_p50'])}** | "
            f"{int(r['delta_efecto_docente']):+d} | {int(r['est_desa_p10'])}–{int(r['est_desa_p90'])} | "
            f"{r['est_pct_desa']*100:.1f}% | {r['efecto_docente_ponderado']*100:+.1f} pp |"
        )

    lines.extend([
        "",
        "## 3. Top 15 Cursos Más Impactados por el Efecto Docente en `26-2`",
        "",
        "| Curso | Nombre | Mat | Sin Doc | Con Doc | **Δ Doc** | Ef. Pond. | Secc Comp. | Secc Acc. | Secc Nuevos |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in top_impact.iterrows():
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:30]} | {int(r['matriculados_26_2'])} | "
            f"{int(r['est_desa_sin_docente_p50'])} | {int(r['est_desaprobados_p50'])} | "
            f"**{int(r['delta_efecto_docente']):+d}** | {r['efecto_docente_ponderado']*100:+.1f} pp | "
            f"{int(r['n_secc_complicado'])} | {int(r['n_secc_accesible'])} | {int(r['n_secc_docente_nuevo'])} |"
        )

    (OUT_DIR / "resumen_estimado_26_2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Consola resumen
    print("=== ESTIMACIÓN ACTAS 2026-2 (CON EFECTO DOCENTE) ===")
    print(f"Cursos: {len(df_est)} | Secciones: {len(df_est_sec)} | Matrículas: {tot_m:,}")
    print(f"Aprobados P50:          {tot_a:,} ({tot_a/tot_m*100:.1f}%)")
    print(f"Desaprobados sin doc.:  {tot_d_sin:,} ({tot_d_sin/tot_m*100:.1f}%)")
    print(f"Desaprobados CON doc.:  {tot_d:,} ({tot_d/tot_m*100:.1f}%)  [delta={tot_d - tot_d_sin:+d}, P10={tot_d10:,}, P90={tot_d90:,}]")
    print(f"Retiros P50:            {tot_r:,} ({tot_r/tot_m*100:.1f}%)")
    print(f"\nBacktest <=25-2 -> 26-1 (n={bt_doc['n_secciones_eval']} secc, con_hist={bt_doc['n_con_historia_en_curso']}):")
    print(f"  Baseline  %desa: MAE={bp['mae']*100:.2f}pp RMSE={bp['rmse']*100:.2f}pp R2={bp['r2']:.4f}")
    print(f"  Con Doc.  %desa: MAE={dp['mae']*100:.2f}pp RMSE={dp['rmse']*100:.2f}pp R2={dp['r2']:.4f}")
    print(f"  Baseline  #desap: MAE={bt_doc['baseline_conteo']['mae']:.2f} RMSE={bt_doc['baseline_conteo']['rmse']:.2f} R2={bt_doc['baseline_conteo']['r2']:.4f}")
    print(f"  Con Doc.  #desap: MAE={bt_doc['con_docente_conteo']['mae']:.2f} RMSE={bt_doc['con_docente_conteo']['rmse']:.2f} R2={bt_doc['con_docente_conteo']['r2']:.4f}")
    if bt_doc.get("con_hist_baseline_pct"):
        hb, hd = bt_doc["con_hist_baseline_pct"], bt_doc["con_hist_docente_pct"]
        print(f"  [Solo con historia en curso] %desa MAE={hb['mae']*100:.2f}pp -> {hd['mae']*100:.2f}pp | R2={hb['r2']:.4f} -> {hd['r2']:.4f}")


if __name__ == "__main__":
    main()
