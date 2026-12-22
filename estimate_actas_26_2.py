"""Estimación estadística individualizada por curso de actas 2026-2 (Aprobados, Desaprobados, Retiros).

Dado que aún no existen las actas finales de `2026-2`, este script modela cada uno de los
154 cursos (y 377 secciones únicas) de `REPORTE DE VACANTES 2026-2.md` usando:
  - Su propia serie histórica regular (`22-2` a `26-1`), excluyendo verano (`24-3`, `25-3`).
  - Tendencia reciente ponderada exponencialmente (`decay=0.72` por ciclo).
  - Estacionalidad par/impar (mayor peso a ciclos `-2` cuando existen >=2 observaciones).
  - Encogimiento Bayesiano Empírico (Beta-Binomial) hacia el prior de su prefijo/departamento
    solo cuando el curso tiene poca historia o pocos matriculados (ej. `IA001`, nuevos `SW*`).
  - Dispersión inter-sección histórica ("efecto docente") para clasificar perfiles y bandas `P10/P50/P90`.
  - Tasas de retiro estimadas únicamente desde ciclos CON columna de retiros (excluye `24-1`).

Además genera la tabla maestra lista para el primer modelamiento de demanda de Verano `26-3`:
  `data/gold/features_verano_26_3_base.parquet` (y `.csv`), lista para recibir el censo de intención `26-3`.

Uso:
    .venv\\Scripts\\python.exe estimate_actas_26_2.py
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config
from src.utils_normalize import save_table

OUT_DIR = config.BASE_DIR / "outputs" / "estimado_26_2"


def _weighted_ewm_rate(
    df_hist: pd.DataFrame,
    num_col: str,
    den_col: str,
    target_paridad: str = "-2",
    decay: float = 0.72,
    paridad_boost: float = 1.35,
) -> tuple[float, float, int]:
    """
    Calcula una tasa ponderada por recencia (EWM) y estacionalidad par/impar.
    Retorna: (tasa_estimada, std_entre_ciclos, n_ciclos_validos).
    """
    valid = df_hist[(df_hist[den_col] > 0) & df_hist[num_col].notna()].sort_values("periodo_ord")
    if valid.empty:
        return (np.nan, np.nan, 0)

    n = len(valid)
    recency_w = np.array([decay ** (n - 1 - i) for i in range(n)], dtype=float)
    season_w = np.where(valid["periodo"].str.endswith(target_paridad), paridad_boost, 1.0)
    # Ponderar también por raíz del tamaño de muestra para no dejar que 1 alumno domine
    size_w = np.sqrt(valid[den_col].astype(float).values)
    w = recency_w * season_w * size_w

    rates = (valid[num_col].astype(float).values / valid[den_col].astype(float).values).clip(0.0, 1.0)
    est = float(np.average(rates, weights=w))

    if n >= 2:
        var = float(np.average((rates - est) ** 2, weights=w))
        std = math.sqrt(max(var, 0.0))
    else:
        std = np.nan
    return (est, std, n)


def _classify_difficulty_profile(
    pct_aprob: float,
    pct_desa: float,
    std_sec: float,
    std_ciclo: float,
    n_ciclos: int,
) -> str:
    """Clasifica el perfil del curso según nivel de aprobación y volatilidad docente/ciclo."""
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cargar datos limpios
    dim = pd.read_parquet(config.SILVER_DIR / "dim_cursos.parquet")
    actas_cur = pd.read_parquet(config.SILVER_DIR / "fact_actas_curso.parquet")
    actas_sec = pd.read_parquet(config.SILVER_DIR / "fact_actas_seccion.parquet")
    vac = pd.read_parquet(config.SILVER_DIR / "fact_vacantes_seccion.parquet")

    # Solo ciclos regulares (22-2 .. 26-1) para estimar un ciclo regular (26-2)
    reg_cur = actas_cur[(~actas_cur["es_verano"]) & (actas_cur["periodo_ord"] <= 261)].copy()
    reg_sec = actas_sec[
        (~actas_sec["es_verano"]) & (~actas_sec["es_consolidado"]) & (actas_sec["periodo_ord"] <= 261)
    ].copy()
    reg_cur["prefijo"] = reg_cur["codcur"].str.extract(r"^([A-Z]+)")

    # 2. Priors por prefijo (departamento/área) y global para cursos nuevos o con poca muestra
    def _group_prior(df_g: pd.DataFrame) -> dict[str, float]:
        mat_sum = float(df_g["matriculados"].sum())
        ret_valid = df_g[df_g["retiros_total"].notna() & (df_g["periodo"] != "24-1")]
        ret_mat = float(ret_valid["matriculados"].sum())
        p_ret = float(ret_valid["retiros_total"].sum() / ret_mat) if ret_mat > 0 else 0.03
        p_desa = float(df_g["desaprobados"].sum() / mat_sum) if mat_sum > 0 else 0.15
        return {"p_ret": p_ret, "p_desa": p_desa}

    global_prior = _group_prior(reg_cur)
    prefix_priors = {p: _group_prior(grp) for p, grp in reg_cur.groupby("prefijo")}

    # 3. Universo de 26-2 (desde el reporte oficial consolidado 24/09/2026)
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
    v262_cur = v262_cur.merge(
        dim[["codcur", "nombre_norm", "prefijo", "departamento", "prereq_1", "prereq_2", "creditos", "arquetipo_verano"]],
        on="codcur",
        how="left",
    )
    v262_cur["prefijo"] = v262_cur["prefijo"].fillna(v262_cur["codcur"].str.extract(r"^([A-Z]+)")[0])
    v262_cur["arquetipo_verano"] = v262_cur["arquetipo_verano"].fillna("F_NULA_ESTRUCTURAL")

    # 4. Dispersión inter-sección histórica (secciones con >= 10 alumnos para evitar ruido de equivalencias)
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

    # 5. Modelado ÚNICO por curso
    course_rows = []
    # Peso de fuerza del prior (equivale a 40 alumnos ficticios del área)
    M_PRIOR = 40.0

    for _, row in v262_cur.iterrows():
        cod = row["codcur"]
        pref = str(row["prefijo"])
        mat_262 = int(row["matriculados_26_2"])
        prior = prefix_priors.get(pref, global_prior)

        hist = reg_cur[reg_cur["codcur"] == cod].sort_values("periodo_ord")
        hist_ret = hist[hist["retiros_total"].notna() & (hist["periodo"] != "24-1")]
        total_mat_hist = float(hist["matriculados"].sum()) if not hist.empty else 0.0

        # A. Tasa de retiro (solo ciclos con retiros separados != 24-1)
        p_ret_raw, std_ret, n_ret = _weighted_ewm_rate(hist_ret, "retiros_total", "matriculados")
        if n_ret == 0 or np.isnan(p_ret_raw):
            p_ret_est = prior["p_ret"]
        else:
            # Empirical Bayes shrinkage
            w_data = total_mat_hist / (total_mat_hist + M_PRIOR)
            p_ret_est = w_data * p_ret_raw + (1.0 - w_data) * prior["p_ret"]
        p_ret_est = float(np.clip(p_ret_est, 0.0, 0.25))

        # B. Tasa de desaprobación (sobre matriculados totales, y luego consistencia con retiros)
        p_desa_raw, std_desa, n_desa = _weighted_ewm_rate(hist, "desaprobados", "matriculados")
        if n_desa == 0 or np.isnan(p_desa_raw):
            p_desa_est = prior["p_desa"]
            std_desa = 0.12
            metodo = f"prior_prefijo({pref})"
        else:
            w_data = total_mat_hist / (total_mat_hist + M_PRIOR)
            p_desa_est = w_data * p_desa_raw + (1.0 - w_data) * prior["p_desa"]
            if np.isnan(std_desa):
                std_desa = 0.10
            metodo = (
                f"ewm_paridad_propio(n={n_desa})"
                if w_data >= 0.85
                else f"bayes_shrinkage(w={w_data:.2f},n={n_desa})"
            )

        # Garantizar suma <= 1.0 antes de derivar aprobados
        p_desa_est = float(np.clip(p_desa_est, 0.0, 1.0 - p_ret_est))
        # Si existe historia de NSP/sin nota (residual pequeño ~0.5%), se absorbe en aprob/no-desa
        p_aprob_est = float(np.clip(1.0 - p_ret_est - p_desa_est, 0.0, 1.0))

        # C. Conteos enteros reconciliados: aprob + desa + ret == matriculados_26_2
        est_ret = int(round(mat_262 * p_ret_est))
        est_desa = int(round(mat_262 * p_desa_est))
        if est_ret + est_desa > mat_262:
            est_desa = max(0, mat_262 - est_ret)
        est_aprob = mat_262 - est_ret - est_desa

        # D. Incertidumbre por curso (varianza histórica ciclo + ruido binomial)
        disp_row = sec_disp[sec_disp["codcur"] == cod]
        std_sec = float(disp_row["std_aprob_secciones"].iloc[0]) if not disp_row.empty and pd.notna(disp_row["std_aprob_secciones"].iloc[0]) else 0.0
        min_sec_ap = float(disp_row["min_aprob_seccion"].iloc[0]) if not disp_row.empty and pd.notna(disp_row["min_aprob_seccion"].iloc[0]) else np.nan
        max_sec_ap = float(disp_row["max_aprob_seccion"].iloc[0]) if not disp_row.empty and pd.notna(disp_row["max_aprob_seccion"].iloc[0]) else np.nan

        if mat_262 > 0:
            se_binom = math.sqrt(p_desa_est * (1.0 - p_desa_est) / mat_262)
            # Incertidumbre combinada (acotada para no exagerar en cursos que siempre aprueban)
            sigma_p = math.sqrt(std_desa ** 2 + se_binom ** 2)
            # Ajuste por volatilidad docente cuando hay pocas secciones
            n_sec = int(row["secciones_26_2"])
            if n_sec <= 2 and std_sec > 0:
                sigma_p = math.sqrt(sigma_p ** 2 + (0.35 * std_sec / math.sqrt(max(n_sec, 1))) ** 2)
            z = 1.2816  # P10 / P90
            desa_p10 = int(max(0, math.floor(mat_262 * max(0.0, p_desa_est - z * sigma_p))))
            desa_p90 = int(min(mat_262 - est_ret, math.ceil(mat_262 * min(1.0, p_desa_est + z * sigma_p))))
            aprob_p10 = int(max(0, mat_262 - est_ret - desa_p90))
            aprob_p90 = int(min(mat_262, mat_262 - est_ret - desa_p10))
        else:
            sigma_p = 0.0
            desa_p10 = desa_p90 = aprob_p10 = aprob_p90 = 0

        # E. Mix de especialidades desde el último ciclo regular disponible (26-1 o 25-2)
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

        perfil = _classify_difficulty_profile(p_aprob_est, p_desa_est, std_sec, std_desa, n_desa)

        course_rows.append(
            {
                "periodo": "26-2",
                "codcur": cod,
                "nombre_curso": row["nombre_26_2"] or row["nombre_norm"],
                "prefijo": pref,
                "departamento": row["departamento"],
                "arquetipo_verano": row["arquetipo_verano"],
                "prereq_1": row["prereq_1"],
                "prereq_2": row["prereq_2"],
                "secciones_26_2": int(row["secciones_26_2"]),
                "vacantes_26_2": int(row["vacantes_26_2"]),
                "matriculados_26_2": mat_262,
                "ocupacion_26_2": float(row["ocupacion_26_2"]),
                "est_retiros_p50": est_ret,
                "est_aprobados_p50": est_aprob,
                "est_desaprobados_p50": est_desa,
                "est_desa_p10": desa_p10,
                "est_desa_p90": desa_p90,
                "est_aprob_p10": aprob_p10,
                "est_aprob_p90": aprob_p90,
                "est_pct_aprob": round(p_aprob_est, 4),
                "est_pct_desa": round(p_desa_est, 4),
                "est_pct_retiro": round(p_ret_est, 4),
                "sigma_tasa_desa": round(sigma_p, 4),
                "std_aprob_secciones": round(std_sec, 4),
                "min_aprob_sec_hist": round(min_sec_ap, 4) if pd.notna(min_sec_ap) else None,
                "max_aprob_sec_hist": round(max_sec_ap, 4) if pd.notna(max_sec_ap) else None,
                "perfil_dificultad": perfil,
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

    df_est = pd.DataFrame(course_rows).sort_values("est_desaprobados_p50", ascending=False).reset_index(drop=True)

    # 6. Nivel sección (reparto proporcional + banda por varianza inter-sección)
    est_map = df_est.set_index("codcur")
    sec_rows = []
    for _, sr in v262_sec.iterrows():
        cod = sr["codcur"]
        m_s = int(sr["matriculados"])
        er = est_map.loc[cod]
        p_r = float(er["est_pct_retiro"])
        p_d = float(er["est_pct_desa"])
        std_s = float(er["std_aprob_secciones"]) if pd.notna(er["std_aprob_secciones"]) else 0.10
        r_s = int(round(m_s * p_r))
        d_s = int(round(m_s * p_d))
        if r_s + d_s > m_s:
            d_s = max(0, m_s - r_s)
        a_s = m_s - r_s - d_s
        sec_rows.append(
            {
                "periodo": "26-2",
                "codcur": cod,
                "nombre_curso": sr["nombre_curso"],
                "seccion": sr["seccion"],
                "vacantes": int(sr["vacantes"]),
                "matriculados": m_s,
                "est_retiros_p50": r_s,
                "est_aprobados_p50": a_s,
                "est_desaprobados_p50": d_s,
                "est_desa_p10": int(max(0, math.floor(m_s * max(0.0, p_d - 1.28 * std_s)))),
                "est_desa_p90": int(min(m_s - r_s, math.ceil(m_s * min(1.0, p_d + 1.28 * std_s)))),
                "perfil_dificultad": er["perfil_dificultad"],
            }
        )
    df_est_sec = pd.DataFrame(sec_rows).sort_values(["codcur", "seccion"]).reset_index(drop=True)

    # 7. Tabla gold `features_verano_26_3_base` lista para conectar el censo 26-3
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

    # Añadir historial de veranos 24-3 y 25-3 (actas + Forms 25-3)
    gold_prev = pd.read_parquet(config.DATA_DIR / "gold" / "base_cursos_26_3.parquet")
    keep_summer = [
        "codcur", "actas_24_3", "actas_25_3", "vacantes_25_3", "forms_25_3_total",
        "forms_25_3_desap", "forms_25_3_niv", "forms_25_3_adel", "votos_sondeo_sw_25_3",
    ]
    f263 = f263.merge(gold_prev[[c for c in keep_summer if c in gold_prev.columns]], on="codcur", how="left")
    # Columnas hook para cuando llegue el censo de intención 26-3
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

    # 9. Reporte Markdown resumen
    tot_m = int(df_est["matriculados_26_2"].sum())
    tot_a = int(df_est["est_aprobados_p50"].sum())
    tot_d = int(df_est["est_desaprobados_p50"].sum())
    tot_r = int(df_est["est_retiros_p50"].sum())
    tot_d10 = int(df_est["est_desa_p10"].sum())
    tot_d90 = int(df_est["est_desa_p90"].sum())

    perf_cnt = df_est["perfil_dificultad"].value_counts().to_dict()
    top_desa = df_est.head(20)
    top_var = df_est[df_est["n_ciclos_hist"] >= 3].sort_values("std_aprob_secciones", ascending=False).head(10)
    siempre_ap = df_est[df_est["perfil_dificultad"] == "SIEMPRE_APRUEBA"].sort_values("matriculados_26_2", ascending=False).head(12)

    lines = [
        "# Estimación de Actas Finales `2026-2` (Aprobados / Desaprobados / Retiros)",
        "",
        "> **Base utilizada:** `REPORTE DE VACANTES 2026-2.md` (corte `24/09/2026`, desduplicado: **154 cursos / 377 secciones / 11,505 matrículas-curso / 1,854 alumnos únicos**).  ",
        "> **Entrenamiento:** `22-2` a `26-1` (solo ciclos regulares; retiros sin `24-1`). Modelo **único por curso** (EWM + estacionalidad `-2` + *Empirical Bayes shrinkage*).",
        "",
        "## 1. Totales Proyectados `2026-2`",
        "",
        f"- **Matrículas-curso (`26-2`):** `{tot_m:,}`",
        f"- **Aprobados estimados (P50):** `{tot_a:,}` (`{tot_a/tot_m*100:.1f}%`)",
        f"- **Desaprobados estimados (P50):** `{tot_d:,}` (`{tot_d/tot_m*100:.1f}%`) — **banda P10–P90:** `[{tot_d10:,} – {tot_d90:,}]`",
        f"- **Retiros estimados (P50):** `{tot_r:,}` (`{tot_r/tot_m*100:.1f}%`)",
        f"- **Perfiles de dificultad:** `{perf_cnt}`",
        "",
        "## 2. Top 20 Cursos con Más Desaprobados Estimados (Principal Insumo para Verano `26-3`)",
        "",
        "| Curso | Nombre | Arq | Perfil | Mat `26-2` | Ret P50 | Aprob P50 | **Desap P50** | P10–P90 | `% Desap` | `σ` Secc |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in top_desa.iterrows():
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:34]} | `{r['arquetipo_verano'][:1]}` | `{r['perfil_dificultad']}` | "
            f"{int(r['matriculados_26_2'])} | {int(r['est_retiros_p50'])} | {int(r['est_aprobados_p50'])} | "
            f"**{int(r['est_desaprobados_p50'])}** | {int(r['est_desa_p10'])}–{int(r['est_desa_p90'])} | "
            f"{r['est_pct_desa']*100:.1f}% | {r['std_aprob_secciones']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 3. Top 10 Cursos con Mayor Variabilidad entre Secciones ('Efecto Docente')",
        "",
        "| Curso | Nombre | Mat `26-2` | `% Aprob Est` | Min–Max Secc Hist | `σ` Secc |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for _, r in top_var.iterrows():
        mn = f"{r['min_aprob_sec_hist']*100:.0f}%" if pd.notna(r["min_aprob_sec_hist"]) else "-"
        mx = f"{r['max_aprob_sec_hist']*100:.0f}%" if pd.notna(r["max_aprob_sec_hist"]) else "-"
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:34]} | {int(r['matriculados_26_2'])} | "
            f"{r['est_pct_aprob']*100:.1f}% | {mn}–{mx} | {r['std_aprob_secciones']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 4. Cursos que Casi Siempre Aprueban (`SIEMPRE_APRUEBA`)",
        "",
        "| Curso | Nombre | Mat `26-2` | `% Aprob Est` | Desap P50 | `σ` Secc |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for _, r in siempre_ap.iterrows():
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:34]} | {int(r['matriculados_26_2'])} | "
            f"{r['est_pct_aprob']*100:.1f}% | {int(r['est_desaprobados_p50'])} | {r['std_aprob_secciones']*100:.1f}% |"
        )

    (OUT_DIR / "resumen_estimado_26_2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== ESTIMACIÓN ACTAS 2026-2 COMPLETADA ===")
    print(f"Cursos: {len(df_est)} | Secciones: {len(df_est_sec)} | Matrículas: {tot_m:,}")
    print(f"Aprobados P50:    {tot_a:,} ({tot_a/tot_m*100:.1f}%)")
    print(f"Desaprobados P50: {tot_d:,} ({tot_d/tot_m*100:.1f}%)  [P10={tot_d10:,}, P90={tot_d90:,}]")
    print(f"Retiros P50:      {tot_r:,} ({tot_r/tot_m*100:.1f}%)")
    print(f"Perfiles: {perf_cnt}")
    print(f"\nArchivos generados:")
    print(f"  - {OUT_DIR / 'estimado_actas_2026_2.csv'}")
    print(f"  - {OUT_DIR / 'estimado_actas_2026_2_seccion.csv'}")
    print(f"  - {OUT_DIR / 'resumen_estimado_26_2.md'}")
    print(f"  - {config.DATA_DIR / 'gold' / 'csv' / 'features_verano_26_3_base.csv'}")


if __name__ == "__main__":
    main()
