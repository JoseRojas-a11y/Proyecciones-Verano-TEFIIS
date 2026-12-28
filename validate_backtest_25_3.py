"""Validación temporal (Backtest) para Verano 2025-3.

Contrasta la predicción del modelo contra lo que verdaderamente sucedió en `25-3`
(`Forms`, `Snapshot de matrícula` y `Actas finales`), generando:
  - `outputs/backtest_25_3/prediccion_verano_25_3.csv` (archivo final de predicción por curso)
  - `outputs/backtest_25_3/prediccion_verano_25_3.parquet`
  - `outputs/backtest_25_3/resumen_backtest_25_3.md`

Uso:
    .venv\\Scripts\\python.exe validate_backtest_25_3.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.models_verano import (
    build_pre_summer_features,
    predict_summer_blind,
    predict_with_survey,
)
from src.utils_normalize import allocate_int_by_shares

OUT_DIR = config.BASE_DIR / "outputs" / "backtest_25_3"


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(math.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(err)) / denom * 100.0) if denom > 0 else 0.0
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    within_5 = float(np.mean(np.abs(err) <= 5.0) * 100.0)
    within_10 = float(np.mean(np.abs(err) <= 10.0) * 100.0)
    return {
        "n": int(len(y_true)),
        "total_real": float(np.sum(y_true)),
        "total_pred": float(np.sum(y_pred)),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "bias": round(bias, 2),
        "wape_pct": round(wape, 2),
        "r2": round(r2, 4),
        "within_5_pct": round(within_5, 1),
        "within_10_pct": round(within_10, 1),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cargar tablas Silver limpias
    dim_cursos = pd.read_parquet(config.SILVER_DIR / "dim_cursos.parquet")
    df_actas_cur = pd.read_parquet(config.SILVER_DIR / "fact_actas_curso.parquet")
    df_actas_sec = pd.read_parquet(config.SILVER_DIR / "fact_actas_seccion.parquet")
    df_vac = pd.read_parquet(config.SILVER_DIR / "fact_vacantes_seccion.parquet")
    df_forms_25_3 = pd.read_parquet(config.SILVER_DIR / "fact_verano_solicitudes_25_3.parquet")
    df_mat_25_3 = pd.read_parquet(config.SILVER_DIR / "fact_verano_matriculados_25_3.parquet")

    # 2. Construir features ESTRICTAMENTE pre-verano (<= 25-2 + verano 24-3)
    feats_pre = build_pre_summer_features(
        dim_cursos=dim_cursos,
        df_actas_cur=df_actas_cur,
        df_actas_sec=df_actas_sec,
        df_vac=df_vac,
        base_period="25-2",
        prev_reg_period="25-1",
        prev_summer_periods=["24-3"],
    )

    # Mapa de vacantes reales 25-3 (solo para comparar modelo con oferta real y modo Forms)
    vac_25_3_map = (
        df_vac[df_vac["periodo"] == "25-3"]
        .groupby("codcur")["vacantes"]
        .sum()
        .astype(int)
        .to_dict()
    )

    # 3A. Escenario CIEGO (sin Forms 25-3, sin conocer vacantes 25-3)
    pred_blind_nocap = predict_summer_blind(
        feats_pre, cap_overrides=None, cap_default=40, min_alumnos_abrir=15
    )

    # 3B. Escenario CIEGO con capacidad ofertada real 25-3 (aisla error de demanda vs error de oferta)
    pred_blind_realcap = predict_summer_blind(
        feats_pre, cap_overrides=vac_25_3_map, cap_default=40, min_alumnos_abrir=15
    )

    # 3C. Escenario CON SONDEO/FORMS 25-3 (simula Fase 2 cuando llegue el sondeo 26-3)
    pred_full = predict_with_survey(pred_blind_nocap, df_forms_25_3, vac_25_3_map)
    pred_full["pred_matriculados_ciego_cap_real"] = pred_blind_realcap["pred_matriculados_cap"]

    # 4. Unir valores REALES de 25-3
    real_snap = (
        df_mat_25_3.groupby("codcur", as_index=False)
        .agg(real_snapshot_25_3=("codigo_uni", "count"))
    )
    real_actas = df_actas_cur[df_actas_cur["periodo"] == "25-3"][
        ["codcur", "n_secciones", "matriculados", "aprobados", "desaprobados", "pct_desa", "mat_i1", "mat_i2", "mat_i3", "mat_i4"]
    ].rename(
        columns={
            "n_secciones": "real_secciones_25_3",
            "matriculados": "real_actas_25_3",
            "aprobados": "real_aprob_25_3",
            "desaprobados": "real_desa_25_3",
            "pct_desa": "real_pct_desa_25_3",
            "mat_i1": "real_actas_i1",
            "mat_i2": "real_actas_i2",
            "mat_i3": "real_actas_i3",
            "mat_i4": "real_actas_i4",
        }
    )

    res = (
        pred_full.merge(real_snap, on="codcur", how="left")
        .merge(real_actas, on="codcur", how="left")
    )
    for col in [
        "real_snapshot_25_3", "real_secciones_25_3", "real_actas_25_3",
        "real_aprob_25_3", "real_desa_25_3",
        "real_actas_i1", "real_actas_i2", "real_actas_i3", "real_actas_i4",
    ]:
        res[col] = res[col].fillna(0).astype(int)

    # Desagregación por especialidad (I1..I3, I4=0 en 25-3):
    # - Escenario ciego: usa shares reales de 25-2 (sin fuga temporal)
    # - Escenario con Forms: usa conteos reales de Forms 25-3 por (codcur, especialidad)
    a252_sh = df_actas_cur[df_actas_cur["periodo"] == "25-2"].set_index("codcur")
    f_valid_253 = df_forms_25_3[df_forms_25_3["valido_curso"]].copy()
    f_esp_piv = f_valid_253.pivot_table(
        index="codcur", columns="especialidad", values="codigo_uni", aggfunc="count", fill_value=0
    )
    snap_esp_piv = df_mat_25_3.pivot_table(
        index="codcur", columns="especialidad", values="codigo_uni", aggfunc="count", fill_value=0
    )

    def _split_float_exact(total: float, shares: dict[str, float]) -> dict[str, float]:
        esps = config.ESPECIALIDADES
        clean = {e: max(0.0, float(shares.get(e, 0.0))) for e in esps}
        s = sum(clean.values())
        if total <= 0 or s <= 0:
            return {e: 0.0 for e in esps}
        vals = {e: round(total * clean[e] / s, 1) for e in esps}
        return vals

    for e in config.ESPECIALIDADES:
        el = e.lower()
        res[f"pred_ciego_{el}"] = 0.0
        res[f"pred_forms_{el}"] = 0.0
        res[f"forms_{el}"] = 0
        res[f"real_snap_{el}"] = 0

    esp_long_rows: list[dict[str, object]] = []
    for idx_r, rr in res.iterrows():
        c = str(rr["codcur"])
        # Shares de 25-2 (solo I1..I3 existen en 25-2/25-3)
        if c in a252_sh.index and float(a252_sh.loc[c, "matriculados"]) > 0:
            m252 = float(a252_sh.loc[c, "matriculados"])
            sh_252 = {
                "I1": float(a252_sh.loc[c, "mat_i1"]) / m252,
                "I2": float(a252_sh.loc[c, "mat_i2"]) / m252,
                "I3": float(a252_sh.loc[c, "mat_i3"]) / m252,
                "I4": 0.0,
            }
        else:
            sh_252 = {"I1": 0.45, "I2": 0.45, "I3": 0.10, "I4": 0.0}

        # Conteos Forms 25-3 por especialidad
        f_cnt = {
            e: int(f_esp_piv.loc[c, e]) if (c in f_esp_piv.index and e in f_esp_piv.columns) else 0
            for e in config.ESPECIALIDADES
        }
        snap_cnt = {
            e: int(snap_esp_piv.loc[c, e]) if (c in snap_esp_piv.index and e in snap_esp_piv.columns) else 0
            for e in config.ESPECIALIDADES
        }
        sh_forms = {e: float(f_cnt[e]) for e in config.ESPECIALIDADES} if sum(f_cnt.values()) > 0 else sh_252

        pc_split = _split_float_exact(float(rr["pred_matriculados_cap"]), sh_252)
        pf_split = _split_float_exact(float(rr["pred_matriculados_con_forms"]), sh_forms)

        for e in config.ESPECIALIDADES:
            el = e.lower()
            res.at[idx_r, f"pred_ciego_{el}"] = pc_split[e]
            res.at[idx_r, f"pred_forms_{el}"] = pf_split[e]
            res.at[idx_r, f"forms_{el}"] = f_cnt[e]
            res.at[idx_r, f"real_snap_{el}"] = snap_cnt[e]

            ra_e = int(rr[f"real_actas_{el}"])
            if ra_e > 0 or pc_split[e] > 0 or pf_split[e] > 0 or f_cnt[e] > 0:
                esp_long_rows.append(
                    {
                        "especialidad": e,
                        "codcur": c,
                        "nombre_norm": rr["nombre_norm"],
                        "arquetipo_verano": rr["arquetipo_verano"],
                        "abrio_real_25_3": bool(ra_e > 0 or rr["real_actas_25_3"] > 0),
                        "pred_forms_esp": pf_split[e],
                        "pred_ciego_esp": pc_split[e],
                        "forms_esp": f_cnt[e],
                        "real_snap_esp": snap_cnt[e],
                        "real_actas_esp": ra_e,
                        "err_forms_esp": round(pf_split[e] - ra_e, 1),
                        "err_ciego_esp": round(pc_split[e] - ra_e, 1),
                    }
                )

    df_bt_esp = (
        pd.DataFrame(esp_long_rows)
        .sort_values(["especialidad", "real_actas_esp", "codcur"], ascending=[True, False, True])
        .reset_index(drop=True)
    )

    res["abrio_real_25_3"] = res["real_actas_25_3"] > 0
    res["censurado_real_25_3"] = (res["vacantes_oferta_real"] > 0) & (
        res["real_actas_25_3"] >= res["vacantes_oferta_real"]
    )

    # Errores (Escenario Ciego vs Actas reales)
    res["err_ciego_vs_actas"] = (res["pred_matriculados_cap"] - res["real_actas_25_3"]).round(1)
    res["abs_err_ciego_vs_actas"] = res["err_ciego_vs_actas"].abs().round(1)
    res["err_demanda_vs_forms"] = (res["pred_demanda_bruta"] - res["forms_total"]).round(1)
    res["err_forms_vs_actas"] = (res["pred_matriculados_con_forms"] - res["real_actas_25_3"]).round(1)
    res["abs_err_forms_vs_actas"] = res["err_forms_vs_actas"].abs().round(1)
    res["err_ciego_capreal_vs_actas"] = (
        res["pred_matriculados_ciego_cap_real"] - res["real_actas_25_3"]
    ).round(1)

    # Ordenar: primero los que abrieron o tienen predicción > 0
    res = res.sort_values(
        ["abrio_real_25_3", "arquetipo_verano", "pred_demanda_bruta"],
        ascending=[False, True, False],
    ).reset_index(drop=True)

    # Columnas del archivo final de predicción: resultados finales y reales primero, luego parámetros
    final_cols = [
        "codcur", "nombre_norm", "arquetipo_verano", "mat_base",
        # Predicciones finales vs Reales 25-3
        "pred_matriculados_con_forms", "pred_matriculados_cap", "pred_demanda_bruta",
        "p10_matriculados", "p90_matriculados",
        "real_actas_25_3", "abrio_real_25_3", "forms_total",
        "pred_forms_i1", "pred_forms_i2", "pred_forms_i3", "pred_forms_i4",
        "real_actas_i1", "real_actas_i2", "real_actas_i3", "real_actas_i4",
        "pred_ciego_i1", "pred_ciego_i2", "pred_ciego_i3", "pred_ciego_i4",
        "forms_i1", "forms_i2", "forms_i3", "forms_i4",
        "err_forms_vs_actas", "abs_err_forms_vs_actas",
        "err_ciego_vs_actas", "abs_err_ciego_vs_actas",
        "pred_demanda_con_forms", "pred_matriculados_ciego_cap_real", "err_ciego_capreal_vs_actas",
        "err_demanda_vs_forms",
        # Detalle real 25-3
        "vacantes_oferta_real", "censurado_real_25_3", "real_secciones_25_3",
        "real_snapshot_25_3", "real_pct_desa_25_3",
        "forms_desap", "forms_niv", "forms_adel", "forms_reinc",
        # Parámetros y componentes del modelo
        "prob_apertura", "secciones_sugeridas", "cap_modelo", "motor_principal",
        "comp_desap", "comp_retiro", "comp_rezago", "comp_habilitados", "comp_saturacion",
        # Features pre-25-3 (<= 25-2)
        "desa_base", "ret_base", "desa_prev", "ocupacion_base",
        "pct_desa_base", "pct_desa_ewm", "std_desa_secc_base",
        "aprob_prereq_base", "stock_habilitados_est",
        "abrio_verano_prev", "actas_verano_prev_prom",
        "departamento", "prereq_1", "prereq_2",
    ]
    res_final = res[[c for c in final_cols if c in res.columns]].copy()

    csv_path = OUT_DIR / "prediccion_verano_25_3.csv"
    pq_path = OUT_DIR / "prediccion_verano_25_3.parquet"
    res_final.to_csv(csv_path, index=False, encoding="utf-8-sig")
    res_final.to_parquet(pq_path, index=False)
    df_bt_esp.to_csv(OUT_DIR / "prediccion_verano_25_3_especialidad.csv", index=False, encoding="utf-8-sig")
    df_bt_esp.to_parquet(OUT_DIR / "prediccion_verano_25_3_especialidad.parquet", index=False)

    # 5. Calcular métricas globales y por arquetipo
    abrieron = res_final[res_final["abrio_real_25_3"]].copy()
    hist_26 = res_final[
        res_final["abrio_real_25_3"] | res_final["abrio_verano_prev"]
    ].copy()

    m_all_blind = _metrics(res_final["real_actas_25_3"], res_final["pred_matriculados_cap"])
    m_all_forms = _metrics(res_final["real_actas_25_3"], res_final["pred_matriculados_con_forms"])
    m_20_blind = _metrics(abrieron["real_actas_25_3"], abrieron["pred_matriculados_cap"])
    m_20_capreal = _metrics(abrieron["real_actas_25_3"], abrieron["pred_matriculados_ciego_cap_real"])
    m_20_demanda_vs_forms = _metrics(abrieron["forms_total"], abrieron["pred_demanda_bruta"])
    m_20_forms = _metrics(abrieron["real_actas_25_3"], abrieron["pred_matriculados_con_forms"])
    m_26_blind = _metrics(hist_26["real_actas_25_3"], hist_26["pred_matriculados_cap"])

    # Métricas por arquetipo (sobre los 20 cursos que realmente abrieron)
    arq_rows = []
    for arq, grp in abrieron.groupby("arquetipo_verano"):
        mb = _metrics(grp["real_actas_25_3"], grp["pred_matriculados_cap"])
        md = _metrics(grp["forms_total"], grp["pred_demanda_bruta"])
        mf = _metrics(grp["real_actas_25_3"], grp["pred_matriculados_con_forms"])
        arq_rows.append(
            {
                "arquetipo": arq,
                "cursos": len(grp),
                "real_actas": int(mb["total_real"]),
                "pred_ciego_cap": round(mb["total_pred"], 1),
                "mae_ciego": mb["mae"],
                "wape_ciego": f"{mb['wape_pct']}%",
                "real_forms": int(md["total_real"]),
                "pred_demanda": round(md["total_pred"], 1),
                "mae_vs_forms": md["mae"],
                "mae_con_forms": mf["mae"],
                "wape_con_forms": f"{mf['wape_pct']}%",
            }
        )
    df_arq = pd.DataFrame(arq_rows)

    # Clasificación binaria apertura (prob >= 0.5 vs abrio_real)
    pred_open = res_final["prob_apertura"] >= 0.5
    true_open = res_final["abrio_real_25_3"]
    tp = int((pred_open & true_open).sum())
    fp = int((pred_open & ~true_open).sum())
    fn = int((~pred_open & true_open).sum())
    tn = int((~pred_open & ~true_open).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    # 6. Escribir reporte Markdown
    lines = [
        "# Validación Backtest — Verano 2025-3 (FIIS-UNI)",
        "",
        "Validación **libre de fuga temporal**: el modelo ciego usa únicamente datos `<= 25-2` y verano `24-3`.",
        f"Archivo final de predicción: `outputs/backtest_25_3/prediccion_verano_25_3.csv` ({len(res_final)} cursos evaluados).",
        "",
        "## 1. Métricas Globales de Precisión",
        "",
        "| Escenario | Subconjunto | Total Real | Total Pred | MAE | RMSE | Bias | WAPE | R² | ≤5 alu | ≤10 alu |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Ciego (`<=25-2`) vs Actas** | Todos ({m_all_blind['n']}) | {m_all_blind['total_real']:.0f} | {m_all_blind['total_pred']:.1f} | {m_all_blind['mae']} | {m_all_blind['rmse']} | {m_all_blind['bias']:+.2f} | {m_all_blind['wape_pct']}% | {m_all_blind['r2']} | {m_all_blind['within_5_pct']}% | {m_all_blind['within_10_pct']}% |",
        f"| **Ciego (`<=25-2`) vs Actas** | 20 abiertos | {m_20_blind['total_real']:.0f} | {m_20_blind['total_pred']:.1f} | {m_20_blind['mae']} | {m_20_blind['rmse']} | {m_20_blind['bias']:+.2f} | {m_20_blind['wape_pct']}% | {m_20_blind['r2']} | {m_20_blind['within_5_pct']}% | {m_20_blind['within_10_pct']}% |",
        f"| **Ciego + Cap Real `25-3`** | 20 abiertos | {m_20_capreal['total_real']:.0f} | {m_20_capreal['total_pred']:.1f} | {m_20_capreal['mae']} | {m_20_capreal['rmse']} | {m_20_capreal['bias']:+.2f} | {m_20_capreal['wape_pct']}% | {m_20_capreal['r2']} | {m_20_capreal['within_5_pct']}% | {m_20_capreal['within_10_pct']}% |",
        f"| **Demanda Bruta vs Forms** | 20 abiertos | {m_20_demanda_vs_forms['total_real']:.0f} | {m_20_demanda_vs_forms['total_pred']:.1f} | {m_20_demanda_vs_forms['mae']} | {m_20_demanda_vs_forms['rmse']} | {m_20_demanda_vs_forms['bias']:+.2f} | {m_20_demanda_vs_forms['wape_pct']}% | {m_20_demanda_vs_forms['r2']} | {m_20_demanda_vs_forms['within_5_pct']}% | {m_20_demanda_vs_forms['within_10_pct']}% |",
        f"| **Con Forms `25-3` vs Actas** | 20 abiertos | {m_20_forms['total_real']:.0f} | {m_20_forms['total_pred']:.1f} | {m_20_forms['mae']} | {m_20_forms['rmse']} | {m_20_forms['bias']:+.2f} | {m_20_forms['wape_pct']}% | {m_20_forms['r2']} | {m_20_forms['within_5_pct']}% | {m_20_forms['within_10_pct']}% |",
        f"| **Con Forms `25-3` vs Actas** | Todos ({m_all_forms['n']}) | {m_all_forms['total_real']:.0f} | {m_all_forms['total_pred']:.1f} | {m_all_forms['mae']} | {m_all_forms['rmse']} | {m_all_forms['bias']:+.2f} | {m_all_forms['wape_pct']}% | {m_all_forms['r2']} | {m_all_forms['within_5_pct']}% | {m_all_forms['within_10_pct']}% |",
        f"| **Ciego vs Actas** | 26 históricos | {m_26_blind['total_real']:.0f} | {m_26_blind['total_pred']:.1f} | {m_26_blind['mae']} | {m_26_blind['rmse']} | {m_26_blind['bias']:+.2f} | {m_26_blind['wape_pct']}% | {m_26_blind['r2']} | {m_26_blind['within_5_pct']}% | {m_26_blind['within_10_pct']}% |",
        "",
        f"- **Clasificación de apertura (`prob_apertura >= 0.5`):** `TP={tp}`, `FP={fp}`, `FN={fn}`, `TN={tn}` → **Precision={prec:.2f}**, **Recall={rec:.2f}**, **F1={f1:.2f}**.",
        "",
        "## 2. Desempeño por Arquetipo (20 cursos abiertos en `25-3`)",
        "",
        "| Arquetipo | Cursos | Actas Real | Pred Ciego | MAE Ciego | WAPE Ciego | Forms Real | Pred Demanda | MAE vs Forms | MAE con Forms | WAPE con Forms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_arq.iterrows():
        lines.append(
            f"| `{r['arquetipo']}` | {r['cursos']} | {r['real_actas']} | {r['pred_ciego_cap']} | "
            f"{r['mae_ciego']} | {r['wape_ciego']} | {r['real_forms']} | {r['pred_demanda']} | "
            f"{r['mae_vs_forms']} | {r['mae_con_forms']} | {r['wape_con_forms']} |"
        )

    lines.extend(
        [
            "",
            "## 2b. Desempeño por Especialidad (`I1..I3`; `I4 = 0` en `25-3`)",
            "",
            "| Especialidad | Actas Real | Pred Ciego | MAE Ciego | WAPE Ciego | Pred c/Forms | MAE c/Forms | WAPE c/Forms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for e in config.ESPECIALIDADES:
        el = e.lower()
        mb_e = _metrics(abrieron[f"real_actas_{el}"], abrieron[f"pred_ciego_{el}"])
        mf_e = _metrics(abrieron[f"real_actas_{el}"], abrieron[f"pred_forms_{el}"])
        lines.append(
            f"| **`{e}`** | {int(mb_e['total_real'])} | {mb_e['total_pred']:.1f} | {mb_e['mae']} | "
            f"{mb_e['wape_pct']}% | {mf_e['total_pred']:.1f} | {mf_e['mae']} | {mf_e['wape_pct']}% |"
        )
    lines.append(
        f"| **GLOBAL** | **{int(m_20_blind['total_real'])}** | **{m_20_blind['total_pred']:.1f}** | {m_20_blind['mae']} | "
        f"{m_20_blind['wape_pct']}% | **{m_20_forms['total_pred']:.1f}** | {m_20_forms['mae']} | {m_20_forms['wape_pct']}% |"
    )

    lines.extend(
        [
            "",
            "## 3. Contraste Curso por Curso (20 cursos abiertos + 6 intermitentes de `24-3`)",
            "",
            "| Curso | Arq | D25-2 | R25-2 | StockHab | Pred Demanda | Forms Real | Err Dem | Pred Ciego Cap | Pred c/Forms | Actas Real | Err Ciego | Err c/Forms | Cens. |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for _, r in hist_26.iterrows():
        cen = "🔴" if r["censurado_real_25_3"] else "🟢"
        lines.append(
            f"| `{r['codcur']}` | `{r['arquetipo_verano'][:1]}` | {int(r['desa_base'])} | {int(r['ret_base'])} | "
            f"{r['stock_habilitados_est']:.0f} | {r['pred_demanda_bruta']:.1f} | {int(r['forms_total'])} | "
            f"{r['err_demanda_vs_forms']:+.1f} | {r['pred_matriculados_cap']:.1f} | {r['pred_matriculados_con_forms']:.1f} | "
            f"{int(r['real_actas_25_3'])} | {r['err_ciego_vs_actas']:+.1f} | {r['err_forms_vs_actas']:+.1f} | {cen} |"
        )

    (OUT_DIR / "resumen_backtest_25_3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Consola resumen
    print("=== BACKTEST VERANO 2025-3 COMPLETADO ===")
    print(f"Archivo final: {csv_path}")
    print(f"Reporte MD:    {OUT_DIR / 'resumen_backtest_25_3.md'}")
    print(f"\n[CIEGO <=25-2 | 20 abiertos] Total Real={m_20_blind['total_real']:.0f} vs Pred={m_20_blind['total_pred']:.1f} | MAE={m_20_blind['mae']} | WAPE={m_20_blind['wape_pct']}% | R2={m_20_blind['r2']}")
    print(f"[DEMANDA BRUTA vs FORMS]     Total Real={m_20_demanda_vs_forms['total_real']:.0f} vs Pred={m_20_demanda_vs_forms['total_pred']:.1f} | MAE={m_20_demanda_vs_forms['mae']} | WAPE={m_20_demanda_vs_forms['wape_pct']}% | R2={m_20_demanda_vs_forms['r2']}")
    print(f"[CON FORMS 25-3 | 20 abiert] Total Real={m_20_forms['total_real']:.0f} vs Pred={m_20_forms['total_pred']:.1f} | MAE={m_20_forms['mae']} | WAPE={m_20_forms['wape_pct']}% | R2={m_20_forms['r2']}")
    print(f"[APERTURA]                   TP={tp} FP={fp} FN={fn} TN={tn} | Prec={prec:.2f} Rec={rec:.2f} F1={f1:.2f}")
    print("\nDesempeño por arquetipo:")
    print(df_arq.to_string(index=False))


if __name__ == "__main__":
    main()
