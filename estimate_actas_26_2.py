"""Estimación estadística desde fuentes por **carrera (`I1..I4`) × sección × docente**
con selección automática del mejor modelo de regresión (lineal o no lineal) por curso.

Salidas principales:
- `outputs/docentes/perfil_docentes.csv` (.parquet)
- `outputs/docentes/perfil_docentes_curso.csv` (.parquet)
- `outputs/docentes/perfil_cursos_dificultad.csv` (.parquet)
- `outputs/docentes/perfil_especialidad_curso.csv` (.parquet)
- `outputs/docentes/resumen_docentes.md`
- `outputs/estimado_26_2/estimado_actas_2026_2.csv` (.parquet)
- `outputs/estimado_26_2/estimado_actas_2026_2_especialidad.csv` (.parquet)
- `outputs/estimado_26_2/estimado_actas_2026_2_seccion.csv` (.parquet)
- `outputs/estimado_26_2/estimado_actas_2026_2_seccion_especialidad.csv` (.parquet)
- `outputs/estimado_26_2/estimado_actas_2026_2.xlsx` (4 hojas ejecutivas formateadas)
- `outputs/estimado_26_2/resumen_estimado_26_2.md`
- `data/gold/features_verano_26_3_base.parquet` (+ csv/)

Uso:
    .venv\\Scripts\\python.exe estimate_actas_26_2.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

import config
from src.model_cursos_esp import (
    align_doc_actas_esp,
    backtest_career_section_26_1,
    build_real_section_specialty_counts_26_2,
    infer_section_specialty_shares,
    predict_esp_sections,
    prepare_curriculum_aligned_history,
    select_and_fit_course_models,
)
from src.model_docentes import backtest_professor_effect_26_1
from src.utils_normalize import save_table

OUT_DIR = config.BASE_DIR / "outputs" / "estimado_26_2"
DOC_OUT_DIR = config.DOCENTES_OUT_DIR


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
    perfil_ec: pd.DataFrame,
    df_est_sec: pd.DataFrame,
    bt: dict[str, object],
) -> None:
    DOC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat_counts = perfil_doc["categoria_docente"].value_counts().to_dict()
    est_262_counts = df_est_sec["estado_docente"].value_counts().to_dict()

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
        "> **Metodología:** Modelo híbrido **Two-Way Huber-IRLS Ridge (`α_c` por alumnos) + `β_j` equitativo por curso (Alt 4) + GBDT Residual consciente de carrera** + diferencial intra-sección `δ_{e,c}` Empirical Bayes.",
        f"> Parámetros: `λ_curso={config.DOCENTE_TWOWAY_LAM_CURSO}`, `λ_docente={config.DOCENTE_TWOWAY_LAM_DOCENTE}`, `λ_periodo={config.DOCENTE_TWOWAY_LAM_PERIODO}`, `λ_interacción={config.DOCENTE_TWOWAY_LAM_INTERACCION}`, `huber_delta={config.DOCENTE_TWOWAY_HUBER_DELTA}`, `δ_global_lam={config.ESP_DELTA_LAM_GLOBAL}`, `δ_curso_lam={config.ESP_DELTA_LAM_CURSO}`, `decay={config.DOCENTE_DECAY_RECENCIA}`, bonus nuevo `={config.DOCENTE_BONUS_NUEVO:+.3f}`, 1ra vez `={config.DOCENTE_BONUS_PRIMERA_VEZ_CURSO:+.3f}`.",
        "",
        "## 1. Resumen de Clasificación",
        "",
        f"- **Docentes históricos perfilados:** `{len(perfil_doc)}`",
        f"- **Pares `(especialidad, curso)` con diferencial intra-sección estimado:** `{len(perfil_ec)}`",
        f"- **Distribución por categoría global:** `{cat_counts}`",
        f"- **Cobertura en `26-2` (`{len(df_est_sec)}` secciones):** `{est_262_counts}`",
        "",
        "## 2. Validación Temporal Docente (`<= 25-2` → `26-1`, nivel sección)",
        "",
        f"Evaluado sobre **`{bt['n_secciones_eval']}` secciones** de `26-1` (`con_historia_en_curso={bt['n_con_historia_en_curso']}`, `primera_vez={bt['n_primera_vez']}`, `nuevos={bt['n_nuevos']}`).",
        "",
        "| Modelo | MAE `% desa` | RMSE `% desa` | R² `% desa` | MAE `# desap` | RMSE `# desap` | R² `# desap` |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Baseline (solo curso) | {bp['mae']*100:.2f} pp | {bp['rmse']*100:.2f} pp | {bp['r2']:.4f} | {bc['mae']:.2f} | {bc['rmse']:.2f} | {bc['r2']:.4f} |",
        f"| Two-Way Huber + β_j equitativo (Alt 4 lineal) | {lp.get('mae', dp['mae'])*100:.2f} pp | {lp.get('rmse', dp['rmse'])*100:.2f} pp | {lp.get('r2', dp['r2']):.4f} | {lc.get('mae', dc['mae']):.2f} | {lc.get('rmse', dc['rmse']):.2f} | {lc.get('r2', dc['r2']):.4f} |",
        f"| **Alt 4 + GBDT Residual** | **{dp['mae']*100:.2f} pp** | **{dp['rmse']*100:.2f} pp** | **{dp['r2']:.4f}** | **{dc['mae']:.2f}** | **{dc['rmse']:.2f}** | **{dc['r2']:.4f}** |",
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


def _export_excel_workbook(
    path: Path,
    sheets: dict[str, pd.DataFrame],
) -> None:
    """Exporta libro Excel ejecutivo formateado (encabezados, formatos `%`/enteros, auto-ancho)."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for sheet_name, df in sheets.items():
        ws = wb.create_sheet(title=sheet_name[:31])
        cols = list(df.columns)
        # Encabezados
        for ci, col in enumerate(cols, 1):
            cell = ws.cell(row=1, column=ci, value=col)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_align
        ws.row_dimensions[1].height = 28

        # Datos
        for ri, row in enumerate(df.itertuples(index=False, name=None), 2):
            for ci, val in enumerate(row, 1):
                if isinstance(val, (np.integer,)):
                    val = int(val)
                elif isinstance(val, (np.floating,)):
                    val = None if np.isnan(val) else float(val)
                elif pd.isna(val):
                    val = None
                cell = ws.cell(row=ri, column=ci, value=val)
                col_l = cols[ci - 1].lower()
                if val is not None and isinstance(val, (int, float)):
                    if "pct_" in col_l or "share_" in col_l or "ocupacion" in col_l or "dificultad_curso_intrinseca" in col_l or "efecto_docente" in col_l or "delta_carrera" in col_l or "cv_mae" in col_l:
                        cell.number_format = "0.0%"
                    elif col_l in {"brecha_vs_global_pp"}:
                        cell.number_format = "+0.0;-0.0;0.0"
                    elif isinstance(val, int):
                        cell.number_format = "#,##0"
                    elif "std_" in col_l or "slope_" in col_l or "ajuste_no_lineal" in col_l:
                        cell.number_format = "0.000"

        # Auto-ancho razonable + freeze panes + autofilter
        ws.freeze_panes = "D2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{len(df) + 1}"
        for ci, col in enumerate(cols, 1):
            sample_vals = [str(col)] + [
                str(v) for v in df[col].dropna().head(40).tolist()
            ]
            width = min(max(max(len(s) for s in sample_vals) + 2, 10), 42)
            ws.column_dimensions[get_column_letter(ci)].width = width

    wb.save(str(path))


def _career_label(esps_present: list[str]) -> str:
    esps = sorted(set(esps_present))
    if len(esps) >= 2:
        return "GENERAL"
    return esps[0] if esps else "SIN_ASIGNAR"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOC_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cargar tablas Silver limpias
    dim = pd.read_parquet(config.SILVER_DIR / "dim_cursos.parquet")
    df_planes = (
        pd.read_parquet(config.SILVER_DIR / "dim_planes_estudio.parquet")
        if (config.SILVER_DIR / "dim_planes_estudio.parquet").exists()
        else pd.DataFrame()
    )
    df_res_esp = (
        pd.read_parquet(config.SILVER_DIR / "dim_resumen_especialidad.parquet")
        if (config.SILVER_DIR / "dim_resumen_especialidad.parquet").exists()
        else pd.DataFrame()
    )
    df_equiv = (
        pd.read_parquet(config.SILVER_DIR / "dim_equivalencias.parquet")
        if (config.SILVER_DIR / "dim_equivalencias.parquet").exists()
        else pd.DataFrame()
    )
    actas_cur = pd.read_parquet(config.SILVER_DIR / "fact_actas_curso.parquet")
    actas_sec = pd.read_parquet(config.SILVER_DIR / "fact_actas_seccion.parquet")
    vac = pd.read_parquet(config.SILVER_DIR / "fact_vacantes_seccion.parquet")
    carga_doc = pd.read_parquet(config.SILVER_DIR / "fact_carga_docentes.parquet")
    doc_actas_sec = pd.read_parquet(config.SILVER_DIR / "fact_docente_seccion_actas.parquet")
    doc_actas_esp_raw = pd.read_parquet(config.SILVER_DIR / "fact_docente_seccion_esp_actas.parquet")
    mat_pdf_path = config.SILVER_DIR / "fact_matricula_26_2_seccion_esp.parquet"
    df_mat_pdf_26_2 = pd.read_parquet(mat_pdf_path) if mat_pdf_path.exists() else pd.DataFrame()
    mat_res_pdf_path = config.SILVER_DIR / "dim_matricula_26_2_resumen_esp.parquet"
    df_mat_res_pdf_26_2 = pd.read_parquet(mat_res_pdf_path) if mat_res_pdf_path.exists() else pd.DataFrame()

    # 2. Alinear historial curricular (CND-001, CND-002, CND-003, equivalencias)
    hist_esp_full, equiv_map = prepare_curriculum_aligned_history(
        actas_sec, dim_equiv=df_equiv, max_periodo_ord=261
    )
    doc_actas_esp = align_doc_actas_esp(doc_actas_esp_raw, max_periodo_ord=261)

    v262_sec = vac[vac["periodo"] == "26-2"].copy()
    target_courses = sorted(v262_sec["codcur"].unique().tolist())

    # 3. Seleccionar y entrenar modelo individualizado por curso + efecto docente + δ_{e,c} + GBDT esp
    model_cache: dict[str, object] = {}
    print("[1/4] Entrenando modelos por curso (CV temporal estricta)...", flush=True)
    df_sel, artifacts = select_and_fit_course_models(
        target_courses=target_courses,
        hist_esp_full=hist_esp_full,
        doc_actas_sec=doc_actas_sec,
        doc_actas_esp=doc_actas_esp,
        dim_cursos=dim,
        equiv_map=equiv_map,
        max_periodo_ord=261,
        n_cv_folds=3,
        cache=model_cache,
    )
    perfil_doc = artifacts["perfil_doc"]
    perfil_dc = artifacts["perfil_dc"]
    perfil_cursos = artifacts["perfil_cursos"]
    perfil_ec = artifacts["perfil_ec"]

    # Validación temporal estricta (<= 25-2 -> 26-1)
    print("[2/4] Ejecutando backtest temporal <= 25-2 -> 26-1...", flush=True)
    bt_doc = backtest_professor_effect_26_1(doc_actas_sec, dim_cursos=dim)
    bt_esp = backtest_career_section_26_1(
        hist_esp_full=hist_esp_full,
        doc_actas_sec=doc_actas_sec,
        doc_actas_esp=doc_actas_esp,
        dim_cursos=dim,
        equiv_map=equiv_map,
        cache=model_cache,
    )
    print("[3/4] Generando predicciones 26-2 y reconciliando niveles...", flush=True)

    # Guardar perfiles docentes y carrera×curso
    perfil_doc.to_parquet(DOC_OUT_DIR / "perfil_docentes.parquet", index=False)
    perfil_doc.to_csv(DOC_OUT_DIR / "perfil_docentes.csv", index=False, encoding="utf-8-sig")
    perfil_dc.to_parquet(DOC_OUT_DIR / "perfil_docentes_curso.parquet", index=False)
    perfil_dc.to_csv(DOC_OUT_DIR / "perfil_docentes_curso.csv", index=False, encoding="utf-8-sig")
    perfil_cursos.to_parquet(DOC_OUT_DIR / "perfil_cursos_dificultad.parquet", index=False)
    perfil_cursos.to_csv(DOC_OUT_DIR / "perfil_cursos_dificultad.csv", index=False, encoding="utf-8-sig")
    perfil_ec.to_parquet(DOC_OUT_DIR / "perfil_especialidad_curso.parquet", index=False)
    perfil_ec.to_csv(DOC_OUT_DIR / "perfil_especialidad_curso.csv", index=False, encoding="utf-8-sig")

    # 4. Asignar especialidades (I1..I4) a cada sección de 26-2: PRIORIZAR PDF oficial real 2026-II
    esp_262_pop = (
        df_mat_res_pdf_26_2.set_index("especialidad")["alumnos_unicos_pdf"].to_dict()
        if not df_mat_res_pdf_26_2.empty
        else (
            df_res_esp[df_res_esp["periodo"] == "26-2"]
            .set_index("especialidad")["total_alumnos_unicos"]
            .to_dict()
            if not df_res_esp.empty
            else {}
        )
    )
    pop_weights = {
        e: float(esp_262_pop.get(e, default_w))
        for e, default_w in [("I1", 812.0), ("I2", 899.0), ("I3", 242.0), ("I4", 55.0)]
    }

    if not df_mat_pdf_26_2.empty:
        print("  -> Usando matrícula REAL por carrera del Informe Oficial de Postmatrícula 2026-II (PDF).", flush=True)
        df_sec_esp_alloc = build_real_section_specialty_counts_26_2(
            v_target_sec=v262_sec,
            df_mat_pdf_esp_sec=df_mat_pdf_26_2,
            dim_planes=df_planes,
            pop_weights=pop_weights,
            target_periodo="26-2",
            max_ciclo_by_esp={"I4": 2},
        )
        fuente_mat_carrera = (
            "Informe Oficial de Postmatrícula `2026-II` (`07/09/2026`, `2,008` alumnos) "
            "conciliado con `vacantes_2026-2_consolidado.md` (`24/09/2026`, `11,505` matrículas)"
        )
    else:
        print("  -> [AVISO] PDF 2026-II no encontrado; usando inferencia histórica por sección.", flush=True)
        i4_261_cohort = float(esp_262_pop.get("I4", 26.0))
        df_sec_esp_alloc = infer_section_specialty_shares(
            v_target_sec=v262_sec,
            actas_sec_aligned=hist_esp_full,
            dim_planes=df_planes,
            dim_cursos=dim,
            pop_weights=pop_weights,
            target_periodo="26-2",
            max_periodo_ord=261,
            i4_cohort=i4_261_cohort,
            max_ciclo_by_esp={"I4": 2},
        )
        df_sec_esp_alloc["matriculados_pdf_07sep"] = np.nan
        fuente_mat_carrera = "Inferencia histórica por letra de sección (`24-1..26-1`)"

    # 5. Unir carga docente 26-2 y predecir cada fila (codcur, seccion, especialidad)
    cd_262 = carga_doc[carga_doc["periodo"] == "26-2"][
        ["codcur", "seccion", "docente_id", "docente_canonico", "dni", "es_placeholder", "es_codocencia"]
    ].copy()
    cd_262["tiene_carga"] = True

    esp_sec_in = df_sec_esp_alloc.merge(cd_262, on=["codcur", "seccion"], how="left")
    esp_sec_in["tiene_carga"] = esp_sec_in["tiene_carga"].fillna(False).astype(bool)
    esp_sec_in["es_placeholder"] = esp_sec_in["es_placeholder"].fillna(False).astype(bool)

    df_est_sec_esp = predict_esp_sections(esp_sec_in, artifacts, dim, target_periodo="26-2")

    # Añadir metadata de curso (departamento, ciclo_esp, arquetipo)
    dim_meta_cols = [
        c for c in [
            "codcur", "nombre_norm", "prefijo", "departamento",
            "prereq_1", "prereq_2", "creditos", "arquetipo_verano",
            "ciclo_i1", "ciclo_i2", "ciclo_i3", "ciclo_i4", "codcur_equivalente_antiguo",
        ]
        if c in dim.columns
    ]
    dim_meta = dim[dim_meta_cols].set_index("codcur")

    df_est_sec_esp["departamento"] = df_est_sec_esp["codcur"].map(
        dim_meta["departamento"].to_dict() if "departamento" in dim_meta.columns else {}
    )
    df_est_sec_esp["ciclo_esp"] = [
        int(dim_meta.loc[c, f"ciclo_{e.lower()}"])
        if (c in dim_meta.index and f"ciclo_{e.lower()}" in dim_meta.columns and pd.notna(dim_meta.loc[c, f"ciclo_{e.lower()}"]))
        else None
        for c, e in zip(df_est_sec_esp["codcur"], df_est_sec_esp["especialidad"])
    ]
    df_est_sec_esp = df_est_sec_esp.rename(columns={"matriculados": "matriculados_est"})

    # 6. Construir Nivel 2: Sección agregada desde Sección × Especialidad (0 error contable)
    sel_map_df = df_sel.set_index("codcur")
    sec_grp_rows: list[dict[str, object]] = []
    for (cod, sec), grp in df_est_sec_esp.groupby(["codcur", "seccion"]):
        esps_p = sorted(grp["especialidad"].unique().tolist())
        m_s = int(grp["matriculados_est"].sum())
        a_s = int(grp["est_aprobados_p50"].sum())
        d_s = int(grp["est_desaprobados_p50"].sum())
        r_s = int(grp["est_retiros_p50"].sum())
        d_sin = int(grp["est_desa_sin_docente"].sum())
        p_d_adj = (d_s / m_s) if m_s > 0 else 0.0
        first = grp.iloc[0]
        estado_doc = str(first["estado_docente"])
        std_s = float(sel_map_df.loc[cod, "std_sec_intra"]) if cod in sel_map_df.index else 0.08
        vol_f = 0.65 if estado_doc == "CON_HISTORIA_EN_CURSO" else (0.85 if estado_doc == "PRIMERA_VEZ_EN_CURSO" else 1.0)
        std_eff = max(0.03, std_s * vol_f)
        by_e = grp.set_index("especialidad")
        row_s: dict[str, object] = {
            "periodo": "26-2",
            "codcur": cod,
            "nombre_curso": first["nombre_curso"],
            "seccion": sec,
            "carrera_o_general": _career_label(esps_p),
            "carreras_en_seccion": "+".join(esps_p),
            "vacantes": int(first["vacantes"]),
            "matriculados": m_s,
            "est_pct_aprob": round(a_s / m_s, 4) if m_s > 0 else 0.0,
            "est_aprobados_p50": a_s,
            "est_desaprobados_p50": d_s,
            "est_pct_desa": round(d_s / m_s, 4) if m_s > 0 else 0.0,
            "est_retiros_p50": r_s,
            "est_desa_p10": int(max(0, math.floor(m_s * max(0.0, p_d_adj - 1.28 * std_eff)))),
            "est_desa_p90": int(min(m_s - r_s, math.ceil(m_s * min(1.0, p_d_adj + 1.28 * std_eff)))),
        }
        for e in config.ESPECIALIDADES:
            el = e.lower()
            if e in by_e.index:
                er = by_e.loc[e]
                row_s[f"mat_{el}"] = int(er["matriculados_est"])
                row_s[f"est_pct_aprob_{el}"] = round(float(er["est_pct_aprob"]), 4)
            else:
                row_s[f"mat_{el}"] = 0
                row_s[f"est_pct_aprob_{el}"] = np.nan
        row_s.update({
            "modelo_curso": first["modelo_curso"],
            "docente_id": first["docente_id"],
            "docente_canonico": first["docente_canonico"],
            "estado_docente": estado_doc,
            "categoria_docente_puro": first["categoria_docente_puro"],
            "categoria_docente": first["categoria_docente"],
            "indice_dificultad_docente": first["indice_dificultad_docente"],
            "n_secciones_doc_en_curso": int(first["n_secciones_doc_en_curso"]),
            "efecto_docente_aplicado": round(float(first["efecto_docente_aplicado"]), 4),
            "ajuste_no_lineal_gbdt": round(float(np.average(grp["ajuste_no_lineal_gbdt"], weights=grp["matriculados_est"])), 4),
            "est_desa_sin_docente": d_sin,
            "delta_docente": d_s - d_sin,
            "dificultad_curso_intrinseca": round(float(first["dificultad_curso_intrinseca"]), 4) if pd.notna(first["dificultad_curso_intrinseca"]) else np.nan,
            "categoria_curso_intrinseca": first["categoria_curso_intrinseca"],
            "origen_share_seccion": first["origen_share_seccion"],
        })
        sec_grp_rows.append(row_s)

    df_est_sec = pd.DataFrame(sec_grp_rows)
    # Preservar secciones con matriculados == 0 de vacantes_26_2 (paridad 1-a-1: 377 secciones)
    active_sec_keys = set(zip(df_est_sec["codcur"], df_est_sec["seccion"]))
    zero_sec_df = v262_sec[
        ~v262_sec.apply(lambda r: (r["codcur"], r["seccion"]) in active_sec_keys, axis=1)
    ].copy()
    if not zero_sec_df.empty:
        zero_sec_rows: list[dict[str, object]] = []
        cd_map_262 = cd_262.set_index(["codcur", "seccion"]).to_dict("index")
        for _, zr in zero_sec_df.iterrows():
            cod_z, sec_z = str(zr["codcur"]), str(zr["seccion"])
            doc_info = cd_map_262.get((cod_z, sec_z), {})
            zero_sec_rows.append(
                {
                    "periodo": "26-2",
                    "codcur": cod_z,
                    "nombre_curso": zr["nombre_curso"],
                    "seccion": sec_z,
                    "carrera_o_general": "SIN_MATRICULADOS",
                    "carreras_en_seccion": "",
                    "vacantes": int(zr["vacantes"]),
                    "matriculados": 0,
                    "est_pct_aprob": np.nan,
                    "est_aprobados_p50": 0,
                    "est_desaprobados_p50": 0,
                    "est_pct_desa": np.nan,
                    "est_retiros_p50": 0,
                    "est_desa_p10": 0,
                    "est_desa_p90": 0,
                    "mat_i1": 0, "mat_i2": 0, "mat_i3": 0, "mat_i4": 0,
                    "est_pct_aprob_i1": np.nan, "est_pct_aprob_i2": np.nan,
                    "est_pct_aprob_i3": np.nan, "est_pct_aprob_i4": np.nan,
                    "modelo_curso": "SIN_MATRICULADOS",
                    "docente_id": doc_info.get("docente_id"),
                    "docente_canonico": doc_info.get("docente_canonico"),
                    "estado_docente": "SIN_MATRICULADOS",
                    "categoria_docente_puro": "SIN_MATRICULADOS",
                    "categoria_docente": "SIN_MATRICULADOS",
                    "indice_dificultad_docente": np.nan,
                    "n_secciones_doc_en_curso": 0,
                    "efecto_docente_aplicado": 0.0,
                    "ajuste_no_lineal_gbdt": 0.0,
                    "est_desa_sin_docente": 0,
                    "delta_docente": 0,
                    "dificultad_curso_intrinseca": np.nan,
                    "categoria_curso_intrinseca": "SIN_MATRICULADOS",
                    "origen_share_seccion": "SIN_MATRICULADOS",
                }
            )
        df_est_sec = pd.concat([df_est_sec, pd.DataFrame(zero_sec_rows)], ignore_index=True)
    df_est_sec = df_est_sec.sort_values(["codcur", "seccion"]).reset_index(drop=True)

    # 7. Construir Nivel 3: Especialidad × Curso agregando Sección × Especialidad (0 error contable)
    cur_totals_tmp = (
        df_est_sec_esp.groupby("codcur", as_index=False)
        .agg(
            mat_curso=("matriculados_est", "sum"),
            aprob_curso=("est_aprobados_p50", "sum"),
            n_esps_curso=("especialidad", "nunique"),
        )
    )
    cur_totals_tmp["est_pct_aprob_global_curso"] = np.where(
        cur_totals_tmp["mat_curso"] > 0,
        (cur_totals_tmp["aprob_curso"] / cur_totals_tmp["mat_curso"]).round(4),
        0.0,
    )
    cur_meta_map = cur_totals_tmp.set_index("codcur").to_dict("index")

    esp_rows: list[dict[str, object]] = []
    for (esp, cod), grp in df_est_sec_esp.groupby(["especialidad", "codcur"]):
        me = int(grp["matriculados_est"].sum())
        ae = int(grp["est_aprobados_p50"].sum())
        de = int(grp["est_desaprobados_p50"].sum())
        re_ = int(grp["est_retiros_p50"].sum())
        cinfo = cur_meta_map[cod]
        mat_c = int(cinfo["mat_curso"])
        pct_ap_e = (ae / me) if me > 0 else 0.0
        pct_ap_g = float(cinfo["est_pct_aprob_global_curso"])
        es_gen = int(cinfo["n_esps_curso"]) >= 2
        eff_doc_e = float(np.average(grp["efecto_docente_aplicado"], weights=grp["matriculados_est"]))
        delta_e_c = float(np.average(grp["delta_carrera_curso"], weights=grp["matriculados_est"]))
        seccs_str = "+".join(sorted(grp["seccion"].unique().tolist()))
        first = grp.iloc[0]
        esp_rows.append(
            {
                "periodo": "26-2",
                "codcur": cod,
                "nombre_curso": first["nombre_curso"],
                "especialidad": esp,
                "carrera_o_general": "GENERAL" if es_gen else esp,
                "ciclo_esp": int(first["ciclo_esp"]) if pd.notna(first["ciclo_esp"]) else None,
                "matriculados_est": me,
                "est_pct_aprob": round(pct_ap_e, 4),
                "est_aprobados_p50": ae,
                "est_desaprobados_p50": de,
                "est_pct_desa": round(de / me, 4) if me > 0 else 0.0,
                "est_retiros_p50": re_,
                "share_en_curso": round(me / mat_c, 4) if mat_c > 0 else 0.0,
                "modelo_curso": first["modelo_curso"],
                "secciones_carrera": seccs_str,
                "efecto_docente_carrera": round(eff_doc_e, 4),
                "delta_carrera_curso": round(delta_e_c, 4),
                "est_pct_aprob_global_curso": round(pct_ap_g, 4),
                "brecha_vs_global_pp": round((pct_ap_e - pct_ap_g) * 100.0, 2),
                "departamento": first["departamento"],
            }
        )
    df_est_esp = (
        pd.DataFrame(esp_rows)
        .sort_values(["especialidad", "est_desaprobados_p50", "codcur"], ascending=[True, False, True])
        .reset_index(drop=True)
    )

    # 8. Construir Nivel 4: Resumen Ejecutivo por Curso agregando Sección × Especialidad (0 error contable)
    v262_cur_vac = (
        v262_sec.groupby("codcur", as_index=False)
        .agg(
            nombre_26_2=("nombre_curso", "first"),
            secciones_26_2=("seccion", "nunique"),
            vacantes_26_2=("vacantes", "sum"),
            matriculados_26_2=("matriculados", "sum"),
        )
    )
    v262_cur_vac["ocupacion_26_2"] = np.where(
        v262_cur_vac["vacantes_26_2"] > 0,
        (v262_cur_vac["matriculados_26_2"] / v262_cur_vac["vacantes_26_2"]).round(4),
        0.0,
    )
    vac_map = v262_cur_vac.set_index("codcur")
    esp_map_by_cur = {
        c: g.set_index("especialidad") for c, g in df_est_esp.groupby("codcur")
    }
    sec_stats_cur = (
        df_est_sec.groupby("codcur", as_index=False)
        .agg(
            n_secc_docente_nuevo=("estado_docente", lambda s: int((s == "DOCENTE_NUEVO").sum())),
            n_secc_primera_vez=("estado_docente", lambda s: int((s == "PRIMERA_VEZ_EN_CURSO").sum())),
            n_secc_complicado=("categoria_docente", lambda s: int(s.str.contains("COMPLICADO", na=False).sum())),
            n_secc_accesible=("categoria_docente", lambda s: int(s.str.contains("ACCESIBLE", na=False).sum())),
            est_desa_sin_docente_p50=("est_desa_sin_docente", "sum"),
        )
        .set_index("codcur")
    )
    perfil_cur_map = perfil_cursos.set_index("codcur") if not perfil_cursos.empty else pd.DataFrame()
    hist_cur_stats = (
        hist_esp_full.groupby("codcur", as_index=False)
        .agg(
            total_mat_hist=("matriculados", "sum"),
            ultimo_periodo_hist=("periodo", "last"),
        )
        .set_index("codcur")
    )

    cur_rows: list[dict[str, object]] = []
    for cod, grp in df_est_sec_esp.groupby("codcur"):
        vr = vac_map.loc[cod]
        sr = sel_map_df.loc[cod] if cod in sel_map_df.index else None
        dm = dim_meta.loc[cod] if cod in dim_meta.index else None
        ss = sec_stats_cur.loc[cod]
        em = esp_map_by_cur[cod]

        m_tot = int(grp["matriculados_est"].sum())
        a_tot = int(grp["est_aprobados_p50"].sum())
        d_tot = int(grp["est_desaprobados_p50"].sum())
        r_tot = int(grp["est_retiros_p50"].sum())
        d_sin = int(ss["est_desa_sin_docente_p50"])
        p_a = (a_tot / m_tot) if m_tot > 0 else 0.0
        p_d = (d_tot / m_tot) if m_tot > 0 else 0.0
        p_r = (r_tot / m_tot) if m_tot > 0 else 0.0

        std_c = float(sr["std_ciclo"]) if (sr is not None and pd.notna(sr["std_ciclo"])) else 0.10
        std_s = float(sr["std_sec_intra"]) if (sr is not None and pd.notna(sr["std_sec_intra"])) else 0.08
        n_cic = int(sr["n_ciclos_hist"]) if sr is not None else 0
        if m_tot > 0:
            se_b = math.sqrt(p_d * (1.0 - p_d) / m_tot)
            sigma_p = math.sqrt((0.85 * std_c) ** 2 + se_b ** 2)
            p10 = int(max(0, math.floor(m_tot * max(0.0, p_d - 1.2816 * sigma_p))))
            p90 = int(min(m_tot - r_tot, math.ceil(m_tot * min(1.0, p_d + 1.2816 * sigma_p))))
        else:
            sigma_p = 0.0
            p10 = p90 = 0

        esps_p = sorted(em.index.tolist())
        eff_pond = float(np.average(grp["efecto_docente_aplicado"], weights=grp["matriculados_est"]))
        dif_int = float(perfil_cur_map.loc[cod, "dificultad_curso_intrinseca"]) if (not perfil_cur_map.empty and cod in perfil_cur_map.index) else np.nan
        cat_int = str(perfil_cur_map.loc[cod, "categoria_curso_intrinseca"]) if (not perfil_cur_map.empty and cod in perfil_cur_map.index) else "SIN_HISTORIA_CURSO"

        crow: dict[str, object] = {
            "periodo": "26-2",
            "codcur": cod,
            "nombre_curso": vr["nombre_26_2"] or (dm["nombre_norm"] if dm is not None else cod),
            "carrera_o_general": _career_label(esps_p),
            "carreras_presentes": "+".join(esps_p),
            "matriculados_26_2": m_tot,
        }
        for e in config.ESPECIALIDADES:
            el = e.lower()
            crow[f"mat_{el}"] = int(em.loc[e, "matriculados_est"]) if e in em.index else 0
        crow["est_pct_aprob"] = round(p_a, 4)
        for e in config.ESPECIALIDADES:
            el = e.lower()
            crow[f"est_pct_aprob_{el}"] = round(float(em.loc[e, "est_pct_aprob"]), 4) if e in em.index else np.nan
        crow.update({
            "est_aprobados_p50": a_tot,
            "est_desaprobados_p50": d_tot,
            "est_pct_desa": round(p_d, 4),
            "est_retiros_p50": r_tot,
            "est_pct_retiro": round(p_r, 4),
        })
        for e in config.ESPECIALIDADES:
            el = e.lower()
            crow[f"est_aprob_{el}"] = int(em.loc[e, "est_aprobados_p50"]) if e in em.index else 0
        for e in config.ESPECIALIDADES:
            el = e.lower()
            crow[f"est_desa_{el}"] = int(em.loc[e, "est_desaprobados_p50"]) if e in em.index else 0
        for e in config.ESPECIALIDADES:
            el = e.lower()
            crow[f"est_ret_{el}"] = int(em.loc[e, "est_retiros_p50"]) if e in em.index else 0
        for e in config.ESPECIALIDADES:
            el = e.lower()
            crow[f"est_pct_desa_{el}"] = round(float(em.loc[e, "est_pct_desa"]), 4) if e in em.index else np.nan
        for e in config.ESPECIALIDADES:
            el = e.lower()
            crow[f"share_{el}"] = round(float(em.loc[e, "share_en_curso"]), 4) if e in em.index else 0.0

        crow.update({
            "modelo_curso": str(sr["modelo_curso"]) if sr is not None else "M5_CONJUNTO_REGULARIZADO_ESP",
            "cv_mae_modelo_curso": float(sr["cv_mae_modelo_curso"]) if (sr is not None and pd.notna(sr["cv_mae_modelo_curso"])) else np.nan,
            "est_desa_p10": p10,
            "est_desa_p90": p90,
            "est_aprob_p10": max(0, m_tot - r_tot - p90),
            "est_aprob_p90": min(m_tot, m_tot - r_tot - p10),
            "perfil_dificultad": _classify_difficulty_profile(p_a, p_d, std_s, std_c, n_cic),
            "categoria_curso_intrinseca": cat_int,
            "dificultad_curso_intrinseca": round(dif_int, 4) if pd.notna(dif_int) else np.nan,
            "efecto_docente_ponderado": round(eff_pond, 4),
            "est_desa_sin_docente_p50": d_sin,
            "delta_efecto_docente": d_tot - d_sin,
            "n_secc_docente_nuevo": int(ss["n_secc_docente_nuevo"]),
            "n_secc_primera_vez": int(ss["n_secc_primera_vez"]),
            "n_secc_complicado": int(ss["n_secc_complicado"]),
            "n_secc_accesible": int(ss["n_secc_accesible"]),
            "std_aprob_secciones": round(std_s, 4),
            "std_ciclo_hist": round(std_c, 4),
            "slope_logit_hist": float(sr["slope_logit"]) if sr is not None else 0.0,
            "paridad_diff_hist": float(sr["paridad_diff"]) if sr is not None else 0.0,
            "equivalencia_usada": str(sr["equivalencia_usada"]) if sr is not None else "",
            "n_ciclos_hist": n_cic,
            "total_mat_hist": int(hist_cur_stats.loc[cod, "total_mat_hist"]) if cod in hist_cur_stats.index else 0,
            "ultimo_periodo_hist": str(hist_cur_stats.loc[cod, "ultimo_periodo_hist"]) if cod in hist_cur_stats.index else None,
            "secciones_26_2": int(vr["secciones_26_2"]),
            "vacantes_26_2": int(vr["vacantes_26_2"]),
            "ocupacion_26_2": float(vr["ocupacion_26_2"]),
            "sigma_tasa_desa": round(sigma_p, 4),
            "prefijo": dm["prefijo"] if (dm is not None and "prefijo" in dm.index) else None,
            "departamento": dm["departamento"] if (dm is not None and "departamento" in dm.index) else None,
            "arquetipo_verano": dm["arquetipo_verano"] if (dm is not None and "arquetipo_verano" in dm.index) else "F_NULA_ESTRUCTURAL",
            "prereq_1": dm["prereq_1"] if (dm is not None and "prereq_1" in dm.index) else None,
            "prereq_2": dm["prereq_2"] if (dm is not None and "prereq_2" in dm.index) else None,
            "creditos": dm["creditos"] if (dm is not None and "creditos" in dm.index) else None,
            "ciclo_i1": dm["ciclo_i1"] if (dm is not None and "ciclo_i1" in dm.index) else None,
            "ciclo_i2": dm["ciclo_i2"] if (dm is not None and "ciclo_i2" in dm.index) else None,
            "ciclo_i3": dm["ciclo_i3"] if (dm is not None and "ciclo_i3" in dm.index) else None,
            "ciclo_i4": dm["ciclo_i4"] if (dm is not None and "ciclo_i4" in dm.index) else None,
            "codcur_equivalente_antiguo": dm["codcur_equivalente_antiguo"] if (dm is not None and "codcur_equivalente_antiguo" in dm.index) else None,
        })
        cur_rows.append(crow)

    df_est = pd.DataFrame(cur_rows)
    # Preservar cursos con matriculados_26_2 == 0 (paridad 1-a-1: 154 cursos con vacantes 26-2 y Gold)
    active_cur_keys = set(df_est["codcur"].astype(str))
    zero_cur_df = v262_cur_vac[~v262_cur_vac["codcur"].astype(str).isin(active_cur_keys)].copy()
    if not zero_cur_df.empty:
        zero_cur_rows: list[dict[str, object]] = []
        for _, zr in zero_cur_df.iterrows():
            cod_z = str(zr["codcur"])
            dm = dim_meta.loc[cod_z] if cod_z in dim_meta.index else None
            zrow: dict[str, object] = {
                "periodo": "26-2",
                "codcur": cod_z,
                "nombre_curso": zr["nombre_26_2"] or (dm["nombre_norm"] if dm is not None else cod_z),
                "carrera_o_general": "SIN_MATRICULADOS",
                "carreras_presentes": "",
                "matriculados_26_2": 0,
                "mat_i1": 0, "mat_i2": 0, "mat_i3": 0, "mat_i4": 0,
                "est_pct_aprob": np.nan,
                "est_pct_aprob_i1": np.nan, "est_pct_aprob_i2": np.nan,
                "est_pct_aprob_i3": np.nan, "est_pct_aprob_i4": np.nan,
                "est_aprobados_p50": 0,
                "est_desaprobados_p50": 0,
                "est_pct_desa": np.nan,
                "est_retiros_p50": 0,
                "est_pct_retiro": np.nan,
                "est_aprob_i1": 0, "est_aprob_i2": 0, "est_aprob_i3": 0, "est_aprob_i4": 0,
                "est_desa_i1": 0, "est_desa_i2": 0, "est_desa_i3": 0, "est_desa_i4": 0,
                "est_ret_i1": 0, "est_ret_i2": 0, "est_ret_i3": 0, "est_ret_i4": 0,
                "est_pct_desa_i1": np.nan, "est_pct_desa_i2": np.nan,
                "est_pct_desa_i3": np.nan, "est_pct_desa_i4": np.nan,
                "share_i1": 0.0, "share_i2": 0.0, "share_i3": 0.0, "share_i4": 0.0,
                "modelo_curso": "SIN_MATRICULADOS",
                "cv_mae_modelo_curso": np.nan,
                "est_desa_p10": 0, "est_desa_p90": 0,
                "est_aprob_p10": 0, "est_aprob_p90": 0,
                "perfil_dificultad": "SIN_MATRICULADOS",
                "categoria_curso_intrinseca": "SIN_MATRICULADOS",
                "dificultad_curso_intrinseca": np.nan,
                "efecto_docente_ponderado": 0.0,
                "est_desa_sin_docente_p50": 0,
                "delta_efecto_docente": 0,
                "n_secc_docente_nuevo": 0,
                "n_secc_primera_vez": 0,
                "n_secc_complicado": 0,
                "n_secc_accesible": 0,
                "std_aprob_secciones": 0.0,
                "std_ciclo_hist": 0.0,
                "slope_logit_hist": 0.0,
                "paridad_diff_hist": 0.0,
                "equivalencia_usada": "",
                "n_ciclos_hist": 0,
                "total_mat_hist": 0,
                "ultimo_periodo_hist": None,
                "secciones_26_2": int(zr["secciones_26_2"]),
                "vacantes_26_2": int(zr["vacantes_26_2"]),
                "ocupacion_26_2": float(zr["ocupacion_26_2"]),
                "sigma_tasa_desa": 0.0,
                "prefijo": dm["prefijo"] if (dm is not None and "prefijo" in dm.index) else None,
                "departamento": dm["departamento"] if (dm is not None and "departamento" in dm.index) else None,
                "arquetipo_verano": dm["arquetipo_verano"] if (dm is not None and "arquetipo_verano" in dm.index) else "F_NULA_ESTRUCTURAL",
                "prereq_1": dm["prereq_1"] if (dm is not None and "prereq_1" in dm.index) else None,
                "prereq_2": dm["prereq_2"] if (dm is not None and "prereq_2" in dm.index) else None,
                "creditos": dm["creditos"] if (dm is not None and "creditos" in dm.index) else None,
                "ciclo_i1": dm["ciclo_i1"] if (dm is not None and "ciclo_i1" in dm.index) else None,
                "ciclo_i2": dm["ciclo_i2"] if (dm is not None and "ciclo_i2" in dm.index) else None,
                "ciclo_i3": dm["ciclo_i3"] if (dm is not None and "ciclo_i3" in dm.index) else None,
                "ciclo_i4": dm["ciclo_i4"] if (dm is not None and "ciclo_i4" in dm.index) else None,
                "codcur_equivalente_antiguo": dm["codcur_equivalente_antiguo"] if (dm is not None and "codcur_equivalente_antiguo" in dm.index) else None,
            }
            zero_cur_rows.append(zrow)
        df_est = pd.concat([df_est, pd.DataFrame(zero_cur_rows)], ignore_index=True)
    df_est = df_est.sort_values(["est_desaprobados_p50", "matriculados_26_2", "codcur"], ascending=[False, False, True]).reset_index(drop=True)

    # Orden limpio para la tabla granular Sección × Especialidad
    se_cols = [
        "periodo", "codcur", "nombre_curso", "seccion", "especialidad", "ciclo_esp",
        "matriculados_est", "matriculados_pdf_07sep", "mat_seccion", "share_esp_en_seccion", "n_esp_en_seccion",
        "est_pct_aprob", "est_aprobados_p50", "est_desaprobados_p50", "est_pct_desa", "est_retiros_p50",
        "modelo_curso", "docente_canonico", "estado_docente", "categoria_docente_puro", "categoria_docente",
        "efecto_docente_aplicado", "delta_carrera_curso", "ajuste_no_lineal_gbdt",
        "dificultad_curso_intrinseca", "categoria_curso_intrinseca",
        "origen_share_seccion", "departamento", "vacantes",
    ]
    df_est_sec_esp_out = df_est_sec_esp[[c for c in se_cols if c in df_est_sec_esp.columns]].copy()

    # Añadir perfil de dificultad a nivel sección
    perf_map = df_est.set_index("codcur")["perfil_dificultad"].to_dict()
    df_est_sec["perfil_dificultad"] = df_est_sec["codcur"].map(perf_map)

    # 9. Tabla Gold `features_verano_26_3_base` lista para el censo 26-3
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

    # 10. Guardar CSV, Parquet, Excel formateado y Gold
    df_est.to_parquet(OUT_DIR / "estimado_actas_2026_2.parquet", index=False)
    df_est.to_csv(OUT_DIR / "estimado_actas_2026_2.csv", index=False, encoding="utf-8-sig")
    df_est_esp.to_parquet(OUT_DIR / "estimado_actas_2026_2_especialidad.parquet", index=False)
    df_est_esp.to_csv(OUT_DIR / "estimado_actas_2026_2_especialidad.csv", index=False, encoding="utf-8-sig")
    df_est_sec.to_parquet(OUT_DIR / "estimado_actas_2026_2_seccion.parquet", index=False)
    df_est_sec.to_csv(OUT_DIR / "estimado_actas_2026_2_seccion.csv", index=False, encoding="utf-8-sig")
    df_est_sec_esp_out.to_parquet(OUT_DIR / "estimado_actas_2026_2_seccion_especialidad.parquet", index=False)
    df_est_sec_esp_out.to_csv(OUT_DIR / "estimado_actas_2026_2_seccion_especialidad.csv", index=False, encoding="utf-8-sig")
    save_table(f263, "features_verano_26_3_base", out_dir=config.DATA_DIR / "gold")

    _export_excel_workbook(
        OUT_DIR / "estimado_actas_2026_2.xlsx",
        {
            "Resumen_Cursos": df_est,
            "Por_Especialidad": df_est_esp,
            "Por_Seccion": df_est_sec,
            "Seccion_x_Especialidad": df_est_sec_esp_out,
        },
    )

    _write_docentes_report(perfil_doc, perfil_cursos, perfil_ec, df_est_sec, bt_doc)

    # 11. Reporte Markdown ejecutivo estimado 26-2
    tot_m = int(df_est["matriculados_26_2"].sum())
    tot_a = int(df_est["est_aprobados_p50"].sum())
    tot_d = int(df_est["est_desaprobados_p50"].sum())
    tot_d_sin = int(df_est["est_desa_sin_docente_p50"].sum())
    tot_r = int(df_est["est_retiros_p50"].sum())
    tot_d10 = int(df_est["est_desa_p10"].sum())
    tot_d90 = int(df_est["est_desa_p90"].sum())
    modelo_cnt = df_est["modelo_curso"].value_counts().to_dict()
    gen_cnt = int((df_est["carrera_o_general"] == "GENERAL").sum())

    l1 = bt_esp["nivel_esp_sec"]
    l2 = bt_esp["nivel_esp_curso"]
    l3 = bt_esp["nivel_seccion"]

    origen_mat_cnt = (
        df_est_sec_esp_out.groupby("origen_share_seccion")["matriculados_est"].sum().to_dict()
    )
    lines = [
        "# Estimación de Actas Finales `2026-2` — Modelado por Carrera × Sección × Docente + Modelo Individual por Curso",
        "",
        f"> **Matrícula por carrera × sección:** {fuente_mat_carrera}.  ",
        f"> **Cobertura por origen (`matriculados_est`):** `{origen_mat_cnt}`.  ",
        "> **Base de totales consolidados:** `vacantes_2026-2_consolidado.md` (`24/09/2026`: **154 cursos / 377 secciones / 11,505 matrículas-curso**).  ",
        "> **Arquitectura:** Predicción bottom-up desde `(codcur, seccion, especialidad)` usando matrícula real por carrera en cada sección, efecto puro docente (`Two-Way Huber-IRLS + β_j equitativo`), diferencial intra-sección `δ_{e,c}` Empirical Bayes, corrector no lineal `GBDT` consciente de carrera y selección automática CV de 7 familias de regresión (lineales y no lineales) **por curso**.  ",
        "> **Cambios curriculares respetados:** `CND-001` (`SW601` eliminado en `I3`), `CND-002` (`SW401 → SI405` con herencia de historia en `I3`), `CND-003` (`SI501=IO I / SI601=IO II`) y `dim_equivalencias`.  ",
        "> **Archivo ejecutivo Excel:** `outputs/estimado_26_2/estimado_actas_2026_2.xlsx` (4 hojas formateadas).",
        "",
        "## 1. Totales Proyectados `2026-2` (Reconciliación Exacta: Error `0`)",
        "",
        f"- **Cursos:** `{len(df_est)}` (`{gen_cnt}` `GENERAL` con `>=2` carreras | `{len(df_est) - gen_cnt}` de especialidad única)",
        f"- **Secciones:** `{len(df_est_sec)}` (`{len(df_est_sec_esp_out)}` celdas `seccion × especialidad`)",
        f"- **Matrículas-curso (`26-2`):** `{tot_m:,}`",
        f"- **Aprobados estimados (P50):** **`{tot_a:,}` (`{tot_a/tot_m*100:.1f}%`)**",
        f"- **Desaprobados estimados (P50):** **`{tot_d:,}` (`{tot_d/tot_m*100:.1f}%`)** — banda `P10–P90`: `[{tot_d10:,} – {tot_d90:,}]` (sin docente/GBDT/δ: `{tot_d_sin:,}`, Δ=`{tot_d - tot_d_sin:+d}`)",
        f"- **Retiros estimados (P50):** `{tot_r:,}` (`{tot_r/tot_m*100:.1f}%`)",
        "",
        "## 2. Resumen Desagregado por Especialidad (`I1..I4`)",
        "",
        "| Especialidad | Cursos c/matrícula | Matrículas `26-2` | `% Aprob` | Aprobados P50 | Desaprobados P50 | `% Desap` | Retiros P50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in config.ESPECIALIDADES:
        sub_e = df_est_esp[df_est_esp["especialidad"] == e]
        me = int(sub_e["matriculados_est"].sum())
        ae = int(sub_e["est_aprobados_p50"].sum())
        de = int(sub_e["est_desaprobados_p50"].sum())
        re_ = int(sub_e["est_retiros_p50"].sum())
        lines.append(
            f"| **`{e}`** | {len(sub_e)} | {me:,} | {ae/me*100 if me else 0:.1f}% | {ae:,} | **{de:,}** | {de/me*100 if me else 0:.1f}% | {re_:,} |"
        )
    lines.append(
        f"| **GLOBAL** | {len(df_est)} | **{tot_m:,}** | **{tot_a/tot_m*100:.1f}%** | **{tot_a:,}** | **{tot_d:,}** | **{tot_d/tot_m*100:.1f}%** | **{tot_r:,}** |"
    )

    lines.extend([
        "",
        "## 3. Validación Temporal Estricta (`<= 25-2 → 26-1`) en 3 Niveles",
        "",
        "| Nivel de evaluación | n | Baseline (tasa curso uniforme) MAE | **Nuevo Modelo MAE** | Baseline R² | **Nuevo Modelo R²** |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `(especialidad, curso, seccion)` `% desa` | {bt_esp['n_esp_sec_eval']} | {l1['baseline_pct_desa']['mae']*100:.2f} pp | **{l1['nuevo_pct_desa']['mae']*100:.2f} pp** | {l1['baseline_pct_desa']['r2']:.4f} | **{l1['nuevo_pct_desa']['r2']:.4f}** |",
        f"| `(especialidad, curso)` `% desa` (todos) | {bt_esp['n_esp_cur_eval']} | {l2['baseline_pct_desa']['mae']*100:.2f} pp | **{l2['nuevo_pct_desa']['mae']*100:.2f} pp** | {l2['baseline_pct_desa']['r2']:.4f} | **{l2['nuevo_pct_desa']['r2']:.4f}** |",
        f"| `(especialidad, curso)` `% desa` (**solo GENERALES**) | {bt_esp['n_esp_cur_generales_eval']} | {l2['generales_baseline_pct_desa']['mae']*100:.2f} pp | **{l2['generales_nuevo_pct_desa']['mae']*100:.2f} pp** | {l2['generales_baseline_pct_desa']['r2']:.4f} | **{l2['generales_nuevo_pct_desa']['r2']:.4f}** |",
        f"| `(especialidad, curso)` `# desap` | {bt_esp['n_esp_cur_eval']} | {l2['baseline_conteo_desa']['mae']:.2f} | **{l2['nuevo_conteo_desa']['mae']:.2f}** | {l2['baseline_conteo_desa']['r2']:.4f} | **{l2['nuevo_conteo_desa']['r2']:.4f}** |",
        f"| `(curso, seccion)` `% desa` | {bt_esp['n_secciones_eval']} | {l3['baseline_pct_desa']['mae']*100:.2f} pp | **{l3['nuevo_pct_desa']['mae']*100:.2f} pp** | {l3['baseline_pct_desa']['r2']:.4f} | **{l3['nuevo_pct_desa']['r2']:.4f}** |",
        f"| `(curso, seccion)` `# desap` | {bt_esp['n_secciones_eval']} | {l3['baseline_conteo_desa']['mae']:.2f} | **{l3['nuevo_conteo_desa']['mae']:.2f}** | {l3['baseline_conteo_desa']['r2']:.4f} | **{l3['nuevo_conteo_desa']['r2']:.4f}** |",
        "",
        "## 4. Familias de Regresión Seleccionadas por Curso (`26-2`)",
        "",
        "| Familia de modelo | # Cursos |",
        "|---|---:|",
    ])
    for fam, cnt in sorted(modelo_cnt.items()):
        lines.append(f"| `{fam}` | {cnt} |")

    key_gen = ["FB101", "BMA01", "BMA02", "BMA03", "BQU01", "BFI01", "FB305", "SI205", "SI501", "BIC01"]
    lines.extend([
        "",
        "## 5. Cursos Generales Clave — `% Aprobación` Diferenciado por Carrera (`26-2`)",
        "",
        "| Código | Curso | Modelo | Mat | `% Aprob I1` | `% Aprob I2` | `% Aprob I3` | `% Aprob I4` | **`% Aprob Global`** | Aprob | Desap |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    def _fmt_pct_cell(val: object) -> str:
        return f"{float(val)*100:.1f}%" if pd.notna(val) else "—"

    for cod in key_gen:
        sub = df_est[df_est["codcur"] == cod]
        if sub.empty:
            continue
        r = sub.iloc[0]
        lines.append(
            f"| `{cod}` | {str(r['nombre_curso'])[:32]} | `{r['modelo_curso']}` | {int(r['matriculados_26_2'])} | "
            f"{_fmt_pct_cell(r['est_pct_aprob_i1'])} | {_fmt_pct_cell(r['est_pct_aprob_i2'])} | "
            f"{_fmt_pct_cell(r['est_pct_aprob_i3'])} | {_fmt_pct_cell(r['est_pct_aprob_i4'])} | "
            f"**{r['est_pct_aprob']*100:.1f}%** | {int(r['est_aprobados_p50'])} | {int(r['est_desaprobados_p50'])} |"
        )

    lines.extend([
        "",
        "## 6. Top 20 Cursos con Más Desaprobados Estimados (`26-2`)",
        "",
        "| Curso | Nombre | Alcance | Modelo | Mat | `% Aprob` | Aprob | **Desap P50** | `% Desap` | Ret | P10–P90 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_est.head(20).iterrows():
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:36]} | `{r['carrera_o_general']}` | `{r['modelo_curso'][:14]}` | "
            f"{int(r['matriculados_26_2'])} | {r['est_pct_aprob']*100:.1f}% | {int(r['est_aprobados_p50'])} | "
            f"**{int(r['est_desaprobados_p50'])}** | {r['est_pct_desa']*100:.1f}% | {int(r['est_retiros_p50'])} | "
            f"{int(r['est_desa_p10'])}–{int(r['est_desa_p90'])} |"
        )

    (OUT_DIR / "resumen_estimado_26_2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Consola resumen
    print("=== ESTIMACIÓN ACTAS 2026-2 (CARRERA × SECCIÓN × DOCENTE + MODELO POR CURSO) ===")
    print(f"Cursos: {len(df_est)} ({gen_cnt} GENERAL) | Secciones: {len(df_est_sec)} | Celdas esp×secc: {len(df_est_sec_esp_out)} | Matrículas: {tot_m:,}")
    print(f"Aprobados P50:    {tot_a:,} ({tot_a/tot_m*100:.1f}%)")
    print(f"Desaprobados P50: {tot_d:,} ({tot_d/tot_m*100:.1f}%) [P10={tot_d10:,}, P90={tot_d90:,}, sin_doc={tot_d_sin:,}]")
    print(f"Retiros P50:      {tot_r:,} ({tot_r/tot_m*100:.1f}%)")
    print("\nModelos seleccionados por curso:", modelo_cnt)
    print("\nBacktest <=25-2 -> 26-1 (3 niveles):")
    print(f"  (esp, curso, secc) n={bt_esp['n_esp_sec_eval']} | %desa MAE {l1['baseline_pct_desa']['mae']*100:.2f}pp -> {l1['nuevo_pct_desa']['mae']*100:.2f}pp | R2 {l1['baseline_pct_desa']['r2']:.4f} -> {l1['nuevo_pct_desa']['r2']:.4f}")
    print(f"  (esp, curso) ALL   n={bt_esp['n_esp_cur_eval']} | %desa MAE {l2['baseline_pct_desa']['mae']*100:.2f}pp -> {l2['nuevo_pct_desa']['mae']*100:.2f}pp | R2 {l2['baseline_pct_desa']['r2']:.4f} -> {l2['nuevo_pct_desa']['r2']:.4f}")
    print(f"  (esp, curso) GEN   n={bt_esp['n_esp_cur_generales_eval']} | %desa MAE {l2['generales_baseline_pct_desa']['mae']*100:.2f}pp -> {l2['generales_nuevo_pct_desa']['mae']*100:.2f}pp | R2 {l2['generales_baseline_pct_desa']['r2']:.4f} -> {l2['generales_nuevo_pct_desa']['r2']:.4f}")
    print(f"  (curso, secc)      n={bt_esp['n_secciones_eval']} | %desa MAE {l3['baseline_pct_desa']['mae']*100:.2f}pp -> {l3['nuevo_pct_desa']['mae']*100:.2f}pp | R2 {l3['baseline_pct_desa']['r2']:.4f} -> {l3['nuevo_pct_desa']['r2']:.4f}")
    print("\nTotales 26-2 por especialidad:")
    for e in config.ESPECIALIDADES:
        sub_e = df_est_esp[df_est_esp["especialidad"] == e]
        me = int(sub_e["matriculados_est"].sum())
        ae = int(sub_e["est_aprobados_p50"].sum())
        de = int(sub_e["est_desaprobados_p50"].sum())
        re_ = int(sub_e["est_retiros_p50"].sum())
        print(f"  {e}: mat={me:,}, aprob={ae:,} ({ae/me*100 if me else 0:.1f}%), desa={de:,} ({de/me*100 if me else 0:.1f}%), ret={re_:,}")


if __name__ == "__main__":
    main()
