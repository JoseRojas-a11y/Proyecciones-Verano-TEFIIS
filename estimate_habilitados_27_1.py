"""Estimación heurística de alumnos **habilitados** y posibles matriculados para `26-2` (validación)
y **`27-1`** (proyección post-verano `26-3`), con desagregación **Global + por Especialidad (`I1..I4`)**.

Salidas en `outputs/habilitados_27_1/`:
- `habilitados_27_1_global.csv` (+ `.parquet`)
- `habilitados_27_1_especialidad.csv` (+ `.parquet`)
- `validacion_habilitados_26_2.csv` (+ `.parquet`)
- `resumen_habilitados_27_1.md`

Uso:
    .venv\\Scripts\\python.exe estimate_habilitados_27_1.py
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config
from src.habilitados import (
    build_specialty_prereq_graph,
    compute_absorption_rates,
    compute_habilitados_period,
)

OUT_DIR = config.BASE_DIR / "outputs" / "habilitados_27_1"


def _prep_actas_esp(df_sec: pd.DataFrame, periodo: str) -> pd.DataFrame:
    sub = df_sec[(df_sec["periodo"] == periodo) & (~df_sec["es_consolidado"])].copy()
    if sub.empty:
        return pd.DataFrame(columns=["especialidad", "codcur", "matriculados", "aprobados", "desaprobados"])
    return (
        sub.groupby(["especialidad", "codcur"], as_index=False)
        .agg(
            matriculados=("matriculados", "sum"),
            aprobados=("aprobados", "sum"),
            desaprobados=("desaprobados_real", "sum"),
        )
    )


def _metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    yt = np.asarray(yt, dtype=float)
    yp = np.asarray(yp, dtype=float)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(math.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(np.abs(yt)))
    wape = float(np.sum(np.abs(err)) / denom * 100.0) if denom > 0 else 0.0
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "wape": round(wape, 2), "r2": round(r2, 4)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cargar datos base
    dim_cursos = pd.read_parquet(config.SILVER_DIR / "dim_cursos.parquet")
    dim_planes = pd.read_parquet(config.SILVER_DIR / "dim_planes_estudio.parquet")
    dim_equiv = pd.read_parquet(config.SILVER_DIR / "dim_equivalencias.parquet")
    actas_sec = pd.read_parquet(config.SILVER_DIR / "fact_actas_seccion.parquet")
    est_262_cur = pd.read_csv(config.BASE_DIR / "outputs" / "estimado_26_2" / "estimado_actas_2026_2.csv")
    est_262_esp = pd.read_csv(config.BASE_DIR / "outputs" / "estimado_26_2" / "estimado_actas_2026_2_especialidad.csv")
    proy_263_esp = pd.read_csv(config.BASE_DIR / "outputs" / "proyeccion_26_3" / "proyeccion_secciones_26_3_especialidad.csv")

    # 2. Construir grafo de prerrequisitos por especialidad (respeta CND-001/002/003 y 36 cursos con prereq distinto)
    df_graph, equiv_esp, equiv_global = build_specialty_prereq_graph(
        dim_planes, dim_cursos, dim_equiv, actas_sec
    )

    act_26_1 = _prep_actas_esp(actas_sec, "26-1")
    act_25_2 = _prep_actas_esp(actas_sec, "25-2")
    act_25_1 = _prep_actas_esp(actas_sec, "25-1")

    est_26_2 = est_262_esp.rename(
        columns={
            "matriculados_est": "matriculados",
            "est_aprobados_p50": "aprobados",
            "est_desaprobados_p50": "desaprobados",
        }
    )[["especialidad", "codcur", "matriculados", "aprobados", "desaprobados"]].copy()

    # Proyección de aprobados de Verano 26-3 (Esc. 1 Óptimo) para ajustar habilitados 27-1
    ver_26_3 = proy_263_esp[proy_263_esp["alum_esc1_optimo"] > 0].copy()
    ver_26_3["matriculados"] = ver_26_3["alum_esc1_optimo"].astype(float)
    ver_26_3["aprobados"] = (ver_26_3["matriculados"] * config.VERANO_TASA_APROB_DEFAULT).round().astype(float)
    ver_26_3["desaprobados"] = (ver_26_3["matriculados"] - ver_26_3["aprobados"]).clip(lower=0)
    ver_26_3 = ver_26_3[["especialidad", "codcur", "matriculados", "aprobados", "desaprobados"]]

    dim_names = dim_cursos.set_index("codcur")["nombre_norm"].to_dict()
    dim_dept = dim_cursos.set_index("codcur")["departamento"].to_dict()
    dim_arq = dim_cursos.set_index("codcur")["arquetipo_verano"].to_dict()
    dim_ciclos = dim_cursos.set_index("codcur")[["ciclo_i1", "ciclo_i2", "ciclo_i3", "ciclo_i4"]].to_dict("index")

    # =========================================================================
    # 3. VALIDACIÓN ESTRICTA 26-1 -> 26-2 (solo actas reales <= 26-1, cero fuga)
    # =========================================================================
    hab_262_esp = compute_habilitados_period(
        df_graph=df_graph,
        equiv_esp=equiv_esp,
        equiv_global=equiv_global,
        df_t1=act_26_1,
        df_t2=act_25_2,
        df_t3=act_25_1,
        target_periodo="26-2",
        df_verano=None,  # verano 25-3 ya absorbido en actas 26-1
        max_ciclo_by_esp={"I4": 2},
    )

    hab_262_glob = (
        hab_262_esp.groupby("codcur", as_index=False)
        .agg(
            habilitados_total=("habilitados_total", "sum"),
            hab_desaprobados=("hab_desaprobados", "sum"),
            hab_prereq_reciente=("hab_prereq_reciente", "sum"),
            hab_nivelacion=("hab_nivelacion", "sum"),
            cat_absorcion=("cat_absorcion", "first"),
        )
    )
    mat_262_map = est_262_cur.set_index("codcur")["matriculados_26_2"].to_dict()
    hab_262_glob["mat_26_2"] = hab_262_glob["codcur"].map(lambda c: int(mat_262_map.get(c, 0)))

    # Incluir también cualquier curso de 26-2 que no haya salido en el grafo
    val_df = hab_262_glob[hab_262_glob["mat_26_2"] > 0].copy()
    val_df["nombre_curso"] = val_df["codcur"].map(lambda c: dim_names.get(c, c))
    course_abs_rates, bucket_abs_rates = compute_absorption_rates(val_df, prior_k=80.0)
    val_df["tasa_absorcion_est"] = val_df["codcur"].map(lambda c: course_abs_rates.get(c, 0.55))
    val_df["tasa_absorcion_real"] = np.where(
        val_df["habilitados_total"] > 0,
        (val_df["mat_26_2"] / val_df["habilitados_total"]).round(4),
        np.nan,
    )
    val_df["est_matriculados_26_2"] = (
        val_df["habilitados_total"] * val_df["tasa_absorcion_est"]
    ).round().astype(int)
    val_df["cubierto_por_hab"] = val_df["habilitados_total"] >= val_df["mat_26_2"]
    val_df["err_mat_26_2"] = val_df["est_matriculados_26_2"] - val_df["mat_26_2"]

    # Agregar desglose I1..I4 en validación 26-2
    for e in config.ESPECIALIDADES:
        el = e.lower()
        h_e = hab_262_esp[hab_262_esp["especialidad"] == e].set_index("codcur")["habilitados_total"].to_dict()
        m_e = est_262_esp[est_262_esp["especialidad"] == e].set_index("codcur")["matriculados_est"].to_dict()
        val_df[f"hab_{el}"] = val_df["codcur"].map(lambda c, d=h_e: int(d.get(c, 0)))
        val_df[f"mat_{el}"] = val_df["codcur"].map(lambda c, d=m_e: int(d.get(c, 0)))

    val_cols = [
        "codcur", "nombre_curso", "mat_26_2", "habilitados_total", "est_matriculados_26_2",
        "err_mat_26_2", "tasa_absorcion_real", "tasa_absorcion_est", "cubierto_por_hab",
        "hab_desaprobados", "hab_prereq_reciente", "hab_nivelacion",
        "hab_i1", "hab_i2", "hab_i3", "hab_i4",
        "mat_i1", "mat_i2", "mat_i3", "mat_i4", "cat_absorcion",
    ]
    val_df = val_df[val_cols].sort_values("mat_26_2", ascending=False).reset_index(drop=True)
    m_val = _metrics(val_df["mat_26_2"].values, val_df["est_matriculados_26_2"].values)
    cob_pct = float(val_df["cubierto_por_hab"].mean() * 100.0)

    # =========================================================================
    # 4. PROYECCIÓN DE HABILITADOS Y POSIBLES MATRICULADOS 27-1
    # =========================================================================
    hab_271_esp = compute_habilitados_period(
        df_graph=df_graph,
        equiv_esp=equiv_esp,
        equiv_global=equiv_global,
        df_t1=est_26_2,
        df_t2=act_26_1,
        df_t3=act_25_2,
        target_periodo="27-1",
        df_verano=ver_26_3,
        max_ciclo_by_esp={"I4": 3},  # I4 llega por primera vez a 3er ciclo en 27-1
    )

    hab_271_esp["nombre_curso"] = hab_271_esp["codcur"].map(lambda c: dim_names.get(c, c))
    hab_271_esp["departamento"] = hab_271_esp["codcur"].map(lambda c: dim_dept.get(c, "OTRO"))
    hab_271_esp["tasa_absorcion_est"] = hab_271_esp.apply(
        lambda r: course_abs_rates.get(
            str(r["codcur"]),
            bucket_abs_rates.get(str(r["cat_absorcion"]), 0.55),
        ),
        axis=1,
    )
    hab_271_esp["est_matriculados_27_1"] = (
        hab_271_esp["habilitados_total"] * hab_271_esp["tasa_absorcion_est"]
    ).round().astype(int)

    # Pivot limpio para global (garantiza sum(I1..I4) == GLOBAL exactamente)
    piv_hab = hab_271_esp.pivot_table(
        index="codcur", columns="especialidad", values="habilitados_total", aggfunc="sum", fill_value=0
    )
    piv_mat = hab_271_esp.pivot_table(
        index="codcur", columns="especialidad", values="est_matriculados_27_1", aggfunc="sum", fill_value=0
    )
    hab_262_map = hab_262_glob.set_index("codcur")["habilitados_total"].to_dict()

    glob = (
        hab_271_esp.groupby("codcur", as_index=False)
        .agg(
            nombre_curso=("nombre_curso", "first"),
            departamento=("departamento", "first"),
            hab_desaprobados=("hab_desaprobados", "sum"),
            hab_prereq_reciente=("hab_prereq_reciente", "sum"),
            hab_nivelacion=("hab_nivelacion", "sum"),
            ajuste_verano_26_3=("ajuste_verano", "sum"),
            habilitados_27_1_total=("habilitados_total", "sum"),
            est_matriculados_27_1=("est_matriculados_27_1", "sum"),
            tasa_absorcion_est=("tasa_absorcion_est", "first"),
        )
    )
    for e in config.ESPECIALIDADES:
        el = e.lower()
        glob[f"hab_{el}"] = glob["codcur"].map(lambda c, sp=e: int(piv_hab.loc[c, sp]) if (c in piv_hab.index and sp in piv_hab.columns) else 0)
        glob[f"est_mat_{el}"] = glob["codcur"].map(lambda c, sp=e: int(piv_mat.loc[c, sp]) if (c in piv_mat.index and sp in piv_mat.columns) else 0)

    glob["mat_26_2"] = glob["codcur"].map(lambda c: int(mat_262_map.get(c, 0)))
    glob["hab_26_2_validacion"] = glob["codcur"].map(lambda c: int(hab_262_map.get(c, 0)))
    glob["arquetipo_verano"] = glob["codcur"].map(lambda c: dim_arq.get(c, "F_NULA_ESTRUCTURAL"))
    for e in config.ESPECIALIDADES:
        el = e.lower()
        glob[f"ciclo_{el}"] = glob["codcur"].map(lambda c, col=f"ciclo_{el}": dim_ciclos.get(c, {}).get(col))

    # Orden ejecutivo en global
    glob_cols = [
        "codcur", "nombre_curso",
        "habilitados_27_1_total", "est_matriculados_27_1", "tasa_absorcion_est",
        "hab_desaprobados", "hab_prereq_reciente", "hab_nivelacion", "ajuste_verano_26_3",
        "hab_i1", "hab_i2", "hab_i3", "hab_i4",
        "est_mat_i1", "est_mat_i2", "est_mat_i3", "est_mat_i4",
        "mat_26_2", "hab_26_2_validacion",
        "departamento", "arquetipo_verano", "ciclo_i1", "ciclo_i2", "ciclo_i3", "ciclo_i4",
    ]
    glob = (
        glob[glob_cols]
        .sort_values(["est_matriculados_27_1", "habilitados_27_1_total"], ascending=[False, False])
        .reset_index(drop=True)
    )

    esp_cols = [
        "periodo_objetivo", "especialidad", "codcur", "nombre_curso",
        "habilitados_total", "est_matriculados_27_1", "tasa_absorcion_est",
        "hab_desaprobados", "hab_prereq_reciente", "hab_nivelacion", "ajuste_verano",
        "habilitados_pre_verano", "ciclo_esp", "es_electivo",
        "prereq_1_esp", "prereq_2_esp", "mat_hist_esp_prom", "departamento",
    ]
    hab_271_esp_out = (
        hab_271_esp[esp_cols]
        .sort_values(["especialidad", "habilitados_total", "codcur"], ascending=[True, False, True])
        .reset_index(drop=True)
    )

    # 5. Guardar CSV + Parquet
    glob.to_csv(OUT_DIR / "habilitados_27_1_global.csv", index=False, encoding="utf-8-sig")
    glob.to_parquet(OUT_DIR / "habilitados_27_1_global.parquet", index=False)
    hab_271_esp_out.to_csv(OUT_DIR / "habilitados_27_1_especialidad.csv", index=False, encoding="utf-8-sig")
    hab_271_esp_out.to_parquet(OUT_DIR / "habilitados_27_1_especialidad.parquet", index=False)
    val_df.to_csv(OUT_DIR / "validacion_habilitados_26_2.csv", index=False, encoding="utf-8-sig")
    val_df.to_parquet(OUT_DIR / "validacion_habilitados_26_2.parquet", index=False)

    # 6. Reporte Markdown
    tot_h271 = int(glob["habilitados_27_1_total"].sum())
    tot_m271 = int(glob["est_matriculados_27_1"].sum())
    lines = [
        "# Heurística de Alumnos Habilitados y Posibles Matriculados (`26-2` y `27-1`)",
        "",
        "> **Componentes por `(especialidad, codcur)`:**  ",
        "> 1. `hab_desaprobados` = `desa_{t-1} + 0.35 * max(0, desa_{t-2} - 0.50 * aprob_{t-1})`  ",
        "> 2. `hab_prereq_reciente` = aprobados en `t-1` del prerrequisito (o cohorte ingresante para ciclo 1)  ",
        "> 3. `hab_nivelacion` = stock rezagado `t-2/t-3` no aprobado aún (acotado a `1.5×` matrícula histórica)  ",
        f"> 4. `ajuste_verano_26_3` = `aprob_verano(prereq) - aprob_verano(curso)` (tasa aprob. verano = `{config.VERANO_TASA_APROB_DEFAULT*100:.0f}%` sobre `Esc. 1 Óptimo`)",
        "",
        "## 1. Validación Empírica `26-1 → 26-2` (solo actas reales `<= 26-1`)",
        "",
        f"- **Cursos evaluados en `26-2`:** `{len(val_df)}` (`{int(val_df['mat_26_2'].sum()):,}` matrículas reales)",
        f"- **Cobertura (`habilitados_26_2 >= matriculados_26_2`):** **`{cob_pct:.1f}%`** ({int(val_df['cubierto_por_hab'].sum())}/{len(val_df)} cursos)",
        f"- **Error `est_matriculados_26_2` vs. real:** `MAE = {m_val['mae']}`, `RMSE = {m_val['rmse']}`, **`WAPE = {m_val['wape']}%`**, **`R² = {m_val['r2']}`**",
        f"- **Tasas de absorción por bucket:** `{{{', '.join(f'{k}: {v:.2f}' for k, v in bucket_abs_rates.items())}}}`",
        "",
        "## 2. Resumen Global vs. por Especialidad (`27-1`)",
        "",
        "| Especialidad | Cursos c/hab. | `Habilitados 27-1` | `Desap.` | `Prereq. Rec.` | `Nivelación` | `Aj. Verano 26-3` | **`Est. Mat. 27-1`** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in config.ESPECIALIDADES:
        se = hab_271_esp_out[(hab_271_esp_out["especialidad"] == e) & (hab_271_esp_out["habilitados_total"] > 0)]
        lines.append(
            f"| **`{e}`** | {len(se)} | **{int(se['habilitados_total'].sum()):,}** | "
            f"{int(se['hab_desaprobados'].sum()):,} | {int(se['hab_prereq_reciente'].sum()):,} | "
            f"{int(se['hab_nivelacion'].sum()):,} | {int(se['ajuste_verano'].sum()):+d} | "
            f"**{int(se['est_matriculados_27_1'].sum()):,}** |"
        )
    lines.append(
        f"| **GLOBAL** | {int((glob['habilitados_27_1_total']>0).sum())} | **{tot_h271:,}** | "
        f"{int(glob['hab_desaprobados'].sum()):,} | {int(glob['hab_prereq_reciente'].sum()):,} | "
        f"{int(glob['hab_nivelacion'].sum()):,} | {int(glob['ajuste_verano_26_3'].sum()):+d} | "
        f"**{tot_m271:,}** |"
    )

    lines.extend([
        "",
        "## 3. Top 25 Cursos por Posibles Matriculados `27-1`",
        "",
        "| Curso | Nombre | **`Hab. 27-1`** | **`Est. Mat. 27-1`** | `Desap` | `Prereq` | `Niv` | `Ver.26-3` | `I1/I2/I3/I4` (hab.) | `Mat 26-2` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in glob.head(25).iterrows():
        mix = f"{int(r['hab_i1'])}/{int(r['hab_i2'])}/{int(r['hab_i3'])}/{int(r['hab_i4'])}"
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:42]} | **{int(r['habilitados_27_1_total'])}** | "
            f"**{int(r['est_matriculados_27_1'])}** | {int(r['hab_desaprobados'])} | {int(r['hab_prereq_reciente'])} | "
            f"{int(r['hab_nivelacion'])} | {int(r['ajuste_verano_26_3']):+d} | `{mix}` | {int(r['mat_26_2'])} |"
        )

    # Nuevos cursos de 3er ciclo para I4 (IA) en 27-1
    i4_c3 = hab_271_esp_out[(hab_271_esp_out["especialidad"] == "I4") & (hab_271_esp_out["ciclo_esp"] == 3)]
    lines.extend([
        "",
        "## 4. Cohorte `I4` (Inteligencia Artificial) — Cursos de 3er Ciclo en `27-1`",
        "",
        "| Curso | Nombre | `Prereq.` | `Hab. I4 27-1` | `Desap` | `Prereq Rec.` | `Niv` | `Est. Mat. I4` |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in i4_c3.iterrows():
        pr_txt = f"{r['prereq_1_esp'] or '—'}" + (f" + {r['prereq_2_esp']}" if pd.notna(r["prereq_2_esp"]) and r["prereq_2_esp"] else "")
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:42]} | `{pr_txt}` | "
            f"**{int(r['habilitados_total'])}** | {int(r['hab_desaprobados'])} | {int(r['hab_prereq_reciente'])} | "
            f"{int(r['hab_nivelacion'])} | **{int(r['est_matriculados_27_1'])}** |"
        )

    (OUT_DIR / "resumen_habilitados_27_1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== HEURÍSTICA HABILITADOS 26-2 (VALIDACIÓN) Y 27-1 ===")
    print(f"Validación 26-2 ({len(val_df)} cursos): cob={cob_pct:.1f}% | MAE={m_val['mae']} | WAPE={m_val['wape']}% | R2={m_val['r2']}")
    print(f"Buckets absorción: { {k: round(v, 3) for k, v in bucket_abs_rates.items()} }")
    print(f"27-1 Global: {tot_h271:,} habilitados | {tot_m271:,} posibles matriculados")
    for e in config.ESPECIALIDADES:
        se = hab_271_esp_out[hab_271_esp_out["especialidad"] == e]
        print(f"  {e}: {int(se['habilitados_total'].sum()):,} hab. | {int(se['est_matriculados_27_1'].sum()):,} est. mat.")


if __name__ == "__main__":
    main()
