"""Orquestador principal del pipeline ETL de limpieza de datos (FIIS-UNI Verano 26-3).

Uso:
    uv run python run_etl.py

Al añadir futuramente las actas de 26-2 (en `data/raw/actas_dirce/26-2/`)
o el sondeo 26-3 (en `inputs_futuros/`), basta con volver a ejecutar este comando.
"""

from __future__ import annotations

import time

import pandas as pd

import config
from src.ingest_dirce import ingest_dirce_actas
from src.ingest_docentes import ingest_cargas_docentes
from src.ingest_futuros import ingest_futuros_26_3
from src.ingest_mallas import build_dim_cursos
from src.ingest_matricula_pdf_26_2 import ingest_matricula_pdf_26_2
from src.ingest_planes import ingest_planes_estudio
from src.ingest_vacantes import ingest_vacantes_y_cargas
from src.ingest_verano_25_3 import ingest_verano_25_3
from src.utils_normalize import save_table
from src.validate_qa import run_qa_checks


def build_gold_base_cursos(
    dim_cursos: pd.DataFrame,
    df_actas_cur: pd.DataFrame,
    df_vac: pd.DataFrame,
    df_forms: pd.DataFrame,
    df_mat253: pd.DataFrame,
    df_sw: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construye la tabla maestra `gold/base_cursos_26_3` (1 fila = 1 curso)
    lista para la siguiente fase de ingeniería de variables y modelado por curso.
    """
    base = dim_cursos.copy()

    # 1. Base 26-2 (vacantes y matriculados desduplicados)
    v262 = (
        df_vac[df_vac["periodo"] == "26-2"]
        .groupby("codcur", as_index=False)
        .agg(
            secciones_26_2=("seccion", "nunique"),
            vacantes_26_2=("vacantes", "sum"),
            matriculados_26_2=("matriculados", "sum"),
        )
    )
    v262["ocupacion_26_2"] = (v262["matriculados_26_2"] / v262["vacantes_26_2"]).round(4)
    base = base.merge(v262, on="codcur", how="left")

    # 2. Estadísticas históricas regulares (22-2 .. último ciclo regular disponible)
    reg = df_actas_cur[~df_actas_cur["es_verano"]].copy()
    reg_stats = (
        reg.groupby("codcur", as_index=False)
        .agg(
            n_ciclos_reg=("periodo", "nunique"),
            mat_reg_prom=("matriculados", "mean"),
            pct_aprob_reg_prom=("pct_aprob", "mean"),
            pct_desa_reg_prom=("pct_desa", "mean"),
            pct_desa_reg_std=("pct_desa", "std"),
            pct_retiro_reg_prom=("pct_retiro", "mean"),
        )
    )
    # Último ciclo regular observado en actas (26-1 hoy; 26-2 automáticamente cuando lleguen actas)
    last_reg_per = reg["periodo_ord"].max()
    reg_last = reg[reg["periodo_ord"] == last_reg_per][
        ["codcur", "periodo", "matriculados", "aprobados", "desaprobados", "pct_aprob", "pct_desa"]
    ].rename(
        columns={
            "periodo": "ultimo_ciclo_actas_reg",
            "matriculados": "mat_ultimo_reg",
            "aprobados": "aprob_ultimo_reg",
            "desaprobados": "desa_ultimo_reg",
            "pct_aprob": "pct_aprob_ultimo_reg",
            "pct_desa": "pct_desa_ultimo_reg",
        }
    )
    base = base.merge(reg_stats, on="codcur", how="left").merge(reg_last, on="codcur", how="left")

    # 3. Verano 24-3
    v243 = df_actas_cur[df_actas_cur["periodo"] == "24-3"][
        ["codcur", "n_secciones", "matriculados", "aprobados", "desaprobados", "pct_desa"]
    ].rename(
        columns={
            "n_secciones": "secciones_24_3",
            "matriculados": "actas_24_3",
            "aprobados": "aprob_24_3",
            "desaprobados": "desa_24_3",
            "pct_desa": "pct_desa_24_3",
        }
    )
    base = base.merge(v243, on="codcur", how="left")

    # 4. Embudo Verano 25-3 (Forms + Vacantes + Snapshot + Actas)
    f_valid = df_forms[df_forms["valido_curso"]].copy()
    f253 = (
        f_valid.groupby("codcur", as_index=False)
        .agg(
            forms_25_3_total=("codigo_uni", "count"),
            forms_25_3_desap=("motivo_grupo", lambda s: (s == "DESAPROBACION").sum()),
            forms_25_3_niv=("motivo_grupo", lambda s: (s == "NIVELACION").sum()),
            forms_25_3_adel=("motivo_grupo", lambda s: (s == "ADELANTO").sum()),
            forms_25_3_reinc=("motivo_grupo", lambda s: (s == "REINCORPORACION").sum()),
        )
    )
    f253["share_desap_25_3"] = (f253["forms_25_3_desap"] / f253["forms_25_3_total"]).round(4)

    vac253 = (
        df_vac[df_vac["periodo"] == "25-3"]
        .groupby("codcur", as_index=False)
        .agg(secciones_25_3=("seccion", "nunique"), vacantes_25_3=("vacantes", "sum"))
    )
    snap253 = (
        df_mat253.groupby("codcur", as_index=False)
        .agg(snapshot_25_3=("codigo_uni", "count"))
    )
    a253 = df_actas_cur[df_actas_cur["periodo"] == "25-3"][
        ["codcur", "matriculados", "aprobados", "desaprobados", "pct_desa", "mat_i1", "mat_i2", "mat_i3"]
    ].rename(
        columns={
            "matriculados": "actas_25_3",
            "aprobados": "aprob_25_3",
            "desaprobados": "desa_25_3",
            "pct_desa": "pct_desa_25_3",
            "mat_i1": "actas_25_3_i1",
            "mat_i2": "actas_25_3_i2",
            "mat_i3": "actas_25_3_i3",
        }
    )

    # 5. Sondeo Software 25-3
    sw253 = (
        df_sw.groupby("codcur", as_index=False)
        .agg(votos_sondeo_sw_25_3=("codigo_uni", "count"))
    )

    for df_part in [f253, vac253, snap253, a253, sw253]:
        base = base.merge(df_part, on="codcur", how="left")

    base["censurado_25_3"] = base["actas_25_3"] >= base["vacantes_25_3"]
    base["conv_forms_a_actas_25_3"] = (base["actas_25_3"] / base["forms_25_3_total"]).round(4)

    return base.sort_values(["arquetipo_verano", "codcur"]).reset_index(drop=True)


def main() -> None:
    t0 = time.perf_counter()
    print("=== FIIS-UNI Pipeline ETL — Limpieza y Normalización ===")

    # 1. Actas DIRCE (todos los periodos disponibles)
    df_actas_sec, df_actas_cur = ingest_dirce_actas()
    print(
        f"[1/5] Actas DIRCE: {len(df_actas_sec):,} filas sección | "
        f"{len(df_actas_cur):,} filas curso-periodo | periodos={sorted(df_actas_cur['periodo'].unique())}"
    )

    # 2. Vacantes, cargas horarias y resúmenes por especialidad
    vac_tables = ingest_vacantes_y_cargas()
    print(
        f"[2/5] Vacantes & Cargas: {len(vac_tables['fact_vacantes_seccion']):,} secciones | "
        f"{len(vac_tables['fact_horarios']):,} bloques horarios | "
        f"{len(vac_tables['qa_duplicados_26_2'])} duplicados 26-2 removidos"
    )

    # 3. Embudo Verano 25-3
    verano_tables, unparsed_mat = ingest_verano_25_3()
    print(
        f"[3/5] Verano 25-3: {len(verano_tables['fact_verano_solicitudes_25_3']):,} solicitudes Forms | "
        f"{len(verano_tables['fact_verano_matriculados_25_3']):,} matrículas snapshot (unparsed={len(unparsed_mat)}) | "
        f"{len(verano_tables['fact_verano_prioridad_25_3']):,} filas prioridad | "
        f"{len(verano_tables['fact_sondeo_sw_25_3']):,} votos Sondeo SW"
    )

    # 4. Planes PDF + catálogo maestro `dim_cursos` + cargas docentes + archivos futuros
    planes_tables = ingest_planes_estudio()
    df_planes = planes_tables["dim_planes_estudio"]
    df_equiv = planes_tables["dim_equivalencias"]
    df_corr_pl = planes_tables["qa_correcciones_planes"]
    dim_cursos = build_dim_cursos(
        df_actas_cur,
        vac_tables["fact_vacantes_seccion"],
        df_planes=df_planes,
        df_equiv=df_equiv,
    )
    doc_tables = ingest_cargas_docentes(df_actas_sec=df_actas_sec)
    futuros = ingest_futuros_26_3()
    mat_pdf_res = ingest_matricula_pdf_26_2(df_vac=vac_tables["fact_vacantes_seccion"])
    mat_pdf_tables = {k: v for k, v in mat_pdf_res["tables"].items() if not v.empty}
    mat_pdf_qa = mat_pdf_res["qa"]
    df_cd = doc_tables["fact_carga_docentes"]
    df_da = doc_tables["fact_docente_seccion_actas"]
    df_da_esp = doc_tables["fact_docente_seccion_esp_actas"]
    print(
        f"[4/5] Catálogo `dim_cursos`: {len(dim_cursos):,} cursos | "
        f"Planes PDF: {len(df_planes)} filas ({len(df_equiv)} equiv., {len(df_corr_pl)} corr.) | "
        f"Docentes: {len(df_cd):,} secciones ({df_cd['docente_id'].nunique() if not df_cd.empty else 0} profs), "
        f"{len(df_da):,} cruces actas, {len(df_da_esp):,} cruces esp×secc | "
        f"Mat. PDF 26-2: {mat_pdf_qa.get('alumnos_unicos', 0):,} alum. ({mat_pdf_qa.get('matriculas_curso_total', 0):,} mat., QA {mat_pdf_qa.get('passed', 0)}/{mat_pdf_qa.get('total_checks', 0)}) | "
        f"futuros={list(futuros.keys())}"
    )

    # 5. Consolidar todas las tablas Silver + Gold
    all_silver: dict[str, pd.DataFrame] = {
        "dim_cursos": dim_cursos,
        **planes_tables,
        "fact_actas_seccion": df_actas_sec,
        "fact_actas_curso": df_actas_cur,
        **vac_tables,
        **verano_tables,
        **doc_tables,
        **mat_pdf_tables,
        **futuros,
    }
    for name, df in all_silver.items():
        save_table(df, name, out_dir=config.SILVER_DIR)

    gold_base = build_gold_base_cursos(
        dim_cursos=dim_cursos,
        df_actas_cur=df_actas_cur,
        df_vac=vac_tables["fact_vacantes_seccion"],
        df_forms=verano_tables["fact_verano_solicitudes_25_3"],
        df_mat253=verano_tables["fact_verano_matriculados_25_3"],
        df_sw=verano_tables["fact_sondeo_sw_25_3"],
    )
    save_table(gold_base, "base_cursos_26_3", out_dir=config.DATA_DIR / "gold")

    # 6. QA automático
    qa = run_qa_checks(all_silver, unparsed_mat_25_3=unparsed_mat)
    elapsed = time.perf_counter() - t0
    print(
        f"[5/5] QA finalizado en {elapsed:.2f}s -> "
        f"{qa['passed']}/{qa['total_checks']} PASS | Estado={qa['estado_datos']}"
    )
    for chk in qa["checks"]:
        mark = "OK  " if chk["status"] == "PASS" else "FAIL"
        print(f"  [{mark}] {chk['check']}: {chk['actual']} (esperado: {chk['expected']}) {chk['note']}")


if __name__ == "__main__":
    main()
