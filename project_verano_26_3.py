"""Proyección de secciones a abrir para Verano 2026-3 a partir del avance del Sondeo 26-3.

Reglas operativas definidas por coordinación:
- Capacidad promedio objetivo por salón: `35` alumnos.
- Mínimo para abrir una sección: `20` alumnos.
- Umbrales de apertura (`calc_secciones`):
    - `< 20`: `0` secciones.
    - `20..49`: `1` sección.
    - `50..84`: `2` secciones.
    - `85..119`: `3` secciones (`ceil((d - 14) / 35)`).
- Los 3 escenarios de atención a la demanda de **Adelanto**:
    1. **Esc. 1 — Óptimo (completar secciones):** admite la cantidad óptima de adelantos para
       llenar las secciones abiertas a `35` alumnos/salón; además, cuando `base + adelanto`
       cruza el umbral de una sección adicional (ej. `SI405`: `49 base + 2 adel. = 51 → 2 secc.`),
       abre la sección adicional donde **solo 1 salón** absorbe los alumnos en adelanto.
    2. **Esc. 2 — Sin adelanto (`0%`):** solo `Desaprobación + Posible desap. 26-2 + Nivelación`.
    3. **Esc. 3 — Con todos los adelantos (`100%`):** `Base + 100% Adelanto`.

Salidas:
- `outputs/proyeccion_26_3/proyeccion_secciones_26_3.csv` (+ `.parquet`)
- `outputs/proyeccion_26_3/resumen_proyeccion_26_3.md`

Uso:
    .venv\\Scripts\\python.exe project_verano_26_3.py
"""

from __future__ import annotations

import math

import pandas as pd

import config

OUT_DIR = config.BASE_DIR / "outputs" / "proyeccion_26_3"
CAP_PROM = 35
MIN_ABRIR = 20

# Tasas de conversión Forms -> matrícula efectiva (validadas en Verano 25-3)
CONV_DESAP = 0.92
CONV_POSIBLE = 0.85
CONV_NIV = 0.80
CONV_ADEL = 0.65


def calc_secciones(demanda: float, cap_prom: int = CAP_PROM, min_abrir: int = MIN_ABRIR) -> int:
    """
    Calcula cuántas secciones abrir dado un volumen de demanda:
      - `< 20`: 0 secciones.
      - `20..49`: 1 sección.
      - `50..84`: 2 secciones.
      - `85..119`: 3 secciones (en general ceil((d - 14) / 35)).
    """
    if demanda < min_abrir:
        return 0
    return max(1, math.ceil((demanda - (min_abrir - 6)) / cap_prom))


def calc_adelanto_optimo(
    base: float, adel: float, cap_prom: int = CAP_PROM, min_abrir: int = MIN_ABRIR
) -> tuple[int, float, float, int]:
    """
    Calcula secciones, alumnos totales, % de adelanto y # de secciones con adelanto
    para el Escenario 1 (Óptimo para completar secciones):
      - Evalúa `k_tot = calc_secciones(base + adel)`.
      - Si `k_tot == 0`: no abre (`0`).
      - Si `k_tot >= 1`: admite adelantos hasta completar `k_tot * 35` alumnos
        (ej. `SI405`: `49 base + 2 adel = 51` -> `k_tot = 2`, target `70`, admite los `2`
        adelantos -> `2` secciones `[35 base, 14 base + 2 adel]`, donde **solo 1 sección**
        tiene alumnos en adelanto).
    Retorna: (secciones_opt, alumnos_totales_opt, pct_adelanto_opt_0_1, n_secc_con_adel)
    """
    total = base + adel
    k_tot = calc_secciones(total, cap_prom, min_abrir)
    if k_tot == 0:
        return 0, 0.0, 0.0, 0

    if adel <= 0:
        return k_tot, base, 0.0, 0

    target = k_tot * cap_prom
    cupos_libres = max(0.0, target - base)
    adm = min(adel, cupos_libres)
    pct = adm / adel

    # Cuántas secciones contienen adelantos si se llenan primero (k_tot - 1) salones con base
    n_secc_con_adel = math.ceil(adm / cap_prom) if adm > 0 else 0
    n_secc_con_adel = min(n_secc_con_adel, k_tot)
    return k_tot, base + adm, pct, n_secc_con_adel


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sondeo_path = config.SILVER_DIR / "fact_sondeo_26_3.parquet"
    if not sondeo_path.exists():
        raise FileNotFoundError(
            "No se encontró `data/silver/fact_sondeo_26_3.parquet`. Ejecuta primero `run_etl.py`."
        )

    df_s = pd.read_parquet(sondeo_path)
    dim = pd.read_parquet(config.SILVER_DIR / "dim_cursos.parquet")
    est_262 = pd.read_csv(config.BASE_DIR / "outputs" / "estimado_26_2" / "estimado_actas_2026_2.csv")

    agg = (
        df_s.groupby("codcur", as_index=False)
        .agg(
            codcur_raw=("codcur_raw", "first"),
            ciclo_form_med=("ciclo_form", "median"),
            sondeo_total=("email", "count"),
            n_desap=("motivo_grupo", lambda s: int((s == "DESAPROBACION").sum())),
            n_posible_desa=("motivo_grupo", lambda s: int((s == "POSIBLE_DESAP_26_2").sum())),
            n_niv=("motivo_grupo", lambda s: int((s == "NIVELACION").sum())),
            n_adel=("motivo_grupo", lambda s: int((s == "ADELANTO").sum())),
            n_con_evidencia=("tiene_evidencia", "sum"),
        )
    )

    dim_names = dim.set_index("codcur")["nombre_norm"].to_dict()
    dim_dept = dim.set_index("codcur")["departamento"].to_dict()
    est_map = est_262.set_index("codcur")[
        ["matriculados_26_2", "est_desaprobados_p50", "est_pct_desa"]
    ].to_dict("index")

    rows: list[dict[str, object]] = []
    for _, r in agg.iterrows():
        cod = str(r["codcur"])
        cod_raw = str(r["codcur_raw"])
        n_des = int(r["n_desap"])
        n_pos = int(r["n_posible_desa"])
        n_niv = int(r["n_niv"])
        n_ade = int(r["n_adel"])
        n_tot = int(r["sondeo_total"])

        base = float(n_des + n_pos + n_niv)
        # Escenario 1: Óptimo para completar secciones
        sec_1, dem_1, pct_opt, n_sec_adel_1 = calc_adelanto_optimo(base, float(n_ade))
        # Escenario 2: Sin adelanto (0%)
        sec_2 = calc_secciones(base)
        # Escenario 3: Con todos los adelantos (100%)
        dem_3 = base + float(n_ade)
        sec_3 = calc_secciones(dem_3)

        # Referencia realista con conversión validada en 25-3
        eff_base = CONV_DESAP * n_des + CONV_POSIBLE * n_pos + CONV_NIV * n_niv
        eff_3 = eff_base + CONV_ADEL * n_ade

        # Contraste con desaprobados estimados de 26-2
        einfo = est_map.get(cod, {})
        mat_262 = int(einfo["matriculados_26_2"]) if "matriculados_26_2" in einfo and pd.notna(einfo["matriculados_26_2"]) else 0
        est_desa_262 = int(einfo["est_desaprobados_p50"]) if "est_desaprobados_p50" in einfo and pd.notna(einfo["est_desaprobados_p50"]) else 0
        brecha_desa = est_desa_262 - (n_des + n_pos)

        nombre = dim_names.get(cod, cod_raw) or cod_raw

        rows.append(
            {
                "codcur": cod_raw if "/" in cod_raw else cod,
                "nombre_curso": nombre,
                "ciclo_sondeo": int(round(r["ciclo_form_med"])) if pd.notna(r["ciclo_form_med"]) else None,
                "departamento": dim_dept.get(cod, "OTRO"),
                # Resumen ejecutivo: 3 escenarios
                "secc_esc1_optimo": sec_1,
                "alum_esc1_optimo": int(round(dem_1)),
                "pct_adel_optimo": round(pct_opt * 100.0, 1),
                "secc_con_adel_opt": n_sec_adel_1,
                "secc_esc2_sin_adel": sec_2,
                "alum_esc2_sin_adel": int(round(base)),
                "secc_esc3_todo_adel": sec_3,
                "alum_esc3_todo_adel": int(round(dem_3)),
                # Desglose de motivos en el sondeo limpio
                "sondeo_total": n_tot,
                "n_desap": n_des,
                "n_posible_desa_26_2": n_pos,
                "n_nivelacion": n_niv,
                "n_adelanto": n_ade,
                "n_con_evidencia": int(r["n_con_evidencia"]),
                # Conversión esperada (referencia 25-3)
                "eff_sin_adel": round(eff_base, 1),
                "eff_todo_adel": round(eff_3, 1),
                "secc_eff_todo_adel": calc_secciones(eff_3),
                # Contraste con estimado 26-2
                "mat_26_2": mat_262,
                "est_desa_26_2_p50": est_desa_262,
                "brecha_desa_26_2": brecha_desa,
            }
        )

    df_out = (
        pd.DataFrame(rows)
        .sort_values(["secc_esc1_optimo", "alum_esc3_todo_adel"], ascending=[False, False])
        .reset_index(drop=True)
    )
    df_out.to_csv(OUT_DIR / "proyeccion_secciones_26_3.csv", index=False, encoding="utf-8-sig")
    df_out.to_parquet(OUT_DIR / "proyeccion_secciones_26_3.parquet", index=False)

    tot_alumnos_unicos = int(df_s["email"].nunique())
    tot_sol = int(len(df_s))
    tot_des = int(df_out["n_desap"].sum())
    tot_pos = int(df_out["n_posible_desa_26_2"].sum())
    tot_niv = int(df_out["n_nivelacion"].sum())
    tot_ade = int(df_out["n_adelanto"].sum())
    tot_ev = int((df_s.drop_duplicates("email")["tiene_evidencia"]).sum())
    ts_min = df_s["timestamp"].min()
    ts_max = df_s["timestamp"].max()

    def _scen_summary(sec_col: str, alum_col: str) -> tuple[int, int, int, float]:
        abiertos = df_out[df_out[sec_col] > 0]
        n_cur = int(len(abiertos))
        n_sec = int(abiertos[sec_col].sum())
        n_alu = int(abiertos[alum_col].sum())
        avg = (n_alu / n_sec) if n_sec > 0 else 0.0
        return n_cur, n_sec, n_alu, avg

    s1 = _scen_summary("secc_esc1_optimo", "alum_esc1_optimo")
    s2 = _scen_summary("secc_esc2_sin_adel", "alum_esc2_sin_adel")
    s3 = _scen_summary("secc_esc3_todo_adel", "alum_esc3_todo_adel")

    lines = [
        "# Proyección de Secciones — Verano `2026-3` (Avance de Sondeo)",
        "",
        f"> **Fuente:** `inputs_futuros/Sondeo Verano 26-3 (respuestas).xlsx` (`{ts_min:%d/%m/%Y %H:%M}` → `{ts_max:%d/%m/%Y %H:%M}`).  ",
        f"> **Reglas operativas:** Capacidad objetivo **`{CAP_PROM}` alumnos/salón** | Mínimo para abrir: **`{MIN_ABRIR}` alumnos** | Umbral 2da sección: **`50` alumnos** (`ceil((d - 14) / 35)`).  ",
        f"> **Nota:** Es un **avance parcial** (`{tot_alumnos_unicos}` alumnos únicos vs. `948` en el cierre de Forms `25-3` ≈ `{tot_alumnos_unicos/948*100:.0f}%` de avance).",
        "",
        "## 1. Limpieza del Nuevo Formato Ramificado (51 columnas)",
        "",
        f"- **Estructura detectada:** Google Forms ramificado en 2 bloques × 10 ciclos (`cols 4..23` para Rama 1, `cols 25..44` para Rama 2, `col 50` evidencia Drive; `cols 45..49` vacías legacy).",
        f"- **Alumnos únicos limpios:** `{tot_alumnos_unicos}` (`15` envíos duplicados removidos conservando el más reciente por correo).",
        f"- **Solicitudes limpias:** `{tot_sol}` (`{df_out['codcur'].nunique()}` cursos solicitados; duplicados de mismo curso y excesos `>2` cursos depurados por prioridad).",
        f"- **Desglose por motivo:** Nivelación **`{tot_niv}`** (`{tot_niv/tot_sol*100:.1f}%`) | Desaprobación **`{tot_des}`** (`{tot_des/tot_sol*100:.1f}%`) | Posible desap. `26-2` **`{tot_pos}`** (`{tot_pos/tot_sol*100:.1f}%`) | Adelanto **`{tot_ade}`** (`{tot_ade/tot_sol*100:.1f}%`).",
        f"- **Evidencia adjunta en Drive:** `{tot_ev}` estudiantes únicos adjuntaron sustento.",
        "",
        "## 2. Resumen Comparativo de los 3 Escenarios",
        "",
        "| Escenario | Cursos abiertos | Secciones totales | Alumnos atendidos (en cursos abiertos) | Promedio alum./salón |",
        "|---|---:|---:|---:|---:|",
        f"| **Esc. 1 — Óptimo (completar secciones)** | **{s1[0]}** | **{s1[1]}** | **{s1[2]}** | **{s1[3]:.1f}** |",
        f"| **Esc. 2 — Sin adelanto (`0%`)** | {s2[0]} | {s2[1]} | {s2[2]} | {s2[3]:.1f} |",
        f"| **Esc. 3 — Con todos los adelantos (`100%`)** | {s3[0]} | {s3[1]} | {s3[2]} | {s3[3]:.1f} |",
        "",
        "> **Referencia con tasas reales de conversión `25-3` (`0.92` desap., `0.85` pos. desap., `0.80` niv., `0.65` adel.):** "
        f"con `100%` adelanto abrirían `{int((df_out['secc_eff_todo_adel']>0).sum())}` cursos (`{int(df_out['secc_eff_todo_adel'].sum())}` secciones) — útil como cota conservadora contra no-show.",
        "",
        "## 3. Detalle por Curso (Todos los que abren en al menos 1 escenario)",
        "",
        "| Curso | Nombre | `Desap` | `Pos.26-2` | `Niv` | `Adel` | **Esc.1 (`Ópt.`)** | `% Adel Ópt.` | Secc. c/Adel | **Esc.2 (`0%`)** | **Esc.3 (`100%`)** | `Est.Desa 26-2` |",
        "|---|---|---:|---:|---:|---:|:---:|---:|:---:|:---:|:---:|---:|",
    ]

    abren_alguno = df_out[df_out["secc_esc3_todo_adel"] > 0].copy()
    for _, r in abren_alguno.iterrows():
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:45]} | {int(r['n_desap'])} | {int(r['n_posible_desa_26_2'])} | "
            f"{int(r['n_nivelacion'])} | {int(r['n_adelanto'])} | "
            f"**{int(r['secc_esc1_optimo'])}** ({int(r['alum_esc1_optimo'])}) | "
            f"{r['pct_adel_optimo']:.0f}% | "
            f"{int(r['secc_con_adel_opt'])}/{int(r['secc_esc1_optimo'])} | "
            f"{int(r['secc_esc2_sin_adel'])} ({int(r['alum_esc2_sin_adel'])}) | "
            f"{int(r['secc_esc3_todo_adel'])} ({int(r['alum_esc3_todo_adel'])}) | "
            f"{int(r['est_desa_26_2_p50'])} |"
        )

    marg = df_out[(df_out["alum_esc3_todo_adel"] >= 15) & (df_out["alum_esc3_todo_adel"] < MIN_ABRIR)].sort_values(
        "alum_esc3_todo_adel", ascending=False
    )
    lines.extend([
        "",
        f"## 4. Cursos en Zona Marginal (`15–19` solicitudes en Esc. 3 — `{len(marg)}` cursos)",
        "",
        "| Curso | Nombre | Total `Esc.3` | `Desap+Pos` | `Niv` | `Adel` | `Est.Desa 26-2` | Observación |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for _, r in marg.iterrows():
        obs = "⚠️ Podría cruzar 20 al cerrar 26-2" if int(r["est_desa_26_2_p50"]) > (int(r["n_desap"]) + int(r["n_posible_desa_26_2"])) + 8 else "Monitorear cierre de sondeo"
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:45]} | {int(r['alum_esc3_todo_adel'])} | "
            f"{int(r['n_desap'])+int(r['n_posible_desa_26_2'])} | {int(r['n_nivelacion'])} | {int(r['n_adelanto'])} | "
            f"{int(r['est_desa_26_2_p50'])} | {obs} |"
        )

    brechas = df_out[df_out["brecha_desa_26_2"] >= 20].sort_values("brecha_desa_26_2", ascending=False).head(10)
    lines.extend([
        "",
        "## 5. Alerta: Cursos con Subregistro de Desaprobados `26-2` en el Avance del Sondeo",
        "",
        "| Curso | Nombre | `Desap+Pos` en sondeo | `Est.Desa 26-2 P50` | Brecha faltante |",
        "|---|---|---:|---:|---:|",
    ])
    for _, r in brechas.iterrows():
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:32]} | {int(r['n_desap'])+int(r['n_posible_desa_26_2'])} | "
            f"**{int(r['est_desa_26_2_p50'])}** | **+{int(r['brecha_desa_26_2'])}** |"
        )

    (OUT_DIR / "resumen_proyeccion_26_3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
