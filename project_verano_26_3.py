"""Proyección de secciones a abrir para Verano 2026-3 a partir del avance del Sondeo 26-3,
con desagregación **Global + por Especialidad (`I1`, `I2`, `I3`, `I4`)**.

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
- `outputs/proyeccion_26_3/proyeccion_secciones_26_3_especialidad.csv` (+ `.parquet`)
- `outputs/proyeccion_26_3/resumen_proyeccion_26_3.md`

Uso:
    .venv\\Scripts\\python.exe project_verano_26_3.py
"""

from __future__ import annotations

import math
import re
from collections import Counter

import pandas as pd

import config
from src.utils_normalize import allocate_int_by_shares, infer_course_specialty_shares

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
    para el Escenario 1 (Óptimo para completar secciones).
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

    n_secc_con_adel = math.ceil(adm / cap_prom) if adm > 0 else 0
    n_secc_con_adel = min(n_secc_con_adel, k_tot)
    return k_tot, base + adm, pct, n_secc_con_adel


def _build_exclusive_course_map(df_planes: pd.DataFrame) -> dict[str, str]:
    """Mapa de cursos que pertenecen a UNA sola especialidad (plan 2026 + prefijo exclusivo)."""
    excl: dict[str, str] = {}
    if not df_planes.empty:
        # I4 solo hasta ciclo 3 para 26-3
        pl_filt = df_planes[
            (df_planes["especialidad"] != "I4")
            | (df_planes["ciclo"].notna() & (df_planes["ciclo"] <= 3))
        ]
        by_cur = pl_filt.groupby("codcur")["especialidad"].unique()
        for cod, esps in by_cur.items():
            if len(esps) == 1:
                excl[str(cod)] = str(esps[0])
    return excl


def _exclusive_from_prefix(codcur: str) -> str | None:
    m = re.match(r"^([A-Z]+)", str(codcur).upper())
    pref = m.group(1) if m else ""
    if pref == "SW":
        return "I3"
    if pref == "IA":
        return "I4"
    if pref == "PA":
        return "I1"
    if pref in {"ST", "EE"}:
        return "I2"
    return None


def _infer_student_specialties(
    df_s: pd.DataFrame,
    df_planes: pd.DataFrame,
    sw253_emails: set[str],
    est_shares_map: dict[str, dict[str, float]],
) -> tuple[pd.DataFrame, dict[str, int], int]:
    """
    Infiere especialidad por alumno (`email`):
      1. Match directo por email con `fact_sondeo_sw_25_3` -> `I3`.
      2. Curso exclusivo de una sola especialidad en `dim_planes_estudio` (o prefijo exclusivo).
      3. Resto: se deja `esp_inferida = None` para repartir proporcionalmente por `share_i1..i4` del curso.
    """
    excl_map = _build_exclusive_course_map(df_planes)
    email_esp: dict[str, str] = {}
    email_method: dict[str, str] = {}
    n_conflicts = 0

    for email, grp in df_s.groupby("email"):
        em = str(email).strip().lower()
        if em in sw253_emails:
            email_esp[em] = "I3"
            email_method[em] = "match_sondeo_sw_25_3"
            continue

        votes: list[str] = []
        for _, r in grp.iterrows():
            c = str(r["codcur"])
            cand = excl_map.get(c)
            if cand is None:
                cand = _exclusive_from_prefix(c)
            if cand is not None:
                votes.append(cand)
        if votes:
            uniq = set(votes)
            if len(uniq) == 1:
                email_esp[em] = votes[0]
                email_method[em] = "curso_exclusivo"
            else:
                # Conflicto entre cursos exclusivos: elegir mayoría / mayor peso en 26-2
                cnt = Counter(votes)
                top = cnt.most_common()
                if len(top) >= 2 and top[0][1] == top[1][1]:
                    # Desempate: especialidad con mayor share agregado en los cursos elegidos
                    sc = {e: 0.0 for e in uniq}
                    for _, r in grp.iterrows():
                        sh = est_shares_map.get(str(r["codcur"]), {})
                        for e in uniq:
                            sc[e] += float(sh.get(e, 0.0))
                    winner = max(uniq, key=lambda e: (sc[e], e))
                else:
                    winner = top[0][0]
                email_esp[em] = winner
                email_method[em] = "curso_exclusivo_desempate"
                n_conflicts += 1
        else:
            email_esp[em] = ""
            email_method[em] = "proporcional_share_curso"

    out = df_s.copy()
    out["esp_inferida"] = out["email"].map(lambda e: email_esp.get(str(e).strip().lower(), ""))
    out["metodo_esp"] = out["email"].map(lambda e: email_method.get(str(e).strip().lower(), "proporcional_share_curso"))
    method_counts = dict(Counter(email_method.values()))
    return out, method_counts, n_conflicts


def _split_motivo_by_esp(
    grp_m: pd.DataFrame,
    course_shares: dict[str, float],
    keys: tuple[str, ...] = config.ESPECIALIDADES,
) -> dict[str, int]:
    """
    Reparte exactamente `len(grp_m)` solicitudes de un (curso, motivo) entre `I1..I4`:
    - Las solicitudes con `esp_inferida` conocida se asignan directamente (100% exactas).
    - Las restantes (cursos comunes sin marca de carrera) se reparten por `course_shares`.
    """
    known = {k: 0 for k in keys}
    unknown_cnt = 0
    for val in grp_m["esp_inferida"]:
        if val in known:
            known[val] += 1
        else:
            unknown_cnt += 1
    if unknown_cnt > 0:
        alloc_u = allocate_int_by_shares(unknown_cnt, course_shares, keys)
        for k in keys:
            known[k] += alloc_u[k]
    return known


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sondeo_path = config.SILVER_DIR / "fact_sondeo_26_3.parquet"
    if not sondeo_path.exists():
        raise FileNotFoundError(
            "No se encontró `data/silver/fact_sondeo_26_3.parquet`. Ejecuta primero `run_etl.py`."
        )

    df_s = pd.read_parquet(sondeo_path)
    dim = pd.read_parquet(config.SILVER_DIR / "dim_cursos.parquet")
    df_planes = (
        pd.read_parquet(config.SILVER_DIR / "dim_planes_estudio.parquet")
        if (config.SILVER_DIR / "dim_planes_estudio.parquet").exists()
        else pd.DataFrame()
    )
    sw253_path = config.SILVER_DIR / "fact_sondeo_sw_25_3.parquet"
    sw253_emails: set[str] = set()
    if sw253_path.exists():
        sw253 = pd.read_parquet(sw253_path)
        if "email" in sw253.columns:
            sw253_emails = {str(e).strip().lower() for e in sw253["email"].dropna()}

    est_262 = pd.read_csv(config.BASE_DIR / "outputs" / "estimado_26_2" / "estimado_actas_2026_2.csv")
    df_res_esp = pd.read_parquet(config.SILVER_DIR / "dim_resumen_especialidad.parquet")
    esp_pop = (
        df_res_esp[df_res_esp["periodo"] == "26-2"]
        .set_index("especialidad")["total_alumnos_unicos"]
        .to_dict()
    )
    pop_weights = {
        e: float(esp_pop.get(e, d)) for e, d in [("I1", 756.0), ("I2", 859.0), ("I3", 213.0), ("I4", 26.0)]
    }

    # Mapa de shares limpios desde estimado 26-2 (fallback inferido si curso no dictó en 26-2)
    est_shares_map: dict[str, dict[str, float]] = {}
    est_desa_esp_map: dict[tuple[str, str], int] = {}
    for _, er in est_262.iterrows():
        c = str(er["codcur"])
        if "share_i1" in er and pd.notna(er.get("share_i1")):
            est_shares_map[c] = {
                "I1": float(er["share_i1"]),
                "I2": float(er["share_i2"]),
                "I3": float(er["share_i3"]),
                "I4": float(er["share_i4"]),
            }
        for e in config.ESPECIALIDADES:
            el = e.lower()
            if f"est_desa_{el}" in er and pd.notna(er.get(f"est_desa_{el}")):
                est_desa_esp_map[(e, c)] = int(er[f"est_desa_{el}"])

    # Inferir especialidad por alumno
    df_s_esp, method_counts, n_conflicts = _infer_student_specialties(
        df_s, df_planes, sw253_emails, est_shares_map
    )

    dim_names = dim.set_index("codcur")["nombre_norm"].to_dict()
    dim_dept = dim.set_index("codcur")["departamento"].to_dict()
    est_map = est_262.set_index("codcur")[
        ["matriculados_26_2", "est_desaprobados_p50", "est_pct_desa"]
    ].to_dict("index")

    esps = config.ESPECIALIDADES
    rows: list[dict[str, object]] = []
    esp_rows: list[dict[str, object]] = []

    for cod_obj, grp in df_s_esp.groupby("codcur"):
        cod = str(cod_obj)
        cod_raw = str(grp["codcur_raw"].iloc[0])
        ciclo_med = grp["ciclo_form"].median()
        n_tot = int(len(grp))
        n_ev = int(grp["tiene_evidencia"].sum())

        # Shares fallback para los alumnos sin especialidad inferida en este curso
        if cod in est_shares_map:
            c_shares = est_shares_map[cod]
        else:
            c_shares = infer_course_specialty_shares(
                codcur=cod,
                hist_shares={},
                planes_df=df_planes,
                pop_weights=pop_weights,
                max_ciclo_by_esp={"I4": 3},
                keys=esps,
            )

        # Repartir cada motivo por especialidad garantizando sum(I1..I4) == total exacto
        mot_by_esp: dict[str, dict[str, int]] = {}
        for mg in ("DESAPROBACION", "POSIBLE_DESAP_26_2", "NIVELACION", "ADELANTO"):
            sub_m = grp[grp["motivo_grupo"] == mg]
            mot_by_esp[mg] = _split_motivo_by_esp(sub_m, c_shares, esps)

        n_des = sum(mot_by_esp["DESAPROBACION"].values())
        n_pos = sum(mot_by_esp["POSIBLE_DESAP_26_2"].values())
        n_niv = sum(mot_by_esp["NIVELACION"].values())
        n_ade = sum(mot_by_esp["ADELANTO"].values())

        base = float(n_des + n_pos + n_niv)
        sec_1, dem_1, pct_opt, n_sec_adel_1 = calc_adelanto_optimo(base, float(n_ade))
        sec_2 = calc_secciones(base)
        dem_3 = base + float(n_ade)
        sec_3 = calc_secciones(dem_3)

        eff_base = CONV_DESAP * n_des + CONV_POSIBLE * n_pos + CONV_NIV * n_niv
        eff_3 = eff_base + CONV_ADEL * n_ade

        einfo = est_map.get(cod, {})
        mat_262 = int(einfo["matriculados_26_2"]) if "matriculados_26_2" in einfo and pd.notna(einfo["matriculados_26_2"]) else 0
        est_desa_262 = int(einfo["est_desaprobados_p50"]) if "est_desaprobados_p50" in einfo and pd.notna(einfo["est_desaprobados_p50"]) else 0
        brecha_desa = est_desa_262 - (n_des + n_pos)
        nombre = dim_names.get(cod, cod_raw) or cod_raw

        # Conteos por especialidad en el sondeo y en Esc. 1 (óptimo)
        sondeo_e = {
            e: (
                mot_by_esp["DESAPROBACION"][e]
                + mot_by_esp["POSIBLE_DESAP_26_2"][e]
                + mot_by_esp["NIVELACION"][e]
                + mot_by_esp["ADELANTO"][e]
            )
            for e in esps
        }
        base_e = {
            e: (
                mot_by_esp["DESAPROBACION"][e]
                + mot_by_esp["POSIBLE_DESAP_26_2"][e]
                + mot_by_esp["NIVELACION"][e]
            )
            for e in esps
        }
        adel_e = mot_by_esp["ADELANTO"]

        # Repartir adelantos admitidos en Esc. 1 proporcionalmente a adel_e
        adm_adel_tot = max(0, int(round(dem_1 - base))) if sec_1 > 0 else 0
        adm_adel_e = allocate_int_by_shares(adm_adel_tot, {e: float(adel_e[e]) for e in esps}, esps) if adm_adel_tot > 0 else {e: 0 for e in esps}
        alum_opt_e = {e: (base_e[e] + adm_adel_e[e]) if sec_1 > 0 else 0 for e in esps}
        alum_e2_e = {e: base_e[e] if sec_2 > 0 else 0 for e in esps}
        alum_e3_e = {e: sondeo_e[e] if sec_3 > 0 else 0 for e in esps}

        row: dict[str, object] = {
            "codcur": cod_raw if "/" in cod_raw else cod,
            "nombre_curso": nombre,
            "ciclo_sondeo": int(round(ciclo_med)) if pd.notna(ciclo_med) else None,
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
            # Desglose por especialidad (sondeo y Esc. 1)
            "sondeo_total": n_tot,
            "sondeo_i1": sondeo_e["I1"],
            "sondeo_i2": sondeo_e["I2"],
            "sondeo_i3": sondeo_e["I3"],
            "sondeo_i4": sondeo_e["I4"],
            "alum_opt_i1": alum_opt_e["I1"],
            "alum_opt_i2": alum_opt_e["I2"],
            "alum_opt_i3": alum_opt_e["I3"],
            "alum_opt_i4": alum_opt_e["I4"],
            # Desglose de motivos en el sondeo limpio
            "n_desap": n_des,
            "n_posible_desa_26_2": n_pos,
            "n_nivelacion": n_niv,
            "n_adelanto": n_ade,
            "n_con_evidencia": n_ev,
            # Conversión esperada (referencia 25-3)
            "eff_sin_adel": round(eff_base, 1),
            "eff_todo_adel": round(eff_3, 1),
            "secc_eff_todo_adel": calc_secciones(eff_3),
            # Contraste con estimado 26-2
            "mat_26_2": mat_262,
            "est_desa_26_2_p50": est_desa_262,
            "brecha_desa_26_2": brecha_desa,
        }
        rows.append(row)

        for e in esps:
            if sondeo_e[e] == 0 and est_desa_esp_map.get((e, cod), 0) == 0:
                continue
            esp_rows.append(
                {
                    "especialidad": e,
                    "codcur": cod_raw if "/" in cod_raw else cod,
                    "nombre_curso": nombre,
                    "sondeo_total": sondeo_e[e],
                    "n_desap": mot_by_esp["DESAPROBACION"][e],
                    "n_posible_desa_26_2": mot_by_esp["POSIBLE_DESAP_26_2"][e],
                    "n_nivelacion": mot_by_esp["NIVELACION"][e],
                    "n_adelanto": adel_e[e],
                    "alum_esc1_optimo": alum_opt_e[e],
                    "alum_esc2_sin_adel": alum_e2_e[e],
                    "alum_esc3_todo_adel": alum_e3_e[e],
                    "est_desa_26_2_p50": est_desa_esp_map.get((e, cod), 0),
                }
            )

    df_out = (
        pd.DataFrame(rows)
        .sort_values(["secc_esc1_optimo", "alum_esc3_todo_adel"], ascending=[False, False])
        .reset_index(drop=True)
    )
    df_out_esp = (
        pd.DataFrame(esp_rows)
        .sort_values(["especialidad", "sondeo_total", "codcur"], ascending=[True, False, True])
        .reset_index(drop=True)
    )

    df_out.to_csv(OUT_DIR / "proyeccion_secciones_26_3.csv", index=False, encoding="utf-8-sig")
    df_out.to_parquet(OUT_DIR / "proyeccion_secciones_26_3.parquet", index=False)
    df_out_esp.to_csv(OUT_DIR / "proyeccion_secciones_26_3_especialidad.csv", index=False, encoding="utf-8-sig")
    df_out_esp.to_parquet(OUT_DIR / "proyeccion_secciones_26_3_especialidad.parquet", index=False)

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
        f"- **Inferencia de especialidad por alumno (`email`):** `{method_counts}` (`conflictos entre cursos exclusivos={n_conflicts}`).",
        "",
        "## 2. Resumen Comparativo de los 3 Escenarios (Global)",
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
        "## 2b. Desglose Global vs. por Especialidad (`I1..I4`)",
        "",
        "| Especialidad | Sondeo total | `Desap` | `Pos.26-2` | `Niv` | `Adel` | Alum. Esc.1 (`Ópt.`) | Alum. Esc.2 (`0%`) | Alum. Esc.3 (`100%`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in esps:
        sub_e = df_out_esp[df_out_esp["especialidad"] == e]
        lines.append(
            f"| **`{e}`** | {int(sub_e['sondeo_total'].sum())} | {int(sub_e['n_desap'].sum())} | "
            f"{int(sub_e['n_posible_desa_26_2'].sum())} | {int(sub_e['n_nivelacion'].sum())} | "
            f"{int(sub_e['n_adelanto'].sum())} | **{int(sub_e['alum_esc1_optimo'].sum())}** | "
            f"{int(sub_e['alum_esc2_sin_adel'].sum())} | {int(sub_e['alum_esc3_todo_adel'].sum())} |"
        )
    lines.append(
        f"| **GLOBAL** | **{tot_sol}** | **{tot_des}** | **{tot_pos}** | **{tot_niv}** | **{tot_ade}** | "
        f"**{s1[2]}** | **{s2[2]}** | **{s3[2]}** |"
    )

    lines.extend([
        "",
        "## 3. Detalle por Curso (Todos los que abren en al menos 1 escenario)",
        "",
        "| Curso | Nombre | `I1/I2/I3/I4` | `Desap` | `Pos.26-2` | `Niv` | `Adel` | **Esc.1 (`Ópt.`)** | `% Adel Ópt.` | Secc. c/Adel | **Esc.2 (`0%`)** | **Esc.3 (`100%`)** | `Est.Desa 26-2` |",
        "|---|---|---:|---:|---:|---:|---:|:---:|---:|:---:|:---:|:---:|---:|",
    ])

    abren_alguno = df_out[df_out["secc_esc3_todo_adel"] > 0].copy()
    for _, r in abren_alguno.iterrows():
        mix = f"{int(r['sondeo_i1'])}/{int(r['sondeo_i2'])}/{int(r['sondeo_i3'])}/{int(r['sondeo_i4'])}"
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:45]} | `{mix}` | {int(r['n_desap'])} | {int(r['n_posible_desa_26_2'])} | "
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
        "| Curso | Nombre | `I1/I2/I3/I4` | Total `Esc.3` | `Desap+Pos` | `Niv` | `Adel` | `Est.Desa 26-2` | Observación |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for _, r in marg.iterrows():
        mix = f"{int(r['sondeo_i1'])}/{int(r['sondeo_i2'])}/{int(r['sondeo_i3'])}/{int(r['sondeo_i4'])}"
        obs = "⚠️ Podría cruzar 20 al cerrar 26-2" if int(r["est_desa_26_2_p50"]) > (int(r["n_desap"]) + int(r["n_posible_desa_26_2"])) + 8 else "Monitorear cierre de sondeo"
        lines.append(
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:45]} | `{mix}` | {int(r['alum_esc3_todo_adel'])} | "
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
            f"| `{r['codcur']}` | {str(r['nombre_curso'])[:45]} | {int(r['n_desap'])+int(r['n_posible_desa_26_2'])} | "
            f"**{int(r['est_desa_26_2_p50'])}** | **+{int(r['brecha_desa_26_2'])}** |"
        )

    (OUT_DIR / "resumen_proyeccion_26_3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Proyección 26-3 lista: {len(df_out)} cursos | {len(df_out_esp)} filas especialidad | conflictos_esp={n_conflicts}")
    print(f"Esc.1 Óptimo: {s1[0]} cursos / {s1[1]} secc / {s1[2]} alum | Esc.2: {s2[1]} secc | Esc.3: {s3[1]} secc")
    print(f"Inferencia especialidad: {method_counts}")


if __name__ == "__main__":
    main()
