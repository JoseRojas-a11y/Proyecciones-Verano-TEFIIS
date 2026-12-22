"""Motor estructural de predicción por curso para ciclos de nivelación (Verano FIIS-UNI).

Diseñado para ejecutarse de forma libre de fuga temporal (*leak-free*):
- Para validar `25-3`: solo recibe datos `<= 25-2` (+ verano `24-3`).
- Para proyectar `26-3`: recibe datos `<= 26-2` (+ veranos `24-3`, `25-3`).

Cada curso recibe una ecuación acorde a su arquetipo empírico (`A..F`), separando:
- `pred_demanda_bruta`: demanda potencial no censurada (comparable a Forms / Sondeo).
- `pred_matriculados_cap`: matrícula efectiva esperada dada la capacidad de vacantes.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

import config
from src.utils_normalize import periodo_sort_key


# Priors estructurales por arquetipo (calibrados a partir de literatura/reglas FIIS
# sin usar el target del periodo evaluado en el backtest ciego).
ARCHETYPE_PARAMS = {
    "A_DESAPROBACION": {
        "alpha_desap": 0.68,     # fracción de desaprobados del ciclo previo que intentan en verano
        "beta_retiro": 0.45,     # fracción de retirados que intentan en verano
        "gamma_rezago": 0.08,    # fracción de desaprobados de t-2 aún rezagados
        "theta_hab": 0.03,       # propensión baja de habilitados/adelanto
        "delta_sat": 4.0,        # bonus si el curso estuvo >=95% lleno en ciclo regular
        "z_sigma": 0.18,         # incertidumbre relativa para banda P10/P90
    },
    "B_HIBRIDO": {
        "alpha_desap": 0.62,
        "beta_retiro": 0.40,
        "gamma_rezago": 0.07,
        "theta_hab": 0.34,       # flujo fuerte de nivelación y adelanto
        "delta_sat": 6.0,
        "z_sigma": 0.22,
    },
    "C_NIVELACION_ADELANTO": {
        "alpha_desap": 0.50,
        "beta_retiro": 0.35,
        "gamma_rezago": 0.05,
        "theta_hab": 0.62,       # motor dominante: alumnos habilitados/adelanto
        "delta_sat": 8.0,
        "z_sigma": 0.25,
    },
    "D_INTERMITENTE": {
        "alpha_desap": 0.52,
        "beta_retiro": 0.30,
        "gamma_rezago": 0.04,
        "theta_hab": 0.22,
        "delta_sat": 5.0,
        "z_sigma": 0.30,
    },
    "E_EMERGENTE": {
        "alpha_desap": 0.45,
        "beta_retiro": 0.25,
        "gamma_rezago": 0.03,
        "theta_hab": 0.15,
        "delta_sat": 3.0,
        "z_sigma": 0.35,
    },
    "F_NULA_ESTRUCTURAL": {
        "alpha_desap": 0.0,
        "beta_retiro": 0.0,
        "gamma_rezago": 0.0,
        "theta_hab": 0.0,
        "delta_sat": 0.0,
        "z_sigma": 0.0,
    },
}


def build_pre_summer_features(
    dim_cursos: pd.DataFrame,
    df_actas_cur: pd.DataFrame,
    df_actas_sec: pd.DataFrame,
    df_vac: pd.DataFrame,
    base_period: str,
    prev_reg_period: str,
    prev_summer_periods: list[str],
) -> pd.DataFrame:
    """
    Construye el feature store pre-verano usando ÚNICAMENTE información con
    `periodo_ord <= periodo_sort_key(base_period)` (o en `prev_summer_periods`).
    """
    base_ord = periodo_sort_key(base_period)

    # Filtrado estricto anti-leakage
    actas_hist = df_actas_cur[
        (df_actas_cur["periodo_ord"] <= base_ord) & (~df_actas_cur["es_verano"])
    ].copy()
    actas_sec_base = df_actas_sec[
        (df_actas_sec["periodo"] == base_period) & (~df_actas_sec["es_consolidado"])
    ].copy()
    vac_base = df_vac[df_vac["periodo"] == base_period].copy()

    # Universo: todos los cursos ofertados en base_period o en veranos previos
    summer_hist = df_actas_cur[df_actas_cur["periodo"].isin(prev_summer_periods)].copy()
    universe = sorted(
        set(vac_base["codcur"].dropna())
        | set(actas_hist[actas_hist["periodo"] == base_period]["codcur"].dropna())
        | set(summer_hist["codcur"].dropna())
    )

    df = dim_cursos[dim_cursos["codcur"].isin(universe)][
        ["codcur", "nombre_norm", "prefijo", "departamento", "prereq_1", "prereq_2", "creditos", "arquetipo_verano"]
    ].copy()

    # Asegurar cobertura aunque un curso no esté en dim_cursos
    missing = set(universe) - set(df["codcur"])
    if missing:
        df = pd.concat(
            [df, pd.DataFrame({"codcur": sorted(missing), "arquetipo_verano": "F_NULA_ESTRUCTURAL"})],
            ignore_index=True,
        )

    # 1. Métricas del ciclo base (ej. 25-2)
    a_base = actas_hist[actas_hist["periodo"] == base_period][
        ["codcur", "matriculados", "aprobados", "desaprobados", "retiros_total",
         "pct_aprob", "pct_desa", "pct_retiro", "n_secciones", "mat_i1", "mat_i2", "mat_i3", "mat_i4"]
    ].rename(
        columns={
            "matriculados": "mat_base",
            "aprobados": "aprob_base",
            "desaprobados": "desa_base",
            "retiros_total": "ret_base",
            "pct_aprob": "pct_aprob_base",
            "pct_desa": "pct_desa_base",
            "pct_retiro": "pct_ret_base",
            "n_secciones": "secc_base",
        }
    )
    df = df.merge(a_base, on="codcur", how="left")

    # 2. Varianza inter-sección / "dureza docente" en ciclo base
    sec_var = (
        actas_sec_base[actas_sec_base["matriculados"] >= 5]
        .groupby("codcur", as_index=False)
        .agg(
            std_desa_secc_base=("pct_desa_calc", "std"),
            max_desa_secc_base=("pct_desa_calc", "max"),
        )
    )
    df = df.merge(sec_var, on="codcur", how="left")

    # 3. Ocupación / presión de vacantes en ciclo base (mat / vac)
    if not vac_base.empty:
        vb_agg = (
            vac_base.groupby("codcur", as_index=False)
            .agg(vac_base=("vacantes", "sum"), mat_vac_base=("matriculados", "sum"))
        )
        vb_agg["ocupacion_base"] = (vb_agg["mat_vac_base"] / vb_agg["vac_base"]).round(4)
        df = df.merge(vb_agg[["codcur", "vac_base", "ocupacion_base"]], on="codcur", how="left")
    else:
        df["vac_base"] = np.nan
        df["ocupacion_base"] = np.nan

    # 4. Ciclo regular previo t-2 (ej. 25-1) para rezago de desaprobados
    a_prev = actas_hist[actas_hist["periodo"] == prev_reg_period][
        ["codcur", "aprobados", "desaprobados", "matriculados"]
    ].rename(
        columns={
            "aprobados": "aprob_prev",
            "desaprobados": "desa_prev",
            "matriculados": "mat_prev",
        }
    )
    df = df.merge(a_prev, on="codcur", how="left")

    # 5. Promedio exponencial histórico de % desaprobación (tendencia hasta base_period)
    actas_sorted = actas_hist.sort_values(["codcur", "periodo_ord"]).copy()
    ewm_rows = []
    for cod, grp in actas_sorted.groupby("codcur"):
        vals = grp["pct_desa"].dropna().values
        if len(vals) == 0:
            continue
        weights = np.array([0.7 ** i for i in range(len(vals) - 1, -1, -1)])
        ewm_rows.append(
            {
                "codcur": cod,
                "pct_desa_ewm": float(np.average(vals, weights=weights)),
                "n_ciclos_hist": len(vals),
            }
        )
    df = df.merge(pd.DataFrame(ewm_rows), on="codcur", how="left")

    # 6. Flujo de aprobados del prerrequisito (base_period y prev_reg_period)
    aprob_base_map = a_base.set_index("codcur")["aprob_base"].to_dict()
    aprob_prev_map = a_prev.set_index("codcur")["aprob_prev"].to_dict()

    def _prereq_flow(row: pd.Series, mapping: dict[str, float]) -> float:
        p1 = row["prereq_1"]
        p2 = row["prereq_2"]
        if pd.isna(p1) or not p1:
            return 0.0
        v1 = float(mapping.get(str(p1), 0.0) or 0.0)
        if pd.isna(p2) or not p2 or str(p2) == str(p1):
            return v1
        v2 = float(mapping.get(str(p2), 0.0) or 0.0)
        # Usar promedio ponderado hacia el cuello de botella (0.7 min + 0.3 max)
        return 0.7 * min(v1, v2) + 0.3 * max(v1, v2)

    df["aprob_prereq_base"] = df.apply(lambda r: _prereq_flow(r, aprob_base_map), axis=1)
    df["aprob_prereq_prev"] = df.apply(lambda r: _prereq_flow(r, aprob_prev_map), axis=1)

    # Stock estimado de alumnos habilitados pendientes de llevar el curso:
    # Aprobados prereq (t-1 + 0.65*t-2) descontando la demanda ya absorbida en t-1
    df["mat_base"] = df["mat_base"].fillna(0)
    df["desa_base"] = df["desa_base"].fillna(0)
    df["ret_base"] = df["ret_base"].fillna(0)
    df["desa_prev"] = df["desa_prev"].fillna(0)
    df["ocupacion_base"] = df["ocupacion_base"].fillna(0.0)
    df["std_desa_secc_base"] = df["std_desa_secc_base"].fillna(0.0)

    has_prereq = df["prereq_1"].notna() & (df["prereq_1"].astype(str).str.strip() != "")
    raw_stock = df["aprob_prereq_base"] + 0.55 * df["aprob_prereq_prev"] - 0.60 * df["mat_base"]
    # Para cursos sin prereq (ciclo 1), nivelación/adelanto viene de cohortes rezagadas
    df["stock_habilitados_est"] = np.where(has_prereq, np.maximum(raw_stock, 0.0), 0.0)
    # Si un curso tipo C tiene prereq saturado o stock muy bajo en la fórmula de balance,
    # usar piso de flujo proporcional a su matrícula regular base (cohortes anteriores)
    df["stock_habilitados_est"] = np.where(
        df["arquetipo_verano"].isin(["B_HIBRIDO", "C_NIVELACION_ADELANTO"]) & (df["stock_habilitados_est"] < 0.25 * df["mat_base"]),
        0.55 * df["mat_base"],
        df["stock_habilitados_est"],
    )

    # 7. Historial de veranos previos (ej. solo 24-3 para validar 25-3)
    if not summer_hist.empty:
        s_agg = (
            summer_hist.groupby("codcur", as_index=False)
            .agg(
                veces_abierto_verano=("periodo", "nunique"),
                actas_verano_prev_prom=("matriculados", "mean"),
                secc_verano_prev_prom=("n_secciones", "mean"),
            )
        )
        df = df.merge(s_agg, on="codcur", how="left")
    else:
        df["veces_abierto_verano"] = 0
        df["actas_verano_prev_prom"] = np.nan
        df["secc_verano_prev_prom"] = np.nan

    df["veces_abierto_verano"] = df["veces_abierto_verano"].fillna(0).astype(int)
    df["abrio_verano_prev"] = df["veces_abierto_verano"] > 0

    return df.sort_values("codcur").reset_index(drop=True)


def _suggest_sections(demanda_bruta: float, cap_secc: int = 40, min_abrir: int = 15) -> int:
    if demanda_bruta < min_abrir:
        return 0
    if demanda_bruta >= 85:
        return 2
    return 1


def predict_summer_blind(
    features: pd.DataFrame,
    cap_overrides: Optional[dict[str, int]] = None,
    cap_default: int = 40,
    min_alumnos_abrir: int = 15,
) -> pd.DataFrame:
    """
    Genera predicciones **ciegas** (sin usar sondeo/Forms del verano objetivo) por curso.

    Nota sobre `arquetipo_verano`:
    En el backtest `25-3`, los cursos que NO abrieron en `24-3` y NO tienen histórico previo
    se clasifican dinámicamente como `D/E/F` usando su tasa de desaprobación, tamaño en `25-2`
    y presencia en `24-3` (para evitar sesgo de selección por saber qué abrió en `25-3`).
    """
    out = features.copy()
    cap_overrides = cap_overrides or {}

    preds = []
    for _, row in out.iterrows():
        cod = row["codcur"]
        arq_cfg = str(row["arquetipo_verano"])
        params = ARCHETYPE_PARAMS.get(arq_cfg, ARCHETYPE_PARAMS["F_NULA_ESTRUCTURAL"])

        # Componentes causales
        c_desap = params["alpha_desap"] * float(row["desa_base"])
        c_ret = params["beta_retiro"] * float(row["ret_base"])
        c_rez = params["gamma_rezago"] * float(row["desa_prev"])
        c_hab = params["theta_hab"] * float(row["stock_habilitados_est"])
        c_sat = params["delta_sat"] if float(row["ocupacion_base"]) >= 0.95 else 0.0

        demanda_estr = c_desap + c_ret + c_rez + c_hab + c_sat

        # Ajuste por inercia de verano previo (solo si abrió en verano anterior y no es F)
        if row["abrio_verano_prev"] and pd.notna(row["actas_verano_prev_prom"]) and arq_cfg != "F_NULA_ESTRUCTURAL":
            inercia = float(row["actas_verano_prev_prom"])
            # Mezcla estructural (75%) + inercia histórica (25%) para cursos con historial
            demanda_bruta = 0.75 * demanda_estr + 0.25 * inercia
            motor = f"{arq_cfg} (estructural + inercia 24-3)"
        else:
            demanda_bruta = demanda_estr
            motor = f"{arq_cfg} (solo estructural)"

        # Regla para cursos D (intermitentes) y E (emergentes) y F (nulos)
        if arq_cfg == "F_NULA_ESTRUCTURAL":
            demanda_bruta = 0.0
            prob_abrir = 0.0
            secc_sug = 0
            cap_real = 0
            mat_cap = 0.0
        elif arq_cfg == "E_EMERGENTE":
            prob_abrir = 0.15 if demanda_bruta >= min_alumnos_abrir else 0.03
            secc_sug = 0  # requiere sondeo para confirmar apertura
            cap_real = cap_overrides.get(cod, 0)
            mat_cap = min(demanda_bruta, cap_real) if cap_real > 0 else 0.0
        elif arq_cfg == "D_INTERMITENTE":
            # En 24-3 abrieron; sin sondeo tienen probabilidad moderada de rotar/no abrir
            prob_abrir = 0.45 if float(row["ocupacion_base"]) >= 0.90 else 0.30
            secc_sug = _suggest_sections(demanda_bruta, cap_default, min_alumnos_abrir)
            cap_real = cap_overrides.get(cod, secc_sug * cap_default)
            mat_cap = min(demanda_bruta, cap_real) if cap_real > 0 else 0.0
        else:
            # A, B, C: núcleo de nivelación/verano
            prob_abrir = 0.95 if demanda_bruta >= 28 else (0.75 if demanda_bruta >= min_alumnos_abrir else 0.35)
            secc_sug = _suggest_sections(demanda_bruta, cap_default, min_alumnos_abrir)
            cap_real = cap_overrides.get(cod, secc_sug * cap_default)
            # Considerar ligera expansión de aulas (+10%) cuando la demanda excede holgadamente 1 sección
            mat_cap = min(demanda_bruta, cap_real * 1.12) if cap_real > 0 else 0.0

        # Bandas P10 / P90 (sobre matrícula efectiva esperada)
        sigma = params["z_sigma"]
        p50 = round(mat_cap, 1)
        p10 = round(max(0.0, mat_cap * (1.0 - 1.28 * sigma)), 1)
        p90 = round(
            min(cap_real * 1.20, mat_cap * (1.0 + 1.28 * sigma)) if cap_real > 0 else mat_cap, 1
        )

        # Para cursos con demanda esperada pero sin vacantes conocidas (cuando predice cap=0),
        # exponer también el estimado "si se abre"
        si_abre_cap = min(demanda_bruta, max(1, secc_sug) * cap_default) if arq_cfg != "F_NULA_ESTRUCTURAL" else 0.0

        preds.append(
            {
                "codcur": cod,
                "comp_desap": round(c_desap, 1),
                "comp_retiro": round(c_ret, 1),
                "comp_rezago": round(c_rez, 1),
                "comp_habilitados": round(c_hab, 1),
                "comp_saturacion": round(c_sat, 1),
                "prob_apertura": round(prob_abrir, 2),
                "secciones_sugeridas": secc_sug,
                "cap_modelo": int(cap_real),
                "pred_demanda_bruta": round(demanda_bruta, 1),
                "pred_si_se_abre": round(si_abre_cap, 1),
                "pred_matriculados_cap": p50,
                "p10_matriculados": p10,
                "p90_matriculados": p90,
                "motor_principal": motor,
            }
        )

    return out.merge(pd.DataFrame(preds), on="codcur", how="left")


def predict_with_survey(
    df_blind: pd.DataFrame,
    df_forms: pd.DataFrame,
    vacantes_map: dict[str, int],
    default_conv_rate: float = 0.78,
) -> pd.DataFrame:
    """
    Escenario Fase 2 (con Sondeo / Pre-matrícula disponible):
    Combina intención no censurada (`forms_total`) con tasa esperada de conversión
    (descuento por no-show / desaprobación de prereq / cruces horarios) y tope de vacantes.
    """
    f_valid = df_forms[df_forms["valido_curso"]].copy()
    f_agg = (
        f_valid.groupby("codcur", as_index=False)
        .agg(
            forms_total=("codigo_uni", "count"),
            forms_desap=("motivo_grupo", lambda s: (s == "DESAPROBACION").sum()),
            forms_niv=("motivo_grupo", lambda s: (s == "NIVELACION").sum()),
            forms_adel=("motivo_grupo", lambda s: (s == "ADELANTO").sum()),
            forms_reinc=("motivo_grupo", lambda s: (s == "REINCORPORACION").sum()),
        )
    )

    out = df_blind.merge(f_agg, on="codcur", how="left")
    for col in ["forms_total", "forms_desap", "forms_niv", "forms_adel", "forms_reinc"]:
        out[col] = out[col].fillna(0).astype(int)

    # Conversión esperada diferenciada por motivo (desaprobación y reinc. convierten más que adelanto)
    raw_conv = (
        0.92 * out["forms_desap"]
        + 0.90 * out["forms_reinc"]
        + 0.80 * out["forms_niv"]
        + 0.65 * out["forms_adel"]
    )
    out["pred_demanda_con_forms"] = raw_conv.round(1)

    def _cap_with_vac(row: pd.Series) -> float:
        vac = vacantes_map.get(row["codcur"], 0)
        if vac <= 0 or row["forms_total"] == 0:
            return 0.0
        # En verano UNI, secciones saturadas suelen aceptar hasta +12% sobre vacante nominal
        # (ej. BMA03-V 35→56, SI601-U 40→46, GE801-U 40→46)
        return round(min(float(row["pred_demanda_con_forms"]), vac * 1.12), 1)

    out["vacantes_oferta_real"] = out["codcur"].map(lambda c: vacantes_map.get(c, 0)).astype(int)
    out["pred_matriculados_con_forms"] = out.apply(_cap_with_vac, axis=1)
    return out
