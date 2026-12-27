# Consideraciones de Cambios Curriculares No Documentados (FIIS-UNI)

Este documento registra cambios académicos y curriculares **vigentes en la operación real de la FIIS-UNI** que **no figuran actualizados en los PDFs oficiales de planes de estudio** (`data/raw/planes_estudio/`) ni en las tablas de equivalencias formales.

Su propósito es servir como **fuente de verdad complementaria** para el pipeline ETL (`run_etl.py`), la estimación de actas (`estimate_actas_26_2.py`) y los modelos de proyección de demanda de **Verano 26-3**.

---

## 1. Resumen de Cambios Registrados

| ID | Especialidad | Curso(s) afectado(s) | Tipo de cambio | Vigencia / Corte | Impacto en Verano `26-3` |
|---|:---:|---|---|:---:|---|
| `CND-001` | `I3` (Software) | `SW601` (*Ética en la Ingeniería de Software*) | **Eliminación total** | Definitiva (nunca se dictó) | Excluir de universo candidato; demanda estructural = `0`. |
| `CND-002` | `I3` (Software) | `SW401` → `SI405` (*Modelado Conceptual de Datos*) | **Eliminación + Reemplazo por curso común** | Último ciclo de `SW401`: **`25-2`**. Reemplazo activo desde **`26-1`**. | `SW401` pasa a inactivo (`0` demanda); **`SI405`** absorbe cohorte `I3` (`ciclo_i3 = 4`) y eleva su demanda potencial de verano. |
| `CND-003` | `I1`, `I2`, `I3` | `SI501` = **IO I** · `SI601` = **IO II** | **Errata tipográfica en PDF `I3` + truncamiento en reportes** | Permanente (verificado en DIRCE y `26-2`) | Evita confundir `SI501` (`IO I`, 39 sol., 48 est. desa.) con `SI601` (`IO II`, 40 sol., 31 est. desa.). |

> **Nota de trazabilidad (errata de imprenta ya corregida en ETL):** Adicionalmente, en el PDF oficial de `I3` (`plan_estudios_2026_i3_software.pdf`, p. 21), el curso de 6to ciclo *Investigación de Operaciones* figura impreso erróneamente como `SI605` (código que en DIRCE corresponde a *Arquitectura Empresarial* de `I2`) en lugar de `SI501`. Esta errata ya está corregida automáticamente vía `PLAN_CODE_CORRECTIONS` en [config.py](../config.py).

---

## 2. Detalle Técnico y Evidencia en Datos

### `CND-001` — Eliminación completa de `SW601` (*Ética en la Ingeniería de Software*)
- **Situación en PDF oficial (`I3`):** Aparece en el **6to ciclo** de Ingeniería de Software (`2` créditos, prerrequisito `BEF01`).
- **Cambio real no documentado:** El curso fue **eliminado por completo** de la malla operativa de `I3`.
- **Evidencia empírica en el repositorio:**
  - `fact_actas_curso` (`22-2` a `26-1`): **0 registros** (nunca se dictó).
  - `fact_vacantes_seccion` (`26-2`): **0 secciones**.
  - Prerrequisitos en `dim_planes_estudio`: **ningún curso** de ciclos superiores (`7mo`–`10mo`) depende de `SW601`, por lo que su eliminación no genera prerrequisitos huérfanos.
- **Consideración para ETL / Modelado:**
  - Marcar `SW601` como curso **eliminado/inactivo** en `I3` (excluir de `dim_planes_estudio` vigente o etiquetar `estado_curso = ELIMINADO`).
  - No proyectar demanda ni incluir en sondeos de Verano `26-3`.

---

### `CND-002` — Eliminación de `SW401` (*Análisis y Modelamiento de Datos*) y reemplazo por `SI405` (*Modelado Conceptual de Datos*)
- **Situación en PDF oficial (`I3`):** `SW401` aparece en el **4to ciclo** de Ingeniería de Software (`4` créditos, prerrequisito `SW305`), mientras que `SI405` solo figuraba formalmente en el **4to ciclo** de `I2` (Sistemas) e `I4` (IA).
- **Cambio real no documentado:** `SW401` fue **eliminado** de Ingeniería de Software y **reemplazado por `SI405` (*Modelado Conceptual de Datos*)**. El **último ciclo** en que se dictó `SW401` fue **`25-2`**.
- **Evidencia empírica en el repositorio:**
  - **`SW401` en actas DIRCE:** se dictó únicamente en `25-1` (`19` alumnos de `I3`, `0.0%` desap.) y **`25-2` (`23` alumnos de `I3`, `0.0%` desap.)**; desaparece por completo en `26-1` y `26-2`.
  - **`SI405` en actas DIRCE:** entre `22-2` y `25-2` tuvo **`0` alumnos de `I3`** (`100%` `I2`). Exactamente en **`26-1`** ingresan por primera vez **`20` alumnos de `I3`** (`11.8%` de los `169` matriculados totales), confirmando el reemplazo a partir de `26-1`.
  - **`SI405` en `26-2`:** `2` secciones (`U`: `43/44` vacantes, `V`: `43/45` vacantes → `86` matriculados, ocupación `96.6%`).
- **Impacto en prerrequisitos de `I3` (5to ciclo):**
  En el PDF de `I3`, dos cursos obligatorios de 5to ciclo aún listan `SW401` como prerrequisito y deben interpretarse como dependientes de **`SI405`**:
  1. `SI505` (*Diseño de Base de Datos*, ciclo 5): `prereq_1: SW401` → **`SI405`**.
  2. `SW505` (*Construcción de Software I*, ciclo 5): `prereq_1: SW401` → **`SI405`** (mantiene `prereq_2: SW405`).
- **Impacto crítico en el modelado de Verano `26-3`:**
  - `SW401` figuraba como `E_EMERGENTE` en `config.py` por haber recibido votos en el sondeo de Software `25-3`; debe pasar a **inactivo/reemplazado** (`0` demanda futura).
  - **`SI405` ahora es curso común de 4to ciclo para `I2`, `I3` e `I4`** (`ciclo_i3 = 4`). A diferencia de `SW401` (que tuvo `0%` de desaprobados), `SI405` presenta tasas de desaprobación altas (`34.3%` en `26-1`, `51.1%` en `25-2`), por lo que la cohorte de `I3` ahora aporta desaprobados y demanda de nivelación directamente sobre `SI405` (y habilita `SI505` y `SW505`).
  - Al consolidar historial o equivalencias (`dim_equivalencias`), `SI405` puede registrar equivalencia operativa desde `SW401` para `I3`, pero **no** debe heredar la tasa de desaprobación `0%` de `SW401` (debe mantener el historial propio de `SI405`, que tiene 8 ciclos completos en DIRCE).

---

### `CND-003` — Mapeo canónico global `SI501` (Investigación de Operaciones I) vs. `SI601` (Investigación de Operaciones II)
- **Regla canónica verificada (DIRCE, planes `I1`/`I2` y vacantes `26-2`):**
  - **`SI501`** = **`INVESTIGACION DE OPERACIONES I`** (`ciclo_i1 = 5`, `ciclo_i2 = 6`, `ciclo_i3 = 6`).
  - **`SI601`** = **`INVESTIGACION DE OPERACIONES II`** (`ciclo_i1 = 6`, `ciclo_i2 = 7`, prerrequisito obligatorio **`SI501`**).
- **Origen de la confusión:**
  1. En el PDF oficial de `I3` (`plan_estudios_2026_i3_software.pdf`, p. 21), `SI501` figura impreso erróneamente como `SI605` y sin el numeral romano `I` (`INVESTIGACIÓN DE OPERACIONES`), ya corregido mediante `PLAN_CODE_CORRECTIONS` en [config.py](../config.py).
  2. En los reportes Markdown anteriores, el recorte de texto a `30` caracteres (`[:30]`) truncaba `INVESTIGACION DE OPERACIONES II` (31 caracteres) a `INVESTIGACION DE OPERACIONES I`, haciendo que `SI601` y `SI501` mostraran visualmente el mismo nombre.
- **Blindaje aplicado en el pipeline:**
  - Se amplió el ancho de nombre en los reportes Markdown (`[:45]`) en `project_verano_26_3.py` y `estimate_actas_26_2.py`.
  - Se añadió el check automático **`si501_si601_mapeo_canonico`** en [src/validate_qa.py](../src/validate_qa.py) que garantiza en cada ejecución que `SI501 = IO I`, `SI601 = IO II` y `SI601.prereq_1 = SI501`.

---

## 3. Estado de Integración en el Pipeline (Aplicado ✅)

1. **`config.py`:**
   - Se agregaron `PLAN_DELETED_COURSES` (`("I3", "SW601")`) y `PLAN_CODE_REPLACEMENTS` (`("I3", "SW401") -> "SI405"`).
   - Se retiró `SW401` de `ARQUETIPO_CURSO` (pasa a inactivo / `F_NULA_ESTRUCTURAL`).
2. **`src/ingest_planes.py` y `src/ingest_mallas.py`:**
   - Se excluye `SW601` de `I3`, se reemplaza `SW401` por `SI405` (`ciclo_i3 = 4`), y se propagan los prerrequisitos de `SI505` y `SW505` (`SW401` → `SI405`).
   - Se registra la equivalencia operativa `("I3", "SI405", "SW401")` en `dim_equivalencias` (sin alterar la historia propia de 8 ciclos de `SI405` en `estimate_actas_26_2.py`) y cada acción queda auditada en `qa_correcciones_planes`.
3. **`src/validate_qa.py`:**
   - Se agregó el check automático `cambios_no_documentados_i3` verificando `SW601 = NaN`, `SW401 = NaN`, `SI405.ciclo_i3 = 4` y `0` prerrequisitos huérfanos hacia `SW401`.

---

## 4. Plantilla para Nuevos Registros

```markdown
### `CND-00X` — [Título breve del cambio]
- **Especialidad(es):** `I1` / `I2` / `I3` / `I4`
- **Situación en PDF oficial:** [Código, nombre, ciclo y prerrequisitos según PDF]
- **Cambio real no documentado:** [Eliminación / Reemplazo / Cambio de ciclo o código]
- **Vigencia / Último ciclo dictado:** [Ej. último ciclo `25-2`, reemplazo desde `26-1`]
- **Cursos dependientes (prerrequisitos):** [Lista de códigos afectados]
- **Impacto en Verano `26-3`:** [Efecto en demanda, arquetipo o historial]
```
