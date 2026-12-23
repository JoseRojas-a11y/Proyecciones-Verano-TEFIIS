# Mapeo de Datos y Estrategia de Modelado — Proyecciones Ciclo de Nivelación Verano 2026-3 (FIIS-UNI)

> **Fecha de corte del análisis:** 23 de diciembre de 2026 *(actualizado con `vacantes_2026-2_consolidado.md`, `cargas_horarias/` y `planes_estudio/`)*  
> **Carpeta analizada:** `c:\Users\jose\Desktop\tefiis-proyecciones\data\raw` (**54 archivos únicos normalizados**: 21 `.xlsx`, 24 `.xls`, 6 `.pdf`, 2 `.md`, 1 `.csv` + `inventario_fuentes.csv`; ver [`mapa_renombrado_fuentes.md`](mapa_renombrado_fuentes.md))  
> **Estado del pipeline:** **Implementado y verificado (`20/20` checks QA PASS — `FASE_1_BASE`)**  
> **Propósito:** Servir como especificación técnica maestra del pipeline Python de ingesta, limpieza, reconciliación, efecto docente, mallas/equivalencias y modelado predictivo **individualizado por curso** para el ciclo de verano/nivelación **2026-3**.

---

## 1. Planteamiento del Problema y Decisiones Clave de Diseño

El objetivo es proyectar la **cantidad de alumnos que demandarán cada curso** en el ciclo de nivelación **Verano 2026-3** (FIIS-UNI: especialidades `I1` Industrial, `I2` Sistemas, `I3` Software e `I4` Inteligencia Artificial), reconociendo tres realidades operativas comprobadas en los datos:

1. **Unidad de predicción = `CODCUR` (curso), NO `SECCIÓN` (`U/V`):**  
   En `2025-3` se comprobó un fuerte efecto de *spillover* (desborde entre secciones del mismo curso):
   - `BMA03-V` recibió 105 solicitudes y matriculó 56 (53%); `BMA03-U` recibió 28 solicitudes y matriculó **40** (**143%**).
   - `FB101-V` recibió 78 solicitudes y matriculó 42 (54%); `FB101-U` recibió 25 solicitudes y matriculó **42** (**168%**).
   Por tanto, primero se proyecta la **demanda total por curso (`CODCUR`)** y, en una capa posterior de optimización operativa, se decide cuántas secciones abrir (`U`, `V`, ...) según vacantes, aulas y docentes.

2. **Demanda NO censurada vs. Matrícula efectiva (censura por vacantes):**  
   En los reportes históricos (`reporteCursos*.xls`), la columna `MATRICULADOS` está **censurada por la derecha** cuando el curso se llena (tope de 35–45 vacantes por sección). Ejemplo en `2025-3`:
   - `SI601-U`: **109 solicitudes** en Forms → 40 vacantes → **46 matriculados finales** (solo se observó el 42% de la demanda real).
   - `GE801-U`: **96 solicitudes** en Forms → 40 vacantes → **46 matriculados finales** (48%).
   - `FB303-U`: **82 solicitudes** en Forms → 40 vacantes → **42 matriculados finales** (51%).
   En cambio, cursos no saturados (`TE401-U`: 36/36 = 100%, `BMA01-U`: 35/35 = 100%, `FB202-U`: 17/18 = 94%, `BFI01-U`: 21/24 = 88%) reflejan fielmente su demanda real.  
   **Consecuencia:** Cada modelo por curso debe diferenciar entre **`y_demanda_bruta`** (cuántos alumnos querrían llevarlo si hubiera vacantes ilimitadas) e **`y_matriculados_cap`** (cuántos se matricularían dada una oferta de `N` secciones / `V` vacantes).

3. **Heterogeneidad extrema entre cursos (modelo único por curso / arquetipo):**  
   De los **154 cursos únicos** ofertados en el ciclo regular `2026-2` (corte consolidado `24/09/2026`):
   - **15 cursos** (18 secciones) abrieron en **ambos** veranos observados (`24-3` y `25-3`).
   - **6 cursos** abrieron **solo** en `24-3` y **5 cursos** abrieron **solo** en `25-3`.
   - **~128 cursos** no abrieron en ninguno de los dos veranos, aunque algunos (`SW*`, `HU501`, `SI505`) sí muestran demanda latente en sondeos.
   - Además, incluso dentro de los que siempre abren, el **motor causal** es distinto: `FB101` es **93% desaprobación**, mientras que `GE701` es **100% nivelación/adelanto (0% desaprobación)** y `SI601` es **76% nivelación/adelanto**.
   - **Restricción estadística clave:** Solo existen **2 ciclos de verano observados (`24-3`, `25-3`)** y **1 solo verano con intención no censurada (`25-3`)**. Esto **descarta** modelos *black-box* complejos (XGBoost/LSTM por curso sobre series de verano) y exige **modelos estructurales / mecanicistas calibrados por curso** (tasas de desaprobación × captura + stock habilitado × propensión + priors jerárquicos entre cursos similares).

---

## 2. Información Disponible vs. Información Faltante (Gap Analysis)

### 2.1 Cobertura Temporal de los Datos Disponibles

| Periodo | Tipo | `I1` Industrial | `I2` Sistemas | `I3` Software | `I4` IA | Actas (Aprob/Desap) | Retiros separados | Vacantes / Carga | Demanda / Sondeo |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `22-2` | Regular | ✅ | ✅ | — *(no existía)* | — | ✅ | ✅ | ❌ | ❌ |
| `22-3` | **Verano** | ❌ | ❌ | — | — | ❌ | ❌ | ❌ | ❌ |
| `23-1` | Regular | ✅ | ✅ | ✅ | — | ✅ | ✅ | ❌ | ❌ |
| `23-2` | Regular | ✅ | ✅ | ✅ | — | ✅ | ✅ | ❌ | ❌ |
| `23-3` | **Verano** | ❌ | ❌ | ❌ | — | ❌ | ❌ | ❌ | ❌ |
| `24-1` | Regular | ✅ | ✅ | ✅ | — | ✅ *(sin retiros; `% DESA` con bug)* | ❌ | ✅ (`cargas_horarias/24-1`) | ❌ |
| `24-2` | Regular | ✅ | ✅ | ✅ | — | ✅ *(también consolidado)* | ✅ | ✅ (`cargas_horarias/24-2`) | ❌ |
| **`24-3`** | **Verano** | ⚠️ *(solo consolidado)* | ⚠️ *(solo consolidado)* | ⚠️ *(solo consolidado)* | — | ✅ *(usar `CANT. REG.`)* | ✅ *(en 0)* | ✅ (`cargas_horarias/24-3`) | ❌ |
| `25-1` | Regular | ✅ | ✅ | ✅ | — | ✅ | ✅ | ⚠️ *(en `proyeccion_2025-2_malla_creditos.xlsx`)* | ❌ |
| `25-2` | Regular | ✅ | ✅ | ✅ | — | ✅ | ✅ | ✅ (`cargas_horarias/25-2` + PDF) | ❌ |
| **`25-3`** | **Verano** | ✅ | ✅ | ✅ | — | ✅ *(usar `CANT. REG.`)* | ✅ *(en 0)* | ✅ (`cargas_horarias/25-3` + `OERA` + `MATRIC.`) | ✅ (`Forms` + `Prioridad` + `Sondeo SW`) |
| `26-1` | Regular | ✅ | ✅ | ✅ | ✅ *(nueva)* | ✅ | ✅ | ✅ (`cargas_horarias/26-1`, 2 archivos) | ❌ |
| **`26-2`** | Regular *(base inmediata de 26-3)* | ⚠️ *(solo vac/mat)* | ⚠️ *(solo vac/mat)* | ⚠️ *(solo vac/mat)* | ⚠️ *(solo vac/mat)* | ❌ **FALTA** *(estimado P50 listo)* | ❌ *(col. vacía)* | ✅ (`cargas_horarias/26-2` + `2026-2.md`) | ❌ |
| **`26-3`** | **Verano (TARGET)** | 🎯 | 🎯 | 🎯 | 🎯 | — | — | ❌ **FALTA** | ❌ **FALTA** |

### 2.2 Resumen de lo que SÍ tenemos
- **Serie histórica de 8 ciclos regulares (`22-2` a `26-1`)** con matriculados, retiros, aprobados y desaprobados por curso, sección y especialidad (base sólida para estimar **tasas de desaprobación, retención y tendencia por curso y por especialidad**).
- **Base de matriculados del ciclo inmediato anterior (`26-2`, corte consolidado `24/09/2026`)**: **1,854 alumnos únicos** (`I2`: 859, `I1`: 756, `I3`: 213, `I4`: 26) distribuidos en **154 cursos, 377 secciones únicas y 11,505 matrículas-curso** (24 duplicados removidos). *(Se conserva además el corte inicial del `29/08/2026` con 1,768 alumnos como referencia.)*
- **Cargas horarias con docentes (`24-1`, `24-2`, `24-3`, `25-2`, `25-3`, `26-1`, `26-2`)**: **1,750 secciones / 205 docentes únicos**, **1,361 cruces válidos con actas** y cobertura de **357/377 secciones en `26-2`** (184 docentes perfilados en *Two-Way Fixed Effects Huber-IRLS Ridge — Opción A*).
- **Planes de estudio oficiales 2026 de las 4 especialidades (`I1..I4`) y equivalencias**: **347 filas `(especialidad, codcur)` / 243 cursos únicos** (incluye `I4` transcrito desde PDF escaneado) + **19 conversiones oficiales de malla** (`SI121←SI101`, `SI421←SI607`, `SI422←SI203+SI301`, `GE606←GE704`, etc.).
- **Embudo completo (5 etapas) de Verano `2025-3`**:
  1. Intención/pre-matrícula (Forms): **948 alumnos / 1,292 solicitudes** (con motivo: `Nivelación`, `1ra/2da/3ra Desaprobación`, `Adelanto`, `Reincorporación`, carrera, ciclo relativo y promedio ponderado).
  2. Lista de priorización: **23 hojas / 1,163 registros limpios**.
  3. Oferta programada y vacantes: **20 cursos / 23 secciones / 85 bloques horarios / 865 vacantes** (consistencia 100% entre `carga_horaria_2025-3_consolidada` y `SIGA-OERA`).
  4. Snapshot de matrícula efectiva por alumno: **700 alumnos únicos / 872 matrículas** (528 con 1 curso, 172 con 2 cursos).
  5. Cierre de actas `25-3`: **883 matrículas finales** con aprobados y desaprobados por especialidad.
- **Referencia de un segundo verano (`24-3`)**: **21 cursos / 24 secciones / 1,005 matrículas** (sin desglose por especialidad).
- **Sondeo de demanda específica de Software `25-3`**: 44 respuestas (37 alumnos únicos, 75 votos prioridad 1+2) para 13 cursos (`SW*`, `SI505` y `HU501`).
- **Modelos Excel anteriores** (`proyecciones_historicas/`, `proyeccion_2025-2_malla_creditos.xlsx`) usados como referencia metodológica y fallback.

### 2.3 Información que FALTA (Priorizada por Impacto en 26-3)

| Prioridad | Dato faltante | Estado / Por qué es crítico para predecir `26-3` | Solución actual (Fase 1) |
|:---:|---|---|---|
| **P0 — Crítico** | **Actas de Aprobados/Desaprobados y Retiros de `2026-2`** (`reporteCursosI1..I4` de `26-2`) | Es la **variable causal #1**: define cuántos alumnos jalaron en `26-2` y cuántos aprobaron el prerrequisito. | **Estimado listo (`estimate_actas_26_2.py`)** con modelo por curso + **efecto docente** + equivalencias (`9,367` aprob., `1,725` desap., `413` ret.). |
| **P0 — Crítico** | **Censo / Sondeo de intención de matrícula `2026-3`** | Único instrumento que captura **demanda no censurada** (en el backtest `25-3`, reduce `WAPE` de `20.4%` → **`8.05%`** y sube `R²` a **`0.9284`**). | **Confirmado que llegará a tiempo.** Columnas hook `censo_26_3_*` listas en `features_verano_26_3_base.csv` e ingesta automática en `inputs_futuros/`. |
| **P1 — Alto** | **Historial a nivel alumno / Avance curricular (`26-2`)** (`COD_ALUMNO → cursos pendientes/veces desaprobado`) | Evita doble conteo (tope de 2 cursos en verano) y da el stock exacto de habilitados. | Proxy agregado por balance de flujos de prerrequisitos (`est_aprob_prereq_26_2`, `aprob_prereq_26_1`) en `features_verano_26_3_base`. |
| **P1 — Alto** | **Reglas y restricciones operativas de `2026-3`** (mín. para abrir, vacantes/sección, tope de secciones, docentes `26-3`) | Define qué cursos tipo `D`/`E` abren y el tope real de vacantes (`cap`). | Parametrizado en `config.py` (`MIN_ALUMNOS_ABRIR=15`, `CAP_SECCION_DEFAULT=40`, `MAX_CURSOS_VERANO=2`). |
| **P2 — Medio** | **Histórico de veranos previos (`22-3`, `23-3`) y desglose por especialidad de `24-3`** | Amplía la muestra de veranos de `n=2` a `n=4+`. | *Partial pooling* jerárquico por arquetipo y prefijo. |
| **P2 — Medio** | **Tabla de equivalencias `I3` / `I4` y `25-1` carga horaria** | Solo tenemos equivalencias PDF en `I1` e `I2`; `25-1` no tiene archivo en `cargas_horarias/`. | `I3` (`SW*`) ya tiene malla completa 1–10; `I4` tiene malla 1–10 transcrita; docentes se entrenan con `24-1`, `24-2`, `25-2`, `26-1`. |
| ✅ **Resuelto** | ~~Mallas curriculares completas `I1..I4` + equivalencias `I1/I2`~~ | ~~Faltaban `departamento`, `prereq_1/2`, `ciclo_i1..i4`, `creditos` y conversiones de malla.~~ | Integrado desde `data/raw/planes_estudio/` (`departamento` pasó de `61 → 0/154` nulos en `features_verano_26_3_base.csv`). |
| ✅ **Resuelto** | ~~Docentes asignados a `26-2` e histórico `24-1..26-1`~~ | ~~Sin efecto profesor por sección.~~ | Integrado desde `data/raw/cargas_horarias/` (`R²` en backtest `26-1`: `0.2294 → 0.5681`). |

---

## 3. Inventario Maestro de los 54 Archivos Fuente Normalizados (`data/raw/`)

### 3.1 Archivos Base (`data/raw/`)

| # | Archivo | Tipo / Tamaño | Periodo | Hojas / Estructura | Registros clave | Rol en Pipeline Python |
|---:|---|---|---|---|---|---|
| 1 | `carga_horaria_2025-3_consolidada.xlsx` | `.xlsx` (42 KB) | `25-3` | `Hoja1` (header `R10`, datos `R11..R95`, 25 merges) | 85 bloques horarios, **23 curso-sección**, **20 cursos**, incluye **`Vacantes`** y `DNI` | **Oferta/Capacidad `25-3`** (para detectar censura). |
| 2 | `horarios_siga_oera_2025-3.xlsx` | `.xlsx` (13 KB) | `25-3` | `FIIS - 20253 Horarios` (`A1:I86`) | 85 filas, **23 curso-sección**, **20 cursos** (match 100% con #1) | **Validación cruzada de horarios `25-3`** (sin vacantes; horas ya limpias como enteros). |
| 3 | `forms_matricula_verano_2025-3.xlsx` | `.xlsx` (729 KB) | `25-3` | 5 hojas: `Respuestas de formulario 1` (maestra), `Chris ` (100), `balla` (106), `WASA` (107), `DiegoNoTocar` (949, cols reordenadas) | **948 alumnos únicos**, **1,292 solicitudes** (09/01/2026 21:03–23:59) | **Única fuente de demanda NO censurada y motivos (`Desap/Niv/Adel/Reinc`).** |
| 4 | `prioridad_matricula_verano_2025-3.xlsx` | `.xlsx` (158 KB) | `25-3` | **23 hojas** (1 por curso-sección) en bloques verticales (`REINCORPORADOS/JALADOS 3 Y 2`, `JALADOS 1`, `ADELANTO`) | **1,332 filas** totales | **Reglas de priorización y validación de depuración** (Forms → Elegibles → Matriculados). |
| 5 | `alumnos_matriculados_2025-3_snapshot.xlsx` | `.xlsx` (30 KB) | `25-3` | `InformeMatricula- (74)` (header `R7`, datos `R8..R707`) | **700 alumnos únicos**, **872 matrículas** (528 con 1 curso, 172 con 2), `I1/I2/I3` | **Target efectivo a nivel alumno `25-3`** (distribución `1 vs 2` cursos, especialidad real). |
| 6 | `sondeo_software_verano_2025-3.xlsx` | `.xlsx` (18 KB) | `25-3` | `Respuestas de formulario 1` (datos `R2..R45`, resumen cacheado `O2:P15`) | **44 respuestas**, **37 alumnos únicos**, 13 cursos (`SW*`, `SI505`, `HU501`) | **Señal de demanda latente de Software** (ningún `SW*` abrió en `25-3`). |
| 7 | `CARGA OFICIAL 25-2.xlsx` | `.xlsx` (45 KB) | `25-2` | `Hoja1` (`R1` header, `R2..R727` datos) | 726 bloques horarios, **337 curso-sección**, **131 cursos**, `VACANTES` | **Referencia de docentes/aulas/vacantes ciclo regular `25-2`.** |
| 8 | `proyeccion_2025-2_malla_creditos.xlsx` | `.xlsx` (90 KB) | `25-1 → 25-2` | 4 hojas: `Ciclos 1 al 5`, `Ciclos 6 al 10`, `Electivos`, `vacantes (2)` (`A1:AB348`, 2,143 fórmulas) | Plan de estudios `I2` (2018) con prerrequisitos, créditos, HT/HPR/TH, SE | **Diccionario base de malla y prerrequisitos de `I2` + lógica previa de secciones.** |
| 9 | `vacantes_2026-2_inicial.pdf` | `.pdf` (62 KB) | `26-2` | 11 páginas (`29/08/2026`, corte inicial) | 376 filas brutas → 357 únicas / 139 cursos; 1,768 alumnos | Referencia histórica inicial `26-2`. |
| 10 | `vacantes_2026-2_inicial.md` | `.md` (22 KB) | `26-2` | Transcripción MD de #9 (19 duplicados) | Idéntico a #9 (529 líneas) | Referencia histórica inicial `26-2`. |
| 10b | **`vacantes_2026-2_consolidado.md`** | `.md` (24 KB) | `26-2` | **Corte consolidado `24/09/2026`** (12 págs., `N° RET.` vacío) | **401 filas brutas → 377 secc. únicas (24 dups) / 154 cursos / 11,505 mat. / 1,854 alumnos** | **Fuente oficial activa de matrícula base `26-2`** (`FILE_VACANTES_26_2_MD`). |

### 3.2 Carpeta `data/raw/proyecciones_historicas/\` (4 archivos `.xlsx`)

| # | Archivo | Tamaño | Hojas visibles clave | Hojas ocultas / vacías | Rol en Pipeline Python |
|---:|---|---:|---|---|---|
| 11 | `PROYECCION 24-2 CONSOLIDADO.xlsx` | 90 KB | `Proyección consolidada` (104 cursos), `PROY_I1` (107), `PROY_I2` (106), `PROY_I3` (103) | `Dep` (**vacía**) | **Baseline histórico** de proyecciones regulares `24-2` (valores fijos sin fórmulas en `PROY_*`). |
| 12 | `PROYECCION I1 2025-II.xlsx` | 402 KB | `PROY_I1` (2,710 fórmulas), `CURSOS` (70 filas: malla `I1`), `CACHIMBOS` (65 ingresantes), `242APROBADOS`, `242 REPORTE`, `241APROBADOS`, `222FINAL..241FINAL` | Ocultas: `DA 23-`, `DA 23-1`, `DA 22-2`, `22-2..24-1` | **Catálogo de malla y prerrequisitos `I1`** + auditoría de metodología previa (no sobrescribir datos crudos con sus ocultas; preferir `.xls` originales). |
| 13 | `PROYECCIÓN I2 2025-II.xlsx` | 380 KB | `PROY_I2` (2,389 fórmulas), `CURSOS` (75 filas: malla `I2`), `CACHIMBOS` (61), `222FINAL-I2..242FINAL-I2` | **`251FINAL-I2` (vacía)**; ocultas: `Hoja2`, `Sheet1`, `DA *`, `22-2..24-1` | **Catálogo de malla y prerrequisitos `I2`** + contraste con `proyeccion_2025-2_malla_creditos.xlsx`. |
| 14 | `PROYECCION I3 2025-II.xlsx` | 368 KB | `PROY_I3` (1,059 fórmulas), `CURSOS` (47 filas no vacías: malla `I3` parcial), `CACHIMBOS` (35), `232FINAL I3..242FINAL I3`, `Sheet1-24-1/24-2` | Ocultas: `222FINAL-I2..241FINAL-I2`, `DA *`, `22-2..24-1` | **Catálogo parcial de malla y prerrequisitos `I3`** (copiada de la plantilla `I2`; ignorar sus hojas ocultas de `I2`). |

### 3.3 Carpeta `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO\` (28 archivos: 24 `.xls`, 3 `.xlsx`, 1 `.pdf`)

| Periodo (Subcarpeta) | # Archivos | Archivos exactos | Esquema / Particularidad |
|---|---:|---|---|
| `22-2` | 2 `.xls` | `reporte aprobados y desaprobados I1 2022-2.xls`, `... I2 2022-2.xls` | **Esquema DIRCE v1 (cols `B:N`, `D:E` merged `CURSO`)**. No existe `I3`. |
| `23-1` | 3 `.xls` | `reporte aprobados y desaprobados I1  2023-1.xls`, `I2  2023-1.xls`, `I3 2023-1.xls` | Esquema DIRCE v1. Doble espacio en nombres `I1`/`I2`. |
| `23-2` | 3 `.xls` | `reporte aprobados y desaprobados I1  2023-2.xls`, `I2  2023-2.xls`, `I3  2023-2.xls` | Esquema DIRCE v1. Doble espacio en nombres `I1`/`I2`. |
| `24-1` | 3 `.xlsx` | `Reporte de aprobados_desaprobados I1 2024-1.xlsx`, `I2 2024-1.xlsx`, `I3 2024-1.xlsx` | **Esquema DIRCE-TIC `.xlsx` (header `R13`, >600–2,300 merges)**. **Sin retiros separados**. **`% DESA` (col `Z`) tiene error de origen** → recalcular `R/U`. |
| `24-2` | 2 `.xls` | `APROBADOS Y DESAPROBADOS CON RETIROS POR ESPECIALIDAD 2024-2.xls` (**3 hojas**: `I1`, `I2`, `I3`), `... TODAS LAS ESPECIALIDADES  2024-2.xls` | Esquema DIRCE v1. Usar el archivo **por especialidad** (3 hojas) y cruzar sumas con `TODAS LAS ESPECIALIDADES`. |
| **`24-3`** | 1 `.xls` | `REPORTE DE APROBADOS Y DESAPROBADOS 2024-3.xls` | **Esquema Verano v1 (cols `B:M`, `D:E` merged, sin `% DESA`)**. Solo consolidado (`TODAS LAS ESPECIALIDADES`). **`CANT. REG.` = desaprobados (`CANT. DESA. = 0`)**. |
| `25-1` | 3 `.xls` | `Aprobados y desaprobados I1 2025-1.xls`, `I2 2025-1.xls`, `I3 2025-1.xls` | Esquema DIRCE v1. |
| `25-2` | 3 `.xls` + 1 `.pdf` | `reporteCursosI1.xls`, `reporteCursosI2.xls`, `reporteCursosI3.xls`, `REPORTE ALUMNOS MATRICULADOS.pdf` | `.xls`: Esquema DIRCE v1 (**`I1` no tiene col `N` `% DESA`**, cols `B:M`). `.pdf`: 10 págs, 349 filas, 142 cursos, `1,835` alumnos totales (incluye `N° RET. = 335`). |
| **`25-3`** ⚠️ | 3 `.xls` | `APROBADOS I1 2025-3.xls`, `APROBADOS I2 2025-3.xls`, `APROBADOS I3 2025-3.xls` | **¡Espacio en nombre de carpeta `"25-3"`!** **Esquema Verano v2 (`D` sin merge, cols `B:M` con `% DESA`)**. **`CANT. REG.` = desaprobados (`CANT. DESA. = 0`)**. |
| `26-1` | 4 `.xls` | `reporteCursosI1 (20).xls`, `reporteCursosI2 (18).xls`, `reporteCursosI3 (18).xls`, `reporteCursosI4 (1).xls` | Esquema DIRCE v1. **Incluye por primera vez `I4` (Ing. de Inteligencia Artificial, 29 alumnos, 10 filas).** |

### 3.4 Carpeta `data/raw/cargas-horarias\` (8 archivos `.xlsx`, organizados por periodo)

| Subcarpeta | Archivo | Particularidad |
|---|---|---|
| `24-1/` | `CARGA HORARIA 2024-1.xlsx` | Incluye `DNI DOCENTE` y `TIPO`; 326 secc. (`320/362` cruce actas). |
| `24-2/` | `CARGA HORARIA 2024-2.xlsx` | Incluye `DNI` y `TIPO CLASE`; 331 secc. (`324/357` cruce actas). |
| `24-3/` | `CARGA HORARIA 2024-3.xlsx` | Verano sin DNI; 25 secc. (`24/24` cruce actas). |
| `25-2/` | `CARGA OFICIAL 25-2.xlsx` | Sin DNI (se resuelve por firma de nombre); 337 secc. (`335/349` cruce actas). |
| `25-3/` | `carga_horaria_2025-3_consolidada.xlsx` | Verano (`DNI` ignorado por bug de arrastre en `BMA03-U`); 23 secc. (`23/23` cruce). |
| `26-1/` | `CARGA HORARIA 2026-1 Oficial.xlsx` + `... Oficial .xlsx` | Prioriza el archivo sin espacio (con DNI); complementa 1 secc. extra (`351` totales). |
| `26-2/` | `CARGA-HORARIA-2026-II-OFICIAL (1).xlsx` | **357/377 secc. cubiertas**; 2 placeholders `NN` (`SI322-V/W`) y filas `SOLO PARA PC` filtradas. |

### 3.5 Carpeta `data/raw/planes_de_estudio\` (4 `.pdf` + 1 `.csv`)

| Especialidad | Archivo | Tipo / Páginas extraídas | Aporte a `dim_planes_estudio` y `dim_equivalencias` |
|---|---|---|---|
| **`I1` Industrial** | `Plan de estudios Ing Industrial 2026   PLAN ultima version 12-08-26.pdf` | Texto nativo (plan págs 12–14; equiv. págs 17–19) | 62 oblig. + 30 elec. + **6 equivalencias** (`GE606←GE704`, `TE205←TE101`, `TE703←SI503`, `TE903←TE801`, etc.). |
| **`I2` Sistemas** | `260507_Plan de estudios I2 2026 INTEGRADO FINAL (1).pdf` | Texto nativo (plan págs 15–17; equiv. págs 20–21) | 60 oblig. + 23 elec. + **13 equivalencias** (`SI121←SI101`, `SI421←SI607`, `SI422←SI203+SI301`, `SI621←SI704`, `SI624←SI807`, etc.). |
| **`I3` Software** | `PLAN-ESTUDIOS ING SOFTWARE_COMPLETO.pdf` | Texto nativo (plan págs 20–22) | 63 oblig. + 24 elec. (incluye 7° ciclo `SW701–SW709` y `SW112`). |
| **`I4` IA** | `PLAN DE ESTUDIOS DE INTELIGENCIA ARTIFICIAL.pdf` + **`plan_estudios_2026_i4_ia_transcrito.csv`** | **PDF escaneado** (transcrito por visión págs 1–3) | 63 oblig./extracurr. + 22 elec. (ciclos 1–10 completos). |

---

## 4. Trampas de Calidad de Datos (Reglas Obligatorias para los Scripts Python)

| # | Archivo / Familia | Anomalía detectada | Regla de limpieza en Python |
|---:|---|---|---|
| 1 | `24-3` y `25-3` (`.xls`) | En ciclos de verano, `CANT. DESA.` siempre es `0` y los desaprobados están en **`CANT. REG.`**. | `cant_desa_real = cant_desa + cant_reg` cuando `es_verano=True` (o validar `aprob + desa + reg + r_parcial + r_total == matriculados`). |
| 2 | `24-1\*.xlsx` | En `PORCENTAJE DESAPROBADOS` (col `Z`) hay valores erróneos de exportación (ej. `BEF01-V`: `7/26 = 26.92%`, pero col `Z` dice `42.31%`). | Ignorar cols `W` y `Z`; recalcular `pct_aprob = aprob / total` y `pct_desa = desa / total`. Marcar `retiros = NA`. |
| 3 | `vacantes_2026-2_inicial.pdf` y `.md` | **19 secciones duplicadas** en el propio PDF (`BEG01` A/U/V/W/X/Y/Z, `SI601` U..Y, `SI602` U..W, `SI905` U..X). Total bruto = 11,267 vs **desduplicado = 10,762**. Además en el `.md` hay celdas con `<br>` y sección pegada (`)-U` en fila 329). | Desduplicar por `(CODCUR, SECCION)` verificando que `VAC` y `MAT` coincidan. Validar siempre contra los 376 índices del PDF. Nota: `FB401-A` tiene sobre-matrícula (`34 > 32`). |
| 4 | `alumnos_matriculados_2025-3_snapshot.xlsx` | **172 de 700** alumnos tienen **2 cursos en la misma celda** `Curso-Sec`, y códigos básicos tienen **2 dígitos** (`BMA01`, `BQU01`, `BFI01`, `BEG01`) vs **3 dígitos** (`FB101`, `SI501`, `GE801`). | Usar regex `r"([A-Z]{2,3}\d{2,3})([A-Z])\s*\((\d+)\)\s*\(([A-Z])\)"` con `re.findall()` y explotar a formato largo *(1 fila = 1 alumno × 1 curso)*. Verificar `unparsed == 0`. |
| 5 | `forms_matricula_verano_2025-3.xlsx` | - Usar **solo `Respuestas de formulario 1`** (`Chris `, `balla`, `WASA` son recortes operativos; `DiegoNoTocar` reordena columnas).<br>- `Promedio Ponderado` mezcla escala `×1000` (736), `0–20` (196), texto (5) y vacío (11).<br>- Columnas de cursos cambian según `N° DE CURSOS`: `1 → L/M`, `2 → N/O/P/Q`.<br>- Fila `N°=529` (`20250018I`) tiene `curso = "-"` con motivo `2da Desaprobación`. | Normalizar `prom`: si `> 20`, dividir entre `1000`; regex para texto (`1er/2do`). Explotar a formato largo leyendo `L/M` si `N==1` y `(N/O, P/Q)` si `N==2`. Limpiar `codigo_uni.upper().strip()`. |
| 6 | `prioridad_matricula_verano_2025-3.xlsx` | 23 pestañas con espacios inconsistentes (`"Estadística Aplicada - U "`, `"Fisica  I - U "`, `"MODELADO SIST SIMULACION - u"`). Dato desbordado en `S:X` en `ALGEBRA LINEAL - V`. Outlier `NOTA PONDERADA = 46363.0` en `DIFERENCIAL - U` (fila 23). | Detectar pestañas por mapeo normalizado, parsear bloques detectando cabeceras (`REINCORPORADOS`, `JALADOS 1`, `ADELANTO`), ignorar columnas `> 8` y filtrar `nota > 20` tras dividir `×1000`. |
| 7 | `carga_horaria_2025-3_consolidada.xlsx` | `INICIO/FINAL` mezcla fracciones Excel (`0.333 = 08:00`) con horas enteras (`17.0`). `DNI` autoincrementado por arrastre en `BMA03-U` (`41585247..41585250`). `SIST EVAL` vacío en ciencias básicas. | Normalizar horas (`val * 24 if val < 1 else val`). No usar `DNI` como ID único de docente (cruzar con `SIGA - OERA`). Tomar `Vacantes` con `ffill` sobre celdas combinadas `L`. |
| 8 | `Sondeo Software 2025-3` | Fórmulas de Google Sheets guardadas como `__xludf.DUMMYFUNCTION(...)`. | **No recalcular fórmulas Excel**: leer `G:J` directamente con `openpyxl(..., data_only=True)` y contrastar con totales cacheados en `O2:P15`. |
| 9 | `25-3\` y nombres de cursos | La carpeta `"25-3"` tiene espacio antes del guion; nombres de cursos tienen guiones finales (`"ECONOMIA GENERAL-"`), tildes variables y espacios dobles. | Usar `CODCUR` normalizado (`strip().upper().replace(" ", "").replace("-", "")`) como llave primaria universal en todas las tablas. Descubrir rutas dinámicamente con `Path.rglob()`. |
| 10 | Desfases entre reportes | - `25-3`: `MATRICULADOS` snapshot = **872** vs `APROBADOS` actas = **883** (Δ = **+11**: `GE801` +4, `FB305-V` +3, etc.).<br>- `25-2`: `CARGA OFICIAL` no trae `FB501-W`, `SI807-V`, `SI036-Z` ni cursos por equivalencia (`GP/ST/PA/HS`), pero sí `BMA01-Z` y `FB402-U` (que no están en el PDF). | Guardar columna **`fuente_corte`** (`prematricula`, `snapshot_matricula`, `cierre_actas`) y nunca mezclar niveles sin etiquetar. |
| 11 | Cambios de malla y especialidades | **`I4` (IA)** inicia en `26-1` (29 alumnos) y sigue en `26-2` (22 alumnos; ya comparten `BMA01`, `BQU01`, `FB101`, `BIC01`, `BRC01`, `HU102`). **`SW401`** desapareció en `26-2` (0 vac/0 mat). | Incorporar explícitamente `I4` en la proyección de cursos de ciclos 1–3 y verificar el estado curricular de `SW401`. |

### 4.1 Variantes de Esquema en `.xls` (DIRCE) para el parser `ingest_dirce_xls.py`

| Variante | Archivos | Fila cabecera | Col `CURSO` | Col `SECCIÓN` | Col `MATRIC.` | Col `CANT. REG.` | Col `CANT. APROB.` | Col `CANT. DESA.` | `% APROB.` / `% DESA.` |
|---|---|---:|---|---|---|---|---|---|---|
| **DIRCE Regular v1** | `22-2`, `23-1`, `23-2`, `24-2`, `25-1`, `25-2 (I2/I3)`, `26-1` | `R8` | `D:E` (merge) | `F` | `G` | `J` *(0)* | `K` | `L` | `M` / `N` |
| **DIRCE Regular v1b** | `25-2 (I1)` | `R8` | `D:E` (merge) | `F` | `G` | `J` *(0)* | `K` | `L` | `M` / *(ausente)* |
| **DIRCE Verano v1** | `24-3` | `R8` | `D:E` (merge) | `F` | `G` | `J` (**= desa**) | `K` | `L` *(0)* | `M` / *(ausente)* |
| **DIRCE Verano v2** | `25-3 (I1/I2/I3)` | `R8` | `D` (sin merge) | `E` | `F` | `I` (**= desa**) | `J` | `K` *(0)* | `L` / `M` |
| **DIRCE-TIC `.xlsx`** | `24-1 (I1/I2/I3)` | `R13` | `E:J` (merge) | `K:L` | `U:V` (`TOTAL`) | *(ausente)* | `O:Q` | `R:T` | `W:Y` / `Z:AC` (**recalcular!**) |

> **Recomendación:** Detectar automáticamente la variante buscando los textos de cabecera (`CODCUR`/`CURSOS`, `SECCIÓN`, `MATRICULADOS`/`TOTAL`, `CANT. APROB.`) en las filas `6..15` en lugar de *hardcodear* índices fijos.

---

## 5. Reconciliación Cuantitativa del Universo de Verano (`24-3`, `25-3` y Base `26-2`)

### 5.1 Todos los 26 Cursos (29 curso-sección) con Historial de Verano

| Curso-Sec | `24-3` Actas | `25-3` Forms | `Desap`* | `Niv` | `Adel` | `Vac` 25-3 | `Mat` Snap 25-3 | `Actas` 25-3 | `%Conv` (Act/F) | `%Desap` 25-3 | Base `26-2` Mat/Vac (Sec) | Censura 25-3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `BEG01-U` | — | 76 | 16 | 31 | 29 | 40 | 40 | 40 | 53% | 5% | 219 / 225 (7s) | 🔴 **Censurado** |
| `BFI01-U` | — | 24 | 19 | 3 | 1 | 35 | 21 | 21 | 88% | 33% | 421 / 429 (13s) | 🟢 No censurado |
| `BMA01-U` | 43 | 35 | 34 | 1 | 0 | 40 | 36 | 35 | 100% | 46% | 239 / 270 (6s) | 🟢 No censurado |
| `BMA02-U` | 46 | 39 | 22 | 12 | 5 | 40 | 31 | 30 | 77% | 17% | 193 / 203 (5s) | 🟢 No censurado |
| `BMA03-U` | 45 | 28 | 18 | 9 | 1 | 35 | 40 | 40 | **143%** | 12% | 240 / 252 (6s) | 🔴 *Spillover de V* |
| `BMA03-V` | 43 | 105 | 59 | 38 | 6 | 35 | 55 | 56 | 53% | 16% | *(mismo curso)* | 🔴 **Censurado** |
| `BQU01-U` | — | 38 | 31 | 3 | 0 | 35 | 39 | 39 | 103% | 41% | 226 / 264 (9s) | 🔴 **Al tope** |
| `FB101-U` | 45 | 25 | 24 | 1 | 0 | 35 | 42 | 42 | **168%** | 26% | 258 / 297 (7s) | 🔴 *Spillover de V* |
| `FB101-V` | 44 | 78 | 72 | 4 | 0 | 35 | 42 | 42 | 54% | 10% | *(mismo curso)* | 🔴 **Censurado** |
| `FB202-U` | — | 18 | 14 | 3 | 1 | 35 | 17 | 17 | 94% | 18% | 73 / 87 (3s) | 🟢 No censurado |
| `FB301-U` | 45 | 59 | 22 | 19 | 17 | 40 | 41 | 42 | 71% | 29% | 190 / 205 (5s) | 🔴 **Censurado** |
| `FB303-U` | 47 | 82 | 30 | 42 | 10 | 40 | 42 | 42 | 51% | 24% | 180 / 180 (4s) | 🔴 **Censurado** |
| `FB305-U` | 42 | 50 | 31 | 14 | 4 | 30 | 33 | 33 | 66% | 39% | 298 / 352 (8s) | 🔴 **Censurado** |
| `FB305-V` | 45 | 57 | 30 | 20 | 7 | 30 | 35 | 38 | 67% | 24% | *(mismo curso)* | 🔴 **Censurado** |
| `FB403-U` | 40 | 52 | 16 | 28 | 8 | 40 | 39 | 39 | 75% | 41% | 195 / 200 (5s) | 🔴 **Al tope** |
| `FB405-U` | 46 | 62 | 28 | 16 | 18 | 40 | 43 | 43 | 69% | 63% | 124 / 124 (3s) | 🔴 **Censurado** |
| `GE605-U` | 35 | — | — | — | — | — | — | — | — | — | 80 / 80 (2s) | ⚪ Solo `24-3` |
| `GE701-U` | — | 34 | **0** | 25 | 9 | 40 | 28 | 29 | 85% | 17% | 67 / 78 (2s) | 🟢 No censurado |
| `GE801-U` | 39 | 96 | 9 | 50 | 37 | 40 | 42 | 46 | 48% | 48% | 117 / 132 (4s) | 🔴 **Censurado** |
| `GE805-U` | 40 | — | — | — | — | — | — | — | — | — | 52 / 52 (2s) | ⚪ Solo `24-3` |
| `SI205-U` | 40 | 44 | 39 | 3 | 2 | 40 | 41 | 42 | 95% | 29% | 244 / 249 (8s) | 🔴 **Al tope** |
| `SI501-U` | 45 | 78 | 26 | 38 | 13 | 40 | 41 | 41 | 53% | **80%** | 181 / 207 (5s) | 🔴 **Censurado** |
| `SI505-U` | 28 | — | — | — | — | — | — | — | — | — | 115 / 120 (3s) | ⚪ Solo `24-3` |
| `SI601-U` | 49 | **109** | 26 | 62 | 21 | 40 | 45 | 46 | 42% | 48% | 147 / 161 (5s) | 🔴 **Censurado** |
| `SI701-U` | 39 | 66 | 8 | 43 | 15 | 40 | 43 | 44 | 67% | 7% | 108 / 132 (4s) | 🔴 **Censurado** |
| `SI807-U` | 29 | — | — | — | — | — | — | — | — | — | 40 / 40 (1s) | ⚪ Solo `24-3` |
| `TE302-U` | 40 | — | — | — | — | — | — | — | — | — | 81 / 103 (4s) | ⚪ Solo `24-3` |
| `TE401-U` | 46 | 36 | 29 | 5 | 2 | 40 | 36 | 36 | 100% | 47% | 82 / 82 (3s) | 🟢 No censurado |
| `TE501-U` | 44 | — | — | — | — | — | — | — | — | — | 57 / 64 (2s) | ⚪ Solo `24-3` |
| **TOTAL** | **1,005** | **1,291** *(+1 `-`)* | **603** *(+1 `-`)* | **470** | **206** | **865** | **872** | **883** | **68%** | — | — | *12 Reinc. omitidos en cols* |

> `*Desap` suma `1ra + 2da + 3ra Desaprobación`. La diferencia contra `F25-3` corresponde a `Reincorporación` (12 en total: `BQU01`: 4, `BFI01`: 1, `FB301`: 1, `SI501`: 1, etc.).  
> **Totales consolidados por curso multi-sección en `25-3`:** `BMA03`: 133 solicitudes → 96 actas (72%); `FB101`: 103 solicitudes → 84 actas (82%); `FB305`: 107 solicitudes → 71 actas (66%).

### 5.2 Demanda Latente de Software (`Sondeo Software 25-3`) vs. Base `26-2`

| Curso | Votos Sondeo `25-3` | ¿Abrió `25-3`? | Base `26-2` Mat/Vac (Secc) | Observación para `26-3` |
|---|---:|:---:|---|---|
| `SW501` | **22** | ❌ | 40 / 48 (1s) | Principal candidato de Software si se abre curso `SW`. |
| `SW305` | **12** | ❌ | **54 / 54 (2s)** | Lleno al 100% en `26-2`; alta presión de nivelación/repitencia. |
| `SW401` | 8 | ❌ | **0 / 0 (0s)** | **Alerta:** No se ofertó en `26-2` (verificar cambio de malla). |
| `SW303` | 6 | ❌ | 29 / 32 (1s) | Baja masa crítica salvo alta desaprobación en `26-2`. |
| `SW407` | 6 | ❌ | 40 / 55 (2s) | Potencial candidato secundario. |
| `SI505` | 3 | ❌ *(sí en `24-3`: 28)* | 115 / 120 (3s) | Curso compartido con `I2`; revisar en Arquetipo D. |
| `SW301` | 3 | ❌ | 19 / 39 (1s) | Baja demanda esperada. |
| `SW503` | 3 | ❌ | 19 / 39 (1s) | Baja demanda esperada. |
| `SW505` | 3 | ❌ | 2 / 23 (1s) | Muy baja masa crítica (`2` matriculados en `26-2`). |
| `SW403` | 2 | ❌ | 34 / 39 (1s) | Baja demanda esperada. |
| `SW405` | 2 | ❌ | 33 / 48 (1s) | Baja demanda esperada. |
| `SW507` | 2 | ❌ | 23 / 26 (1s) | Baja demanda esperada. |
| `HU501` | 1 | ❌ | 36 / 45 (1s) | Demanda marginal. |

---

## 6. Mapeo de Modelos de Predicción por Curso (6 Arquetipos)

Dado que cada curso responde a dinámicas distintas y tenemos `n = 2` veranos observados, se proponen **6 familias de modelos** asignadas de forma **única por curso**.

### 6.1 Definición de Arquetipos

| Arquetipo | Criterio empírico (`25-3` Forms) | Ecuación / Estructura del Modelo Recomendado | Target principal | Features clave |
|---|---|---|---|---|
| **A — Desaprobación pura** | `>= 75%` motivos son desaprobación | $D_c = \alpha_c \cdot (\text{Mat}_{c,26\text{-}2} \cdot \hat{p}_{\text{desap},c,26\text{-}2}) + \beta_c \cdot \text{Ret}_{c,26\text{-}2} + \gamma_c \cdot \text{Rezago}_c$ *(con prior jerárquico en $\alpha_c$ entre cursos A, ajustado por censura en `25-3`)* | `y_demanda_bruta` (+ `y_cap`) | `mat_26-2`, `p_desap_26-2` (proy./real), `p_ret_26-2`, `stock_desap_26-1`, `delta_I4` (si ciclo 1–2). |
| **B — Híbrido** | Desaprobación `30%–74%` y Nivelación+Adelanto `26%–70%` | **Modelo de 2 componentes:** $D_c = D_c^{(\text{desap})} + D_c^{(\text{hab})}$, donde $D_c^{(\text{hab})} = \theta_c \cdot \text{StockHab}_{c,26\text{-}2}$ | `y_demanda_bruta` (+ `y_cap`) | Todo lo de A + `aprobados_prereq_26-2`, `aprobados_prereq_26-1`, `mat_curso_26-2` (para descontar los que ya lo llevan), ratio `desap/hab` de `25-3`. |
| **C — Nivelación / Adelanto** | `>= 75%` motivos son `Nivelación + Adelanto` | $D_c = \theta_c \cdot \text{StockHab}_{c,26\text{-}2} + \alpha_c \cdot \text{Desap}_{c,26\text{-}2}$ *(priorizado en el **stock habilitado**, NO en desaprobados)* | `y_demanda_bruta` (+ `y_cap`) | `flujo_aprobados_prereq` últimos 2–3 ciclos, `saturacion_26-2` (`mat/vac`), demanda `25-3` por cada 100 habilitados. |
| **D — Intermitentes / Rotativos** | Abrió en `24-3` pero NO en `25-3` | **Modelo *Hurdle* (2 etapas):** Etapa 1 `P(abre | D_hat >= umbral, oferta)`; Etapa 2 `E[D | abre]` usando $\alpha, \theta$ **transferidos** (*pooled*) desde el arquetipo homólogo (A/B/C) según su `% desaprobación` histórico (`22-2..26-1`) | `P(abrir)` + `E[D | abrir]` | `mat_26-2`, `mat/vac_26-2`, `p_desap_hist`, `actas_24-3`, afinidad con departamento (`GE/SI/TE`). |
| **E — Emergentes (`SW*`, `IA*`)** | Cursos de especialidades nuevas o con demanda en sondeo pero sin apertura | **Regla umbral + proxy por cohorte:** $\hat{D}_c = \text{votos\_ajustados} + \alpha_{\text{pool}} \cdot \text{Desap}_{c,26\text{-}2} + \theta_{\text{pool}} \cdot \text{Hab}_{c,26\text{-}2}$; si $\hat{D}_c \ge \text{umbral}$ → recomendar apertura piloto | `P(abrir)` + rango `[P10, P90]` | `mat_26-2`, `saturacion_26-2`, `sondeo_sw_25-3` (y `26-3` cuando exista), crecimiento cohorte `I3`/`I4`. |
| **F — Demanda nula estructural** | ~100+ cursos nunca abiertos en `24-3`/`25-3` y sin votos | **Regla determinista `D = 0`**, con monitor de anomalías (`flag` si `mat_26-2/vac_26-2 >= 0.98` y `p_desap >= 0.40`, o si aparece en sondeo `26-3`). | `0` *(flag de alerta)* | `mat_26-2`, `p_desap_hist`, menciones en sondeo `26-3`. |

> **Ajuste por sobre-demanda y límite de 2 cursos por alumno:** En la capa final (`reconcile_constraints.py`), la suma de demandas efectivas capturadas `∑ E[mat_c]` debe compararse con el techo físico y comportamental: `N_alumnos_verano × ~1.25 cursos/alumno` (en `25-3`: `700 × 1.246 = 872`).

### 6.2 Asignación Específica por Curso (26 Cursos Históricos + Principales Candidatos)

| `CODCUR` | Nombre | Arquetipo | Censura `25-3` | Particularidad obligatoria del modelo único |
|---|---|---:|:---:|---|
| `BMA01` | Cálculo Diferencial | **A** | No | 97% desaprobación. Incluir impacto **`I4`** (29 en `26-1`). Serie larga `22-2..26-1` estable. |
| `FB101` | Geometría Analítica | **A** | Sí (V) + Spillover (U) | Modelar **agregado** (`U+V`). 93% desaprobación; suele requerir **2 secciones**. Incluir impacto **`I4`**. |
| `BQU01` | Química I | **A** | Al tope | 82% desaprobación + **4 reincorporaciones** (`10%`). Incluir impacto **`I4`**. |
| `BFI01` | Física I | **A** | No | 79% desaprobación; masa `26-2` altísima (`421` mat, 13 secciones). *Solo abrió en `25-3` (`21`)*: validar umbral de apertura y varianza docente. |
| `FB202` | Química II | **A** | No | 78% desaprobación, pero `mat_26-2` bajo (`73` mat). **Riesgo de no abrir** (`17` en `25-3`, justo al borde). Usar distribución Poisson/Binomial Negativa. |
| `SI205` | Algoritmia y Est. Datos | **A** | Al tope | 89% desaprobación; compartido `I2` + `I3` (verificar si `I1` no lleva). Usar `% desap` separado por `I2` vs `I3`. |
| `TE401` | Termodinámica | **A** | No | 81% desaprobación; exclusivo **`I1`**; `26-2` lleno al 100% (`82/82`). Conversión Forms → Actas fue **100%**. |
| `BMA02` | Cálculo Integral | **B** | No | Híbrido (56% desap / 31% niv / 13% adel); depende de `BMA01`. Modelar `I1/I2/I3` + posible primer arrastre `I4`. |
| `BMA03` | Álgebra Lineal | **B** | Sí (V) + Spillover (U) | Modelar **agregado** (`U+V`, 133 solicitudes → 96 actas). Suele requerir **2–3 secciones**. Depende de `FB101`. |
| `FB301` | Matemática Discreta | **B** | Sí | 37% desap / 32% niv / 29% adel. Depende de `BMA03` (flujo fuerte `I1/I2/I3`). |
| `FB303` | Cálculo Multivariable | **B** | Sí | 37% desap / **51% niv** / 12% adel. `26-2` lleno 100% (`180/180`). Componente `StockHab` domina sobre desaprobados. |
| `FB305` | Estadística y Prob. | **B** | Sí (U+V) | Modelar **agregado** (`U+V`, 107 solicitudes → 71 actas). Suele requerir **2 secciones**. Alta masa `26-2` (`298`). |
| `FB403` | Ecuaciones Diferenciales | **B** | Al tope | 31% desap / **54% niv** / 15% adel. Depende de `FB303`. `26-2` al 97.5% (`195/200`). |
| `FB405` | Estadística Aplicada | **B** | Sí | 45% desap / 26% niv / 29% adel. **Casi 100% `I2`** (`42/43` en `25-3`!). `26-2` lleno 100% (`124/124`). **Modelar con serie de `I2`, no total facultad.** |
| `SI501` | Inv. de Operaciones I | **B** | Sí | 33% desap / 49% niv / 17% adel. Compartido `I1 + I2` (50/50). Ojo: altísima desaprobación en verano `25-3` (**80%**). |
| `BEG01` | Economía General | **C** | Sí | 79% niv+adel (solo 21% desap). Abrió solo en `25-3` y llenó al 100% (`76` sol.). Depende de ciclos bajos `I1/I2/I3`. |
| `GE701` | Logística Empresarial | **C** | No | **0% desaprobación**, 100% niv+adel. **Exclusivo `I1`**. Modelar **100% con stock habilitado `I1`**. |
| `GE801` | Planeam. y Gestión Est. | **C** | Sí | 91% niv+adel (`50 niv + 37 adel`, 96 sol.!). `26-2` al 89% (`117/132`). `I1 + I2` (peso mayor `I2`: 34/46 en `25-3`). |
| `SI601` | Inv. de Operaciones II | **C** | Sí | **Curso #1 más pedido en `25-3` (`109` solicitudes)**; 76% niv+adel. Depende de `SI501` (y recordar que `25-3` tuvo 80% desap en `SI501`). |
| `SI701` | Modelado Sist. y Sim. | **C** | Sí | 88% niv+adel (`43 niv + 15 adel`). Depende de `SI601`. Compartido `I1 + I2` (mayor peso `I1`: 29/44). |
| `GE605` | Sist. y Gestión Financiera | **D** | N/A | Abrió en `24-3` (35), no en `25-3`. `26-2`: `80/80` (100% lleno). Evaluar proxy de `C`/`B` + confirmación oferta. |
| `GE805` | Mercadotecnia | **D** | N/A | Abrió en `24-3` (40), no en `25-3`. `26-2`: `52/52` (100% lleno). Evaluar proxy de `C`. |
| `SI505` | Diseño de Base de Datos | **D** | N/A | Abrió en `24-3` (28), no en `25-3`, pero recibió 3 votos en Sondeo `SW`. `26-2`: `115/120`. |
| `SI807` | Sist. Inteligencia Negocio | **D** | N/A | Abrió en `24-3` (29), no en `25-3`. `26-2`: `40/40` (100% lleno, solo 1 sección). |
| `TE302` | Diseño Asist. por Comp. | **D** | N/A | Abrió en `24-3` (40), no en `25-3`. `26-2`: `81/103`. Exclusivo `I1`. |
| `TE501` | Electric. y Electr. Ind. | **D** | N/A | Abrió en `24-3` (44), no en `25-3`. `26-2`: `57/64`. Exclusivo `I1`. |
| `SW501`, `SW305`, `SW407`, `SW303` | Núcleo Software | **E** | N/A | Sin apertura previa, pero con votos en `Sondeo SW 25-3` y `SW305` lleno (`54/54`). Esperar sondeo `26-3` para decisión final. |
| `IA001`, `BIC01`, `BRC01`, `HU102` | Impacto nueva esp. `I4` / Básicos | **E / F** | N/A | Monitorear si `I4` (22–29 alumnos) genera masa crítica en básicos no abiertos (`BIC01`: 272 mat `26-2` + `I4`, `BRC01`, `HU102`). |
| Resto (~100+ cursos) | Talleres, electivos, últimos ciclos | **F** | N/A | Predicción base `0`, con alerta automática si hay saturación crítica + alta desaprobación en `26-2` o votos en sondeo `26-3`. |

---

## 7. Arquitectura Python Implementada (`uv` + Parquet/CSV)

### 7.1 Entorno Actual
- **Python `3.13.3`**, gestionado con **`uv`** (`pyproject.toml` / `uv.lock`): `pandas`, `numpy`, `pyarrow`, `openpyxl`, `xlrd`, `pypdf`.

### 7.2 Flujo del Pipeline de Datos y Modelado

```mermaid
flowchart LR
    RAW["data/raw/ (54 archivos únicos: Actas, Cargas, Planes PDF, Vacantes)"] --> ING["src/ingest_*.py (ETL modular)"]
    ING --> SILVER["data/silver/ (Parquet + CSV normalizados)"]
    SILVER --> QA["src/validate_qa.py (20/20 checks PASS)"]
    SILVER --> DOC["src/model_docentes.py (Two-Way Huber-IRLS: 184 profs)"]
    DOC --> EST["estimate_actas_26_2.py (Actas 26-2 + equiv. + doc.)"]
    SILVER --> BT["validate_backtest_25_3.py (Backtest ciego vs Forms)"]
    EST --> GOLD["data/gold/features_verano_26_3_base"]
    GOLD --> OUT["outputs/ (backtest_25_3/, docentes/, estimado_26_2/)"]
```

### 7.3 Estructura Actual de Scripts Python

```text
tefiis-proyecciones/
├── config.py                      # Rutas a data/raw/, parámetros docentes y arquetipos A..F
├── run_etl.py                     # Orquestador ETL + validación QA (20/20 PASS en ~5 s)
├── validate_backtest_25_3.py      # Backtest temporal libre de fuga sobre Verano 25-3
├── estimate_actas_26_2.py         # Clasificación docente + estimado 26-2 + features 26-3
├── src/
│   ├── utils_normalize.py         # Normalización CODCUR, periodos, especialidades, docentes, DNI, notas, horas
│   ├── ingest_dirce.py            # Lee los 27 archivos de aprobados (.xls/.xlsx) 22-2..26-1 (+ futuro 26-2)
│   ├── ingest_vacantes.py         # Parsea 26-2.md (desduplica 24 secciones), PDF 25-2, cargas 25-2/25-3 y OERA
│   ├── ingest_docentes.py         # Ingesta recursiva data/raw/cargas_horarias/ (24-1..26-2) e identidad docente
│   ├── ingest_planes.py           # Parsea planes PDF oficiales (I1..I4) y equivalencias de malla
│   ├── ingest_verano_25_3.py      # Embudo 25-3: Forms (long), Prioridad (23 hojas), Matriculados y Sondeo SW
│   ├── ingest_mallas.py           # Catálogo maestro dim_cursos (368 cursos) con planes PDF y equivalencias
│   ├── ingest_futuros.py          # Detección automática de censos/sondeos 26-3 en inputs_futuros/
│   ├── model_docentes.py          # Modelo Two-Way Fixed Effects Huber-IRLS Ridge (Opción A) de efecto docente
│   ├── models_verano.py           # Motor estructural de predicción por arquetipo (A..F)
│   └── validate_qa.py             # 20 checks automáticos de reconciliación e integridad
├── inputs_futuros/                # Colocar aquí el censo / sondeo 26-3 cuando llegue
├── data/
│   ├── raw/                       # 54 archivos únicos normalizados originales
│   ├── silver/                    # Tablas limpias (.parquet y csv/)
│   ├── gold/                      # base_cursos_26_3 y features_verano_26_3_base
│   └── qa/                        # qa_report.json y qa_summary.md
└── outputs/
    ├── backtest_25_3/             # prediccion_verano_25_3.csv y resumen_backtest_25_3.md
    ├── docentes/                  # perfil_docentes*.csv y resumen_docentes.md
    └── estimado_26_2/             # estimado_actas_2026_2*.csv y resumen_estimado_26_2.md
```

### 7.4 Esquema de Tablas Normalizadas (`data/silver/` y `data/gold/`)

| Tabla | Llave primaria | Registros | Fuentes |
|---|---|---:|---|
| `dim_cursos` | `(codcur)` | 368 | Planes PDF `I1..I4`, `proyecciones_historicas/`, `Proyecciones 2025-2`, actas y `26-2` |
| `dim_planes_estudio` | `(especialidad, codcur)` | 347 | `data/raw/planes_estudio/` (`I1`, `I2`, `I3`, `I4` transcrito) |
| `dim_equivalencias` | `(especialidad, codcur_nuevo, codcur_antiguo)` | 19 | Tablas de equivalencia PDF `I1` e `I2` |
| `fact_actas_seccion` | `(periodo, es_verano, especialidad, codcur, seccion)` | 4,871 | 27 archivos en `actas_dirce/` (`22-2..26-1`) |
| `fact_actas_curso` | `(periodo, codcur)` | 1,221 | Consolidado limpio sin doble conteo de `24-2` |
| `fact_vacantes_seccion` | `(periodo, codcur, seccion)` | 749 | `PDF 25-2`, `CARGA 25-3`, `2026-2.md` (377 únicas, 24 dups removidos) |
| `fact_carga_docentes` | `(periodo, codcur, seccion)` | 1,750 | `data/raw/cargas_horarias/` (`24-1..26-2`, 205 docentes únicos) |
| `fact_docente_seccion_actas` | `(periodo, codcur, seccion)` | 1,374 | Cruce de cargas docentes con actas (`1,361` válidos) |
| `fact_verano_solicitudes_25_3` | `(codigo_uni, codcur, seccion)` | 1,292 | `forms_matricula_verano_2025-3.xlsx` (948 alumnos) |
| `fact_verano_matriculados_25_3` | `(codigo_uni, codcur, seccion)` | 872 | `alumnos_matriculados_2025-3_snapshot.xlsx` (700 alumnos) |
| `fact_verano_prioridad_25_3` | `(codcur, seccion, codigo_uni)` | 1,163 | `prioridad_matricula_verano_2025-3.xlsx` (23 hojas) |
| `fact_sondeo_sw_25_3` | `(codigo_uni, codcur, prioridad)` | 75 | `Sondeo Software 2025-3` (13 cursos) |
| `dim_resumen_especialidad` | `(periodo, especialidad)` | — | `PDF 25-2` (`1,835`) y `2026-2.md` (`1,854`) |
| `gold/features_verano_26_3_base` | `(codcur)` | 154 | Listo para conectar el censo `26-3` (`departamento`: 0 nulos) |

---

## 8. Estado de Ejecución y Resultados Validados

1. **ETL y QA (`run_etl.py`):** ✅ **`20/20 PASS`** (`~5.3 s`, estado `FASE_1_BASE`).
2. **Backtest Verano `25-3` (`validate_backtest_25_3.py`):** ✅ Ciego vs Actas `WAPE = 20.39%` (`14.09%` con cap real, `R² = 0.7959`); **con Forms `25-3`: `MAE = 3.55`, `WAPE = 8.05%`, `R² = 0.9284`**.
3. **Modelo Docente y Estimación `26-2` (`estimate_actas_26_2.py`):** ✅ Backtest `<=25-2 → 26-1`: `MAE % desa` `11.05 → 8.44 pp`, **`R² 0.2294 → 0.5681`** (`0.5687` en `# desap`). Totales `26-2` (`11,505` matrículas): **`9,252` aprob. (`80.4%`), `1,840` desap. (`16.0%`), `413` ret. (`3.6%`)**.
4. **Siguiente paso (Fase 2 — Oficial):**
   - Colocar **actas finales `26-2`** en `data/raw/actas_dirce/26-2/` (cuando estén disponibles).
   - Colocar **censo / sondeo de intención `26-3`** en `inputs_futuros/` con `26-3` en el nombre y re-ejecutar `run_etl.py` + modelo final de `26-3`.
