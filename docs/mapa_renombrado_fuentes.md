# Mapa de Renombrado y Normalización de Archivos Fuente

Registro auditable 1-a-1 de la reestructuración de `data/raw/` y `docs/` 
(`56` archivos originales → **`54` archivos fuente únicos normalizados** + `2` duplicados exactos eliminados).

## Convención de nombres
- Carpetas y archivos en **`lowercase_snake_case`**, ASCII sin tildes, sin espacios ni sufijos `(1)`/`(20)`.
- Periodos siempre en formato numérico: `YY-N` en subcarpetas (`25-3`, `26-2`) y `YYYY-N` en nombres de archivo (`2025-3`, `2026-2`).
- Especialidades normalizadas: `i1_industrial`, `i2_sistemas`, `i3_software`, `i4_ia`.

## Tabla de equivalencias (`original → normalizado`)

| Acción | Ruta original | Ruta normalizada | Bytes | SHA256 (12) | Nota |
|:---:|---|---|---:|:---:|---|
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/22-2/reporte aprobados y desaprobados I1 2022-2.xls` | `data/raw/actas_dirce/22-2/actas_2022-2_i1.xls` | 192,512 | `E6B461E75642` | Actas DIRCE 22-2 I1 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/22-2/reporte aprobados y desaprobados I2 2022-2.xls` | `data/raw/actas_dirce/22-2/actas_2022-2_i2.xls` | 197,120 | `4C18C85BE224` | Actas DIRCE 22-2 I2 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/23-1/reporte aprobados y desaprobados I1  2023-1.xls` | `data/raw/actas_dirce/23-1/actas_2023-1_i1.xls` | 219,648 | `86DF952F33C2` | Actas DIRCE 23-1 I1 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/23-1/reporte aprobados y desaprobados I2  2023-1.xls` | `data/raw/actas_dirce/23-1/actas_2023-1_i2.xls` | 193,536 | `EFA2B39E3523` | Actas DIRCE 23-1 I2 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/23-1/reporte aprobados y desaprobados I3 2023-1.xls` | `data/raw/actas_dirce/23-1/actas_2023-1_i3.xls` | 134,656 | `15C57B37A0E0` | Actas DIRCE 23-1 I3 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/23-2/reporte aprobados y desaprobados I1  2023-2.xls` | `data/raw/actas_dirce/23-2/actas_2023-2_i1.xls` | 191,488 | `88AC9B3601B9` | Actas DIRCE 23-2 I1 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/23-2/reporte aprobados y desaprobados I2  2023-2.xls` | `data/raw/actas_dirce/23-2/actas_2023-2_i2.xls` | 198,656 | `6F1F19233BD0` | Actas DIRCE 23-2 I2 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/23-2/reporte aprobados y desaprobados I3  2023-2.xls` | `data/raw/actas_dirce/23-2/actas_2023-2_i3.xls` | 136,192 | `B4433853A7B6` | Actas DIRCE 23-2 I3 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/24-1/Reporte de aprobados_desaprobados I1 2024-1.xlsx` | `data/raw/actas_dirce/24-1/actas_2024-1_i1.xlsx` | 146,223 | `168D64CD879F` | Actas TIC 24-1 I1 (col Z %desa corrupta -> recalc) |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/24-1/Reporte de aprobados_desaprobados I2 2024-1.xlsx` | `data/raw/actas_dirce/24-1/actas_2024-1_i2.xlsx` | 149,434 | `97DB9066AFA2` | Actas TIC 24-1 I2 (col Z %desa corrupta -> recalc) |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/24-1/Reporte de aprobados_desaprobados I3 2024-1.xlsx` | `data/raw/actas_dirce/24-1/actas_2024-1_i3.xlsx` | 117,223 | `BDBD8EB5AE91` | Actas TIC 24-1 I3 (col Z %desa corrupta -> recalc) |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/24-2/APROBADOS Y DESAPROBADOS CON RETIROS POR ESPECIALIDAD 2024-2.xls` | `data/raw/actas_dirce/24-2/actas_2024-2_por_especialidad.xls` | 499,712 | `A59E3082D838` | Actas DIRCE 24-2 I1+I2+I3 con retiros |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/24-2/APROBADOS Y DESAPROBADOS CON RETIROS TODAS LAS ESPECIALIDADES  2024-2.xls` | `data/raw/actas_dirce/24-2/actas_2024-2_todas.xls` | 219,136 | `90A4E81A30BD` | Actas DIRCE 24-2 consolidado (cross-check) |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/24-3/REPORTE DE APROBADOS Y DESAPROBADOS 2024-3.xls` | `data/raw/actas_dirce/24-3/actas_2024-3_todas.xls` | 138,752 | `8B163E8D5740` | Actas Verano 24-3 (desap. en CANT. REG.) |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25-1/Aprobados y desaprobados I1 2025-1.xls` | `data/raw/actas_dirce/25-1/actas_2025-1_i1.xls` | 168,960 | `51B50B5D4A3D` | Actas DIRCE 25-1 I1 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25-1/Aprobados y desaprobados I2 2025-1.xls` | `data/raw/actas_dirce/25-1/actas_2025-1_i2.xls` | 188,928 | `1FD091125319` | Actas DIRCE 25-1 I2 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25-1/Aprobados y desaprobados I3 2025-1.xls` | `data/raw/actas_dirce/25-1/actas_2025-1_i3.xls` | 152,576 | `D6726BB5A43E` | Actas DIRCE 25-1 I3 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25-2/reporteCursosI1.xls` | `data/raw/actas_dirce/25-2/actas_2025-2_i1.xls` | 170,496 | `D283D7CAD84F` | Actas DIRCE 25-2 I1 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25-2/reporteCursosI2.xls` | `data/raw/actas_dirce/25-2/actas_2025-2_i2.xls` | 192,000 | `F5260E2FFFB2` | Actas DIRCE 25-2 I2 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25-2/reporteCursosI3.xls` | `data/raw/actas_dirce/25-2/actas_2025-2_i3.xls` | 155,648 | `6F3AF9E1B0B9` | Actas DIRCE 25-2 I3 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25 -3/APROBADOS I1 2025-3.xls` | `data/raw/actas_dirce/25-3/actas_2025-3_i1.xls` | 137,216 | `184F3CA74BEE` | Actas Verano 25-3 I1 (carpeta sin espacio) |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25 -3/APROBADOS I2 2025-3.xls` | `data/raw/actas_dirce/25-3/actas_2025-3_i2.xls` | 137,216 | `A6E01B322E24` | Actas Verano 25-3 I2 (carpeta sin espacio) |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25 -3/APROBADOS I3 2025-3.xls` | `data/raw/actas_dirce/25-3/actas_2025-3_i3.xls` | 136,192 | `C5ED256A5DB1` | Actas Verano 25-3 I3 (carpeta sin espacio) |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/26-1/reporteCursosI1 (20).xls` | `data/raw/actas_dirce/26-1/actas_2026-1_i1.xls` | 186,880 | `B4135F8F93B1` | Actas DIRCE 26-1 I1 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/26-1/reporteCursosI2 (18).xls` | `data/raw/actas_dirce/26-1/actas_2026-1_i2.xls` | 193,024 | `63B450EAFF9F` | Actas DIRCE 26-1 I2 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/26-1/reporteCursosI3 (18).xls` | `data/raw/actas_dirce/26-1/actas_2026-1_i3.xls` | 161,792 | `0DC5E1AB7C0A` | Actas DIRCE 26-1 I3 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/26-1/reporteCursosI4 (1).xls` | `data/raw/actas_dirce/26-1/actas_2026-1_i4.xls` | 135,680 | `7E425EFF5B34` | Actas DIRCE 26-1 I4 (IA primera aparición) |
| `MOVER` | `data/raw/cargas-horarias/24-1/CARGA HORARIA 2024-1.xlsx` | `data/raw/cargas_horarias/24-1/carga_horaria_2024-1.xlsx` | 48,058 | `3D56659C7706` | Carga horaria docente 24-1 |
| `MOVER` | `data/raw/cargas-horarias/24-2/CARGA HORARIA 2024-2.xlsx` | `data/raw/cargas_horarias/24-2/carga_horaria_2024-2.xlsx` | 42,623 | `49778A76A934` | Carga horaria docente 24-2 |
| `MOVER` | `data/raw/cargas-horarias/24-3/CARGA HORARIA 2024-3.xlsx` | `data/raw/cargas_horarias/24-3/carga_horaria_2024-3.xlsx` | 171,344 | `9643276AE6DB` | Carga horaria Verano 24-3 |
| `MOVER` | `data/raw/cargas-horarias/25-2/CARGA OFICIAL 25-2.xlsx` | `data/raw/cargas_horarias/25-2/carga_horaria_2025-2_oficial.xlsx` | 45,199 | `D88CF0D132C8` | Carga horaria 25-2 (única copia canónica) |
| `DEDUP` | `data/raw/CARGA OFICIAL 25-2.xlsx` | `data/raw/cargas_horarias/25-2/carga_horaria_2025-2_oficial.xlsx` | 45,199 | `D88CF0D132C8` | Duplicado exacto (SHA256 idéntico) |
| `MOVER` | `data/raw/CARGA HORARIA CONSOLIDADA 2025- III.xlsx` | `data/raw/cargas_horarias/25-3/carga_horaria_2025-3_consolidada.xlsx` | 42,179 | `428A688A9299` | Carga horaria Verano 25-3 (única copia canónica) |
| `DEDUP` | `data/raw/cargas-horarias/25-3/CARGA HORARIA 2025-3.xlsx` | `data/raw/cargas_horarias/25-3/carga_horaria_2025-3_consolidada.xlsx` | 42,179 | `0DA3AA5600B7` | Contenido 100% idéntico (0 celdas distintas) |
| `MOVER` | `data/raw/cargas-horarias/26-1/CARGA HORARIA 2026-1 Oficial.xlsx` | `data/raw/cargas_horarias/26-1/carga_horaria_2026-1_oficial.xlsx` | 148,460 | `A3EDE2F1DDFC` | Carga horaria 26-1 principal (con DNI) |
| `MOVER` | `data/raw/cargas-horarias/26-1/CARGA HORARIA 2026-1 Oficial .xlsx` | `data/raw/cargas_horarias/26-1/carga_horaria_2026-1_sin_dni.xlsx` | 142,994 | `1670A8643963` | Carga horaria 26-1 complementaria (+1 sección) |
| `MOVER` | `data/raw/cargas-horarias/26-2/CARGA-HORARIA-2026-II-OFICIAL (1).xlsx` | `data/raw/cargas_horarias/26-2/carga_horaria_2026-2_oficial.xlsx` | 126,616 | `CF2241E54831` | Carga horaria oficial 26-2 |
| `MOVER` | `data/raw/REPORTE DE APROBADOS POR PERIODO ACADEMICO/25-2/REPORTE ALUMNOS MATRICULADOS.pdf` | `data/raw/vacantes_matriculados/25-2/vacantes_matriculados_2025-2.pdf` | 60,122 | `97C31B950800` | Reporte vacantes/matrícula/retiros 25-2 |
| `MOVER` | `data/raw/REPORTE DE ALUMNOS MATRICULADOS 2025-3.xlsx` | `data/raw/vacantes_matriculados/25-3/alumnos_matriculados_2025-3_snapshot.xlsx` | 29,652 | `F75BB6CFC379` | Snapshot 700 alumnos / 872 mat. Verano 25-3 |
| `MOVER` | `data/raw/REPORTE DE VACANTES 2026-2.md` | `data/raw/vacantes_matriculados/26-2/vacantes_2026-2_consolidado.md` | 24,024 | `6F33DFF0ABAC` | Corte post-rectificación 24/09/2026 (1,854 alumnos) |
| `MOVER` | `data/raw/REPORTE DE VACANTES 2026-II.md` | `data/raw/vacantes_matriculados/26-2/vacantes_2026-2_inicial.md` | 22,291 | `F5A7DE6F0965` | Corte inicial 29/08/2026 (1,768 alumnos) |
| `MOVER` | `data/raw/REPORTE DE VACANTES 2026-II.pdf` | `data/raw/vacantes_matriculados/26-2/vacantes_2026-2_inicial.pdf` | 61,551 | `EDFB79FEB95B` | PDF corte inicial 29/08/2026 |
| `MOVER` | `data/raw/MATRICULA VERANO 25-3 (respuestas).xlsx` | `data/raw/verano_procesos/25-3/forms_matricula_verano_2025-3.xlsx` | 729,415 | `CFD7C6779836` | Forms pre-matrícula 25-3 (948 alumnos) |
| `MOVER` | `data/raw/PRIORIDAD MATRÍCULA VERANO.xlsx` | `data/raw/verano_procesos/25-3/prioridad_matricula_verano_2025-3.xlsx` | 158,232 | `6C94DCFC35FF` | Priorización 23 hojas Verano 25-3 |
| `MOVER` | `data/raw/Sondeo de cursos para el ciclo de nivelación académica 2025-3 Software (respuestas).xlsx` | `data/raw/verano_procesos/25-3/sondeo_software_verano_2025-3.xlsx` | 18,016 | `9A363C5C55A7` | Sondeo Software I3 Verano 25-3 |
| `MOVER` | `data/raw/FIIS - 20253 Horarios REGISTRADO en el SIGA - OERA.xlsx` | `data/raw/verano_procesos/25-3/horarios_siga_oera_2025-3.xlsx` | 13,205 | `0D7D6722892C` | Horarios oficiales registrados SIGA-OERA 25-3 |
| `MOVER` | `data/raw/planes_de_estudio/Plan de estudios Ing Industrial 2026   PLAN ultima version 12-08-26.pdf` | `data/raw/planes_estudio/plan_estudios_2026_i1_industrial.pdf` | 1,484,973 | `B4FDEDBCCA13` | Plan oficial I1 Industrial 2026 |
| `MOVER` | `data/raw/planes_de_estudio/260507_Plan de estudios I2 2026 INTEGRADO FINAL (1).pdf` | `data/raw/planes_estudio/plan_estudios_2026_i2_sistemas.pdf` | 1,527,663 | `927CF6EAF304` | Plan oficial I2 Sistemas 2026 |
| `MOVER` | `data/raw/planes_de_estudio/PLAN-ESTUDIOS ING SOFTWARE_COMPLETO.pdf` | `data/raw/planes_estudio/plan_estudios_2026_i3_software.pdf` | 2,672,072 | `495E6D677206` | Plan oficial I3 Software |
| `MOVER` | `data/raw/planes_de_estudio/PLAN DE ESTUDIOS DE INTELIGENCIA ARTIFICIAL.pdf` | `data/raw/planes_estudio/plan_estudios_2026_i4_ia.pdf` | 1,116,577 | `18F012B3E6FB` | Plan oficial I4 IA (PDF escaneado) |
| `MOVER` | `data/raw/planes_de_estudio/plan_i4_ia_transcrito.csv` | `data/raw/planes_estudio/plan_estudios_2026_i4_ia_transcrito.csv` | 5,641 | `EC9E1A34786E` | Transcripción CSV del PDF escaneado I4 |
| `MOVER` | `data/raw/PROYECCIONES-2026/PROYECCION 24-2 CONSOLIDADO.xlsx` | `data/raw/proyecciones_historicas/proyeccion_2024-2_consolidado.xlsx` | 89,642 | `B505E83CD1DE` | Proyección consolidada 24-2 (departamentos) |
| `MOVER` | `data/raw/PROYECCIONES-2026/PROYECCION I1 2025-II.xlsx` | `data/raw/proyecciones_historicas/proyeccion_2025-2_i1_industrial.xlsx` | 402,020 | `6B452A46E966` | Proyección I1 25-2 (malla fallback) |
| `MOVER` | `data/raw/PROYECCIONES-2026/PROYECCIÓN I2 2025-II.xlsx` | `data/raw/proyecciones_historicas/proyeccion_2025-2_i2_sistemas.xlsx` | 379,579 | `133C08887058` | Proyección I2 25-2 (malla fallback) |
| `MOVER` | `data/raw/PROYECCIONES-2026/PROYECCION I3 2025-II.xlsx` | `data/raw/proyecciones_historicas/proyeccion_2025-2_i3_software.xlsx` | 367,929 | `8232ABFAA1FE` | Proyección I3 25-2 (malla fallback) |
| `MOVER` | `data/raw/Proyecciones 2025-2.xlsx` | `data/raw/proyecciones_historicas/proyeccion_2025-2_malla_creditos.xlsx` | 89,986 | `53B3E45679C7` | Malla y créditos I2 25-2 |
| `MOVER` | `MAPEO_DATOS_PROYECCION_26-3.md` | `docs/mapeo_datos_proyeccion_26-3.md` | 46,767 | `2031E5D445A8` | Mapeo maestro de datos y modelos |
| `MOVER` | `CONSIDERACIONES_CAMBIOS_NO_DOCUMENTADOS.md` | `docs/cambios_curriculares_no_documentados.md` | 6,785 | `43608CF168BB` | Registro CND-001/CND-002 |
