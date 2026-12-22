"""Configuración central del pipeline ETL FIIS-UNI (Proyecciones Verano 26-3)."""

from pathlib import Path

# Rutas principales
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SILVER_DIR = DATA_DIR / "silver"
SILVER_CSV_DIR = SILVER_DIR / "csv"
QA_DIR = DATA_DIR / "qa"

# Carpetas de entrada
ACTAS_ROOT = RAW_DIR / "REPORTE DE APROBADOS POR PERIODO ACADEMICO"
PROYECCIONES_DIR = RAW_DIR / "PROYECCIONES-2026"
FUTUROS_DIR = BASE_DIR / "inputs_futuros"

# Archivos base en data/raw/
FILE_CARGA_25_3 = RAW_DIR / "CARGA HORARIA CONSOLIDADA 2025- III.xlsx"
FILE_OERA_25_3 = RAW_DIR / "FIIS - 20253 Horarios REGISTRADO en el SIGA - OERA.xlsx"
FILE_FORMS_25_3 = RAW_DIR / "MATRICULA VERANO 25-3 (respuestas).xlsx"
FILE_PRIORIDAD_25_3 = RAW_DIR / "PRIORIDAD MATRÍCULA VERANO.xlsx"
FILE_MATRICULADOS_25_3 = RAW_DIR / "REPORTE DE ALUMNOS MATRICULADOS 2025-3.xlsx"
FILE_SONDEO_SW_25_3 = (
    RAW_DIR / "Sondeo de cursos para el ciclo de nivelación académica 2025-3 Software (respuestas).xlsx"
)
FILE_CARGA_25_2 = RAW_DIR / "CARGA OFICIAL 25-2.xlsx"
FILE_PROY_25_2 = RAW_DIR / "Proyecciones 2025-2.xlsx"
FILE_VACANTES_26_2_MD = RAW_DIR / "REPORTE DE VACANTES 2026-2.md"
FILE_VACANTES_26_2_MD_INICIAL = RAW_DIR / "REPORTE DE VACANTES 2026-II.md"
FILE_VACANTES_26_2_PDF = RAW_DIR / "REPORTE DE VACANTES 2026-II.pdf"
FILE_VACANTES_25_2_PDF = ACTAS_ROOT / "25-2" / "REPORTE ALUMNOS MATRICULADOS.pdf"

# Parámetros operativos (ajustables para escenarios 26-3)
TARGET_PERIODO = "26-3"
BASE_PERIODO = "26-2"
MAX_CURSOS_VERANO = 2
MIN_ALUMNOS_ABRIR = 15
CAP_SECCION_DEFAULT = 40

# Mapeo de arquetipos por curso (basado en análisis empírico 24-3 y 25-3)
ARQUETIPO_CURSO = {
    # A: Desaprobación pura (>=75% motivos desaprobación)
    "BMA01": "A_DESAPROBACION",
    "FB101": "A_DESAPROBACION",
    "BQU01": "A_DESAPROBACION",
    "BFI01": "A_DESAPROBACION",
    "FB202": "A_DESAPROBACION",
    "SI205": "A_DESAPROBACION",
    "TE401": "A_DESAPROBACION",
    # B: Híbrido (Desaprobación + Nivelación/Adelanto)
    "BMA02": "B_HIBRIDO",
    "BMA03": "B_HIBRIDO",
    "FB301": "B_HIBRIDO",
    "FB303": "B_HIBRIDO",
    "FB305": "B_HIBRIDO",
    "FB403": "B_HIBRIDO",
    "FB405": "B_HIBRIDO",
    "SI501": "B_HIBRIDO",
    # C: Nivelación / Adelanto (>=75% motivos niv+adel)
    "BEG01": "C_NIVELACION_ADELANTO",
    "GE701": "C_NIVELACION_ADELANTO",
    "GE801": "C_NIVELACION_ADELANTO",
    "SI601": "C_NIVELACION_ADELANTO",
    "SI701": "C_NIVELACION_ADELANTO",
    # D: Intermitentes (abrieron solo en 24-3)
    "GE605": "D_INTERMITENTE",
    "GE805": "D_INTERMITENTE",
    "SI505": "D_INTERMITENTE",
    "SI807": "D_INTERMITENTE",
    "TE302": "D_INTERMITENTE",
    "TE501": "D_INTERMITENTE",
    # E: Emergentes (Software con votos en sondeo + IA)
    "SW501": "E_EMERGENTE",
    "SW305": "E_EMERGENTE",
    "SW401": "E_EMERGENTE",
    "SW303": "E_EMERGENTE",
    "SW407": "E_EMERGENTE",
    "SW301": "E_EMERGENTE",
    "SW503": "E_EMERGENTE",
    "SW505": "E_EMERGENTE",
    "SW403": "E_EMERGENTE",
    "SW405": "E_EMERGENTE",
    "SW507": "E_EMERGENTE",
    "IA001": "E_EMERGENTE",
}

# Mapeo de pestañas de PRIORIDAD MATRÍCULA VERANO.xlsx -> (CODCUR, SECCION)
PRIORIDAD_SHEET_MAP = {
    "DIFERENCIAL - U": ("BMA01", "U"),
    "INTEGRAL - U": ("BMA02", "U"),
    "ALGEBRA LINEAL - U": ("BMA03", "U"),
    "ALGEBRA LINEAL - V": ("BMA03", "V"),
    "GEOMETRIA ANALITICA - U": ("FB101", "U"),
    "GEOMETRIA ANALITICA - V": ("FB101", "V"),
    "MATEMATICA DISCRETA - U": ("FB301", "U"),
    "ESTADISTICA Y PROBABILIDADES- U": ("FB305", "U"),
    "ESTADISTICA Y PROBABILIDADES- V": ("FB305", "V"),
    "CALCULO MULTIVARIABLE - U": ("FB303", "U"),
    "ECUACIONES DIFERENCIALES - U": ("FB403", "U"),
    "ESTADISTICA APLICADA - U": ("FB405", "U"),
    "FISICA I - U": ("BFI01", "U"),
    "QUIMICA 1 - U": ("BQU01", "U"),
    "QUIMICA 2 - U": ("FB202", "U"),
    "IO1 - U": ("SI501", "U"),
    "INVEST DE OPERACIONES II - U": ("SI601", "U"),
    "ALGORIT ESTRUC DATOS - U": ("SI205", "U"),
    "MODELADO SIST SIMULACION - U": ("SI701", "U"),
    "PLANEAM GEST ESTRATEGICA - U": ("GE801", "U"),
    "TERMODINAMICA - U": ("TE401", "U"),
    "ECONOMIA GENERAL - U": ("BEG01", "U"),
    "LOGISTICA EMPRESARIAL - U": ("GE701", "U"),
}
