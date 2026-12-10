"""Lectura, limpieza y exportación de datos con pandas.

Patrones creacionales usados:
    * Singleton -> Configuracion
    * Factory   -> FabricaLectores y FabricaExportadores (con registro)
    * Builder   -> LimpiadorBuilder

Principios SOLID:
    * S: cada clase tiene una sola razón para cambiar.
    * O: se agregan formatos o pasos de limpieza nuevos sin editar el código existente.
    * L: todos los Lector / Exportador / PasoLimpieza son intercambiables.
    * I: las interfaces tienen un solo método.
    * D: las clases de alto nivel reciben abstracciones, no clases concretas.
"""
from __future__ import annotations
import re
import inspect
import json
import os
import sqlite3
import webbrowser
from abc import ABC, abstractmethod
from contextlib import closing
from html import escape
from pathlib import Path
import pandas as pd
import tempfile
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import mysql.connector
import sweetviz as sv
from dotenv import load_dotenv
import os
from sklearn.preprocessing import OrdinalEncoder,OneHotEncoder , StandardScaler , MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn import set_config
from sklearn.utils import estimator_html_repr
import webbrowser
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from typing import Any, Sequence
import mysql.connector
import pandas as pd

from typing import Any, Literal

_IDENTIFICADOR = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPERADORES = {"=", "!=", "<>", "<", "<=", ">", ">=", "LIKE"}
Filtros = "dict[str, Any] | Sequence[tuple[str, str, Any]]"

def _identificador(nombre: str) -> str:
    """Valida un nombre de tabla o columna y lo devuelve entre backticks."""
    if not _IDENTIFICADOR.fullmatch(nombre):
        raise ValueError(f"Nombre no válido: {nombre!r}")
    return f"`{nombre}`"

def _construir_where(filtros) -> tuple[str, list[Any]]:
    """Convierte filtros en 'col = %s AND ...' y su lista de parámetros.

    Acepta un dict ({"ciudad": "Cali"}) o una lista de tuplas
    ([("total", ">", 100)]). Un valor None se traduce a IS NULL.
    """
    if not filtros:
        return "", []
    if isinstance(filtros, dict):
        filtros = [(col, "=", val) for col, val in filtros.items()]

    partes: list[str] = []
    params: list[Any] = []
    for columna, operador, valor in filtros:
        operador = operador.upper()
        if operador not in _OPERADORES:
            raise ValueError(f"Operador no permitido: {operador!r}")
        col = _identificador(columna)
        if valor is None and operador in ("=", "!=", "<>"):
            partes.append(f"{col} IS {'NOT ' if operador != '=' else ''}NULL")
        else:
            partes.append(f"{col} {operador} %s")
            params.append(valor)
    return " AND ".join(partes), params

def _valor_escalar_float(df: pd.DataFrame, alias: str) -> float | None:
    if df.empty:
        return None
    valor = df[alias].iloc[0]
    if pd.isna(valor):
        return None
    return float(valor)


def _valor_escalar(df: pd.DataFrame, alias: str) -> Any | None:
    if df.empty:
        return None
    valor = df[alias].iloc[0]
    if pd.isna(valor):
        return None
    return valor


class Configuracion:
    """Configuración compartida por toda la aplicación (una sola instancia).

    Attributes:
        carpeta_salida (Path | None): Carpeta donde se guardan las exportaciones
            con ruta relativa. Si es None, se usa la carpeta del script que llama.
        abrir_al_exportar (bool): Si es True, abre el archivo al exportarlo.
    """

    _instancia: Configuracion | None = None

    def __new__(cls) -> Configuracion:
        if cls._instancia is None:
            instancia = super().__new__(cls)
            instancia.carpeta_salida = None
            instancia.abrir_al_exportar = True
            cls._instancia = instancia
        return cls._instancia


# ======================================================================
# RUTAS (responsabilidad única: ubicar archivos)
# ======================================================================
def _carpeta_del_llamador() -> Path:
    """Carpeta del primer archivo, fuera de este módulo, que inició la llamada."""
    este = Path(__file__).resolve()
    for marco in inspect.stack(0):
        archivo = Path(marco.filename).resolve()
        if archivo != este:
            return archivo.parent
    return Path.cwd()


class ResolutorRutas:
    """Convierte nombres de archivo en rutas absolutas."""

    @staticmethod
    def resolver_entrada(fuente: str | Path, base: str | Path | None = None) -> Path:
        """Busca el archivo tal cual y, si no existe, en la carpeta base
        (por defecto, la del script que llamó)."""
        ruta = Path(fuente)
        if ruta.exists():
            return ruta.resolve()

        carpeta = Path(base) if base else _carpeta_del_llamador()
        candidata = (carpeta / ruta).resolve()
        if candidata.exists():
            return candidata

        raise FileNotFoundError(
            f"No se encontró '{fuente}' ni en la carpeta actual ni en {candidata.parent}"
        )

    @staticmethod
    def resolver_salida(destino: str | Path) -> Path:
        """Ruta absoluta para un archivo de salida."""
        ruta = Path(destino)
        if ruta.is_absolute():
            return ruta
        carpeta = Configuracion().carpeta_salida or _carpeta_del_llamador()
        return (Path(carpeta) / ruta).resolve()


# ======================================================================
# LECTURA: interfaz + implementaciones
# ======================================================================
class Lector(ABC):
    """Interfaz: sabe leer un tipo de fuente y devolver un DataFrame."""

    @abstractmethod
    def leer(self, fuente: Path, consulta: str | None = None) -> pd.DataFrame:
        ...


class LectorCSV(Lector):
    def leer(self, fuente: Path, consulta: str | None = None) -> pd.DataFrame:
        return pd.read_csv(fuente)


class LectorSQLite(Lector):
    def leer(self, fuente: Path, consulta: str | None = None) -> pd.DataFrame:
        if not consulta:
            raise ValueError(
                "Para una base de datos debes indicar una consulta SQL o el nombre de una tabla."
            )
        sql = consulta.strip()
        if " " not in sql:  # solo un nombre de tabla
            sql = f'SELECT * FROM "{sql}"'
        with closing(sqlite3.connect(fuente)) as conexion:
            return pd.read_sql_query(sql, conexion)
 

# ======================================================================
# PATRÓN FACTORY: crea el lector según la extensión
# ======================================================================
class FabricaLectores:
    """Crea el Lector adecuado. Se pueden registrar formatos nuevos sin
    modificar esta clase (principio abierto/cerrado)."""

    _registro: dict[str, type[Lector]] = {}

    @classmethod
    def registrar(cls, extension: str, lector: type[Lector]) -> None:
        cls._registro[extension.lower()] = lector

    @classmethod
    def crear(cls, ruta: Path) -> Lector:
        extension = ruta.suffix.lower()
        try:
            return cls._registro[extension]()
        except KeyError:
            raise ValueError(f"Formato no soportado: {extension}") from None


FabricaLectores.registrar(".csv", LectorCSV)
for _ext in (".db", ".sqlite", ".sqlite3"):
    FabricaLectores.registrar(_ext, LectorSQLite)


class LeerDatos:
    """Carga datos desde un CSV o una base SQLite.

    Args:
        fuente: Nombre o ruta del archivo.
        consulta: Consulta SQL o nombre de tabla (solo bases de datos).
        base: Carpeta donde buscar el archivo si no existe tal cual.
        lector: Lector a usar. Si es None, la fábrica elige según la extensión.

    Attributes:
        fuente (Path): Ruta completa del archivo encontrado.
        df (pd.DataFrame): Datos cargados.
    """

    def __init__(
        self,
        fuente: str | Path,
        consulta: str | None = None,
        base: str | Path | None = None,
        lector: Lector | None = None,
    ) -> None:
        self.fuente = ResolutorRutas.resolver_entrada(fuente, base)
        self.consulta = consulta
        lector = lector or FabricaLectores.crear(self.fuente)
        self.df = lector.leer(self.fuente, consulta)

class PasoLimpieza(ABC):
    """Interfaz: una transformación sobre un DataFrame."""

    @abstractmethod
    def aplicar(self, df: pd.DataFrame) -> pd.DataFrame:
        ...


class NormalizarColumnas(PasoLimpieza):
    """Nombres de columnas en minúsculas, sin espacios en los bordes y con "_"."""

    def aplicar(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        return df


class EliminarVacios(PasoLimpieza):
    """Quita las filas totalmente vacías."""

    def aplicar(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.dropna(how="all")


class EliminarDuplicados(PasoLimpieza):
    """Quita las filas duplicadas."""

    def aplicar(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop_duplicates()


class RecortarTextos(PasoLimpieza):
    """Quita espacios sobrantes al inicio y al final de los textos."""

    def aplicar(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
        return df


class RellenarNulos(PasoLimpieza):
    """Rellena nulos: mediana en columnas numéricas y un texto en las demás."""

    def __init__(self, texto: str = "desconocido") -> None:
        self.texto = texto

    def aplicar(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in df.select_dtypes(include="number").columns:
            df[col] = df[col].fillna(df[col].median())
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].fillna(self.texto)
        return df


class Limpiador:
    """Ejecuta una lista de pasos en orden. No conoce los pasos concretos (DIP)."""

    def __init__(self, pasos: list[PasoLimpieza]) -> None:
        self._pasos = list(pasos)

    def limpiar(self, df: pd.DataFrame) -> pd.DataFrame:
        for paso in self._pasos:
            df = paso.aplicar(df)
        return df.reset_index(drop=True)


# ======================================================================
# PATRÓN BUILDER: arma el Limpiador paso a paso
# ======================================================================
class LimpiadorBuilder:
    """Construye un Limpiador con interfaz fluida.

    Example:
        >>> limpiador = (LimpiadorBuilder()
        ...              .normalizar_columnas()
        ...              .quitar_duplicados()
        ...              .build())
    """

    def __init__(self) -> None:
        self._pasos: list[PasoLimpieza] = []

    def agregar_paso(self, paso: PasoLimpieza) -> LimpiadorBuilder:
        """Permite agregar pasos propios sin modificar el builder."""
        self._pasos.append(paso)
        return self

    def normalizar_columnas(self) -> LimpiadorBuilder:
        return self.agregar_paso(NormalizarColumnas())

    def quitar_vacios(self) -> LimpiadorBuilder:
        return self.agregar_paso(EliminarVacios())

    def recortar_textos(self) -> LimpiadorBuilder:
        return self.agregar_paso(RecortarTextos())

    def quitar_duplicados(self) -> LimpiadorBuilder:
        return self.agregar_paso(EliminarDuplicados())

    def rellenar_nulos(self, texto: str = "desconocido") -> LimpiadorBuilder:
        return self.agregar_paso(RellenarNulos(texto))

    def build(self) -> Limpiador:
        return Limpiador(self._pasos)

    @classmethod
    def estandar(cls) -> LimpiadorBuilder:
        """Receta por defecto."""
        return (
            cls().normalizar_columnas().quitar_vacios()
            .recortar_textos().quitar_duplicados()
        )


class LimpiarDatos:
    """Limpia un DataFrame o un objeto con atributo .df.

    Args:
        datos: DataFrame u objeto LeerDatos.
        limpiador: Limpiador a usar. Si es None, usa la receta estándar.

    Attributes:
        df_original (pd.DataFrame): Datos sin tocar.
        df (pd.DataFrame): Datos limpios.
        columnas (list[str]): Nombres de columnas ya normalizados.
    """

    def __init__(self, datos, limpiador: Limpiador | None = None) -> None:
        self.df_original = datos if isinstance(datos, pd.DataFrame) else datos.df
        limpiador = limpiador or LimpiadorBuilder.estandar().build()
        self.df = limpiador.limpiar(self.df_original)
        self.columnas = list(self.df.columns)


# ======================================================================
# EXPORTACIÓN: interfaz + implementaciones
# ======================================================================
class Exportador(ABC):
    """Interfaz: escribe un DataFrame en un destino y devuelve la ruta."""

    @abstractmethod
    def exportar(self, df: pd.DataFrame, destino: Path) -> Path:
        ...


class ExportadorExcel(Exportador):
    def exportar(self, df: pd.DataFrame, destino: Path) -> Path:
        df.to_excel(destino, index=False)
        return destino


class ExportadorCSV(Exportador):
    def exportar(self, df: pd.DataFrame, destino: Path) -> Path:
        df.to_csv(destino, index=False, encoding="utf-8")
        return destino


_PLANTILLA_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>__TITULO__</title>
<link rel="stylesheet" href="https://cdn.datatables.net/1.13.8/css/jquery.dataTables.min.css">
<style>
  body { font-family: Arial, sans-serif; margin: 20px; }
  h1 { font-size: 20px; }
</style>
</head>
<body>
<h1>__TITULO__</h1>
<p>
  <label>Buscar ID exacto:
    <input id="buscar_id" type="number" min="1">
  </label>
</p>
<table id="tabla" class="display" style="width:100%"></table>
<script src="https://code.jquery.com/jquery-3.7.1.min.js"></script>
<script src="https://cdn.datatables.net/1.13.8/js/jquery.dataTables.min.js"></script>
<script>
  var tabla = $('#tabla').DataTable({
    data: __FILAS__,
    columns: __COLUMNAS__,
    columnDefs: [{ targets: '_all', defaultContent: '' }],
    deferRender: true,
    pageLength: 100,
    lengthMenu: [25, 50, 100, 250]
  });

  $('#buscar_id').on('input', function () {
    var v = this.value.trim();
    tabla.column(__IDX_ID__).search(v ? '^' + v + '$' : '', true, false).draw();
  });
</script>
</body>
</html>"""


class ExportadorHTML(Exportador):
    """Genera una página con paginación, búsqueda y orden (DataTables)."""

    def __init__(self, titulo: str = "Datos") -> None:
        self.titulo = titulo

    def exportar(self, df: pd.DataFrame, destino: Path) -> Path:
        cols = list(df.columns)
        columnas = json.dumps([{"title": str(c)} for c in cols], ensure_ascii=False)
        filas = df.to_json(orient="values", force_ascii=False, date_format="iso")
        filas = filas.replace("</", "<\\/")  # evita romper la etiqueta <script>
        idx_id = cols.index("id") if "id" in cols else 0

        html = (
            _PLANTILLA_HTML
            .replace("__TITULO__", escape(self.titulo))
            .replace("__FILAS__", filas)
            .replace("__COLUMNAS__", columnas)
            .replace("__IDX_ID__", str(idx_id))
        )
        destino.write_text(html, encoding="utf-8")
        return destino


# ======================================================================
# PATRÓN FACTORY: crea el exportador según el formato pedido
# ======================================================================
class FabricaExportadores:
    """Crea el Exportador adecuado. Admite formatos nuevos vía registrar()."""

    _registro: dict[str, type[Exportador]] = {}

    @classmethod
    def registrar(cls, formato: str, exportador: type[Exportador]) -> None:
        cls._registro[formato.lower()] = exportador

    @classmethod
    def crear(cls, formato: str, **opciones) -> Exportador:
        try:
            return cls._registro[formato.lower()](**opciones)
        except KeyError:
            raise ValueError(
                f"Formato de exportación no soportado: '{formato}'. "
                f"Disponibles: {sorted(cls._registro)}"
            ) from None


FabricaExportadores.registrar("html", ExportadorHTML)
FabricaExportadores.registrar("excel", ExportadorExcel)
FabricaExportadores.registrar("xlsx", ExportadorExcel)
FabricaExportadores.registrar("csv", ExportadorCSV)


def _abrir_archivo(ruta: Path) -> None:
    """Abre el archivo con el programa predeterminado del sistema."""
    if ruta.suffix.lower() == ".html":
        webbrowser.open(ruta.as_uri())
    elif hasattr(os, "startfile"):  # solo Windows
        os.startfile(ruta)
    else:
        webbrowser.open(ruta.as_uri())


class MostrarDatos:
    """Exporta un DataFrame, o un objeto con atributo .df, al formato pedido."""

    def __init__(self, datos) -> None:
        self.df = datos.df if hasattr(datos, "df") else datos

    def exportar(
        self,
        formato: str,
        destino: str | Path,
        abrir: bool | None = None,
        **opciones,
    ) -> Path:
        """Exporta los datos.

        Args:
            formato: "html", "excel" (o "xlsx") o "csv".
            destino: Nombre o ruta del archivo a crear.
            abrir: Si es None, usa Configuracion().abrir_al_exportar.
            **opciones: Opciones propias del exportador (p. ej. titulo="Ventas").

        Returns:
            Path: Ruta del archivo creado.
        """
        exportador = FabricaExportadores.crear(formato, **opciones)
        ruta = exportador.exportar(self.df, ResolutorRutas.resolver_salida(destino))

        if abrir is None:
            abrir = Configuracion().abrir_al_exportar
        if abrir:
            _abrir_archivo(ruta)
        return ruta
    def exportar_html(self, salida="salida.html", titulo="Datos", abrir=None) -> Path:
        return self.exportar("html", salida, abrir, titulo=titulo)

    def exportar_a_excel(self, salida="salida.xlsx", abrir=None) -> Path:
        return self.exportar("excel", salida, abrir)

    


class GraficarCampos:
    """Grafica campos de un DataFrame o de un objeto con atributo .df."""

    def __init__(self, datos) -> None:
        self.df = datos.df if hasattr(datos, "df") else datos

    @staticmethod
    def _backend_interactivo() -> bool:
        """True si matplotlib puede abrir ventanas. Si no, intenta activar TkAgg o QtAgg."""
        if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
            return True
        for nombre in ("TkAgg", "QtAgg"):
            try:
                plt.switch_backend(nombre)
                return True
            except Exception:
                continue
        return False

    def campos_a_graficar(
        self,
        categoria: str,
        valor: str,
        agregacion: str = "sum",
        salida=None,
        mostrar: bool = True,
    ):
        """Gráfico de barras de `valor` agrupado por `categoria`.

        Args:
            categoria: Columna del eje x.
            valor: Columna del eje y.
            agregacion: "sum" (suma) o "mean" (promedio).
            salida: Archivo donde guardar la imagen (.png). Si es None, no guarda.
            mostrar: Si es True, muestra el gráfico en una ventana emergente.

        Returns:
            matplotlib.figure.Figure: La figura generada.
        """
        if agregacion not in ("sum", "mean"):
            raise ValueError("La agregación debe ser 'sum' o 'mean'.")
        for col in (categoria, valor):
            if col not in self.df.columns:
                raise KeyError(
                    f"La columna '{col}' no existe. Disponibles: {list(self.df.columns)}"
                )

        datos = self.df.groupby(categoria)[valor].agg(agregacion).reset_index()

        interactivo = mostrar and self._backend_interactivo()

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(datos[categoria].astype(str), datos[valor], color="skyblue")
        ax.set_xlabel(categoria)
        ax.set_ylabel(f"{agregacion.capitalize()} de {valor}")
        ax.set_title(f"{agregacion.capitalize()} de {valor} por {categoria}")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()

        ruta = None
        if salida:  # guardar ANTES de mostrar
            ruta = ResolutorRutas.resolver_salida(salida)
            fig.savefig(ruta, dpi=150)

        if mostrar:
            if interactivo:
                plt.show()  
            else:
                
                if ruta is None:
                    ruta = Path(tempfile.gettempdir()) / "grafico_temporal.png"
                    fig.savefig(ruta, dpi=150)
                print(f"Ventana interactiva no disponible; abriendo imagen: {ruta}")
                _abrir_archivo(ruta)

        if not interactivo:
            plt.close(fig)  
        return fig

class AnalisisExploratorioSweetviz:
    """Genera un informe de análisis exploratorio con Sweetviz."""

    def __init__(self, datos) -> None:
        self.df = datos.df if hasattr(datos, "df") else datos

    def generar_informe(self, salida="informe.html", titulo="Análisis Exploratorio", abrir=None):
        """Genera un informe HTML con Sweetviz.

        Args:
        salida: Nombre o ruta del archivo HTML a crear.
        titulo: Título del informe (se aplica a la etiqueta <title> del HTML).
        abrir: Si es None, usa Configuracion().abrir_al_exportar.

        Returns:
        str: La ruta del archivo HTML generado.
        """
        informe = sv.analyze(self.df, target_feat=None)
        ruta = ResolutorRutas.resolver_salida(salida)

        # open_browser=False: la apertura la controla el parámetro `abrir`
        informe.show_html(ruta, open_browser=False, layout="vertical", scale=1.0)

        with open(ruta, "r", encoding="utf-8") as f:
           html = f.read()
           html = html.replace("<title>Sweetviz Report</title>", f"<title>{titulo}</title>")
        with open(ruta, "w", encoding="utf-8") as f:
           f.write(html)

        if abrir is None:
            abrir = Configuracion().abrir_al_exportar
        if abrir:
            _abrir_archivo(ruta)
        return ruta


#class AnalisisDistribucion:
#    """Genera un informe de análisis de distribución de variables."""
#    def __init__(self, datos) -> None:
#        self.df = datos.df if hasattr(datos, "df") else datos
#    def generar_informe(self, salida="distribucion.html", titulo="Análisis de Distribución", abrir=None):
#        """Genera un informe HTML con gráficos de distribución.
#        Args:
#            salida: Nombre o ruta del archivo HTML a crear.
#            titulo: Título del informe.
#            abrir: Si es None, usa Configuracion().abrir_al_exportar.
#        Returns:
#            str: La ruta del archivo HTML generado.
#        """
#        with tempfile.TemporaryDirectory() as tmpdir:
#            tmpdir_path = Path(tmpdir)
#            for col in self.df.select_dtypes(include=["number"]).columns:
#                plt.figure(figsize=(8, 4))
#                sns.histplot(self.df[col].dropna(), kde=True)
#                plt.title(f'Distribución de {col}')
#                plt.xlabel(col)
#                plt.ylabel('Frecuencia')
#                plt.tight_layout()
#                plt.savefig(tmpdir_path / f"{col}.png")
#               plt.close()
#            html_content = f"<html><head><title>{titulo}</title></head><body>"
#            html_content += f"<h1>{titulo}</h1>"
#            for col in self.df.select_dtypes(include=["number"]).columns:
#                img_path = tmpdir_path / f"{col}.png"
#                html_content += f"<h2>{col}</h2><img src='{img_path.name}' alt='Distribución de {col}'><br>"
#            html_content += "</body></html>"
#            ruta = ResolutorRutas.resolver_salida(salida)
#            ruta.write_text(html_content, encoding="utf-8")
#        if abrir is None:
#            abrir = Configuracion().abrir_al_exportar
#        if abrir:
#            _abrir_archivo(ruta)
#        return ruta

class Distribucion:
    """Distribución (conteo) de las categorías de una columna."""

    def __init__(self, datos) -> None:
        self.df = datos.df if hasattr(datos, "df") else datos

    def resumen(self, campo: str) -> pd.DataFrame:
        """Tabla con la cantidad y el porcentaje de cada categoría."""
        self._validar_columna(campo)
        cantidad = self.df[campo].value_counts(dropna=False)
        porcentaje = self.df[campo].value_counts(normalize=True, dropna=False).mul(100).round(2)
        return pd.DataFrame({"cantidad": cantidad, "porcentaje_%": porcentaje})

    def generar_grafico(
        self,
        campo: str,
        ylabel: str = "Cantidad",
        x1: str = "",
        x2: str = "",
    ) -> None:
        """Gráfico de barras con el conteo de cada categoría de `campo`.

        Si no indicas x1 y x2, muestra todas las categorías. Si los indicas,
        muestra solo esas dos, en ese orden (deben existir en la columna).
        """
        self._validar_columna(campo)

        orden = [x1, x2] if x1 and x2 else None  

        if orden:
            existentes = set(self.df[campo].dropna().unique())
            faltantes = [v for v in orden if v not in existentes]
            if faltantes:
                raise ValueError(
                    f"Valores no encontrados en '{campo}': {faltantes}. "
                    f"Existentes: {sorted(map(str, existentes))}"
                )

        plt.figure(figsize=(6, 4))
        ax = sns.countplot(
            x=campo, data=self.df, order=orden,
            hue=campo, hue_order=orden, palette="Set3", legend=False,
        )

        for barra in ax.patches:
            ax.annotate(
                int(barra.get_height()),
                (barra.get_x() + barra.get_width() / 2, barra.get_height()),
                ha="center", va="bottom",
            )

        plt.title(f"Distribución de {campo}")
        plt.xlabel(campo)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.show()

    def _validar_columna(self, campo: str) -> None:
        if campo not in self.df.columns:
            raise KeyError(
                f"La columna '{campo}' no existe. Disponibles: {list(self.df.columns)}"
            )


# ======================================================================
# Conexión: su única responsabilidad es conectar y ejecutar
# ======================================================================
class ConexionMySQL:
    """Conexión a MySQL. Úsala con `with` para que se cierre sola.

        with ConexionMySQL("localhost", "usuario", "clave", "mi_base") as db:
            lector = LectorMySQL(db)
            escritor = EscritorMySQL(db)
    """

    def __init__(self, host: str, user: str, password: str, database: str, port: int = 3306):
        self._config = dict(host=host, user=user, password=password,
                            database=database, port=port)
        self.connection = None

    def conectar(self) -> ConexionMySQL:
        try:
            self.connection = mysql.connector.connect(**self._config)
        except mysql.connector.Error as err:
            self.connection = None
            raise ConnectionError(f"No se pudo conectar a MySQL: {err}") from err
        return self

    def cerrar(self) -> None:
        if self.connection is not None and self.connection.is_connected():
            self.connection.close()
        self.connection = None

    def __enter__(self) -> ConexionMySQL:
        return self.conectar()

    def __exit__(self, *_exc) -> None:
        self.cerrar()

    def _verificar(self) -> None:
        if self.connection is None or not self.connection.is_connected():
            raise ConnectionError("No hay conexión activa. Llama a conectar() primero.")

    def leer(self, consulta: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        """Ejecuta una consulta que devuelve filas (SELECT) y entrega un DataFrame."""
        self._verificar()
        cursor = self.connection.cursor()
        try:
            cursor.execute(consulta, params or ())
            columnas = [c[0] for c in cursor.description]
            # coerce_float convierte DECIMAL (p. ej. SUM) a float
            return pd.DataFrame.from_records(cursor.fetchall(), columns=columnas,
                                             coerce_float=True)
        finally:
            cursor.close()

    def escribir(self, consulta: str, params: Sequence[Any] | None = None) -> tuple[int, int]:
        """Ejecuta INSERT/UPDATE/DELETE con commit. Si falla, hace rollback.

        Returns:
            (filas_afectadas, ultimo_id_insertado)
        """
        self._verificar()
        cursor = self.connection.cursor()
        try:
            cursor.execute(consulta, params or ())
            self.connection.commit()
            return cursor.rowcount, cursor.lastrowid
        except mysql.connector.Error:
            self.connection.rollback()
            raise
        finally:
            cursor.close()


# ======================================================================
# Lectura: solo SELECT (se puede usar con un usuario de solo lectura)
# ======================================================================
class LectorMySQL:
    """Consultas de lectura. Recibe la conexión, no hereda de ella."""

    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def consultar(self, consulta: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        """SELECT o WITH con parámetros %s."""
        if not consulta.lstrip().lower().startswith(("select", "with")):
            raise ValueError("Solo se permiten consultas SELECT o WITH.")
        return self.conexion.leer(consulta, params)

    def filtrar(self, tabla: str, filtros) -> pd.DataFrame:
        """SELECT * con condiciones unidas por AND, siempre parametrizadas."""
        where, params = _construir_where(filtros)
        if not where:
            raise ValueError("Indica al menos un filtro.")
        return self.conexion.leer(f"SELECT * FROM {_identificador(tabla)} WHERE {where}", params)

    def ordenar(self, tabla: str, columna: str, ascendente: bool = True,
                limite: int | None = None) -> pd.DataFrame:
        """SELECT * ordenado por una columna, con LIMIT opcional."""
        orden = "ASC" if ascendente else "DESC"
        consulta = (f"SELECT * FROM {_identificador(tabla)} "
                    f"ORDER BY {_identificador(columna)} {orden}")
        params: list[Any] = []
        if limite is not None:
            consulta += " LIMIT %s"
            params.append(int(limite))
        return self.conexion.leer(consulta, params)

class ContadorMySQL:
    """
    aplicacion del COUNT(*)
    """
    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion
    def contar(self, tabla: str, filtros=None) -> int:
        """Cuenta filas, con filtros opcionales."""
        consulta = f"SELECT COUNT(*) AS n FROM {_identificador(tabla)}"
        where, params = _construir_where(filtros)
        if where:
            consulta += f" WHERE {where}"
        return int(self.conexion.leer(consulta, params)["n"].iloc[0])


# ======================================================================
# Escritura: INSERT / UPDATE (requiere un usuario con permisos de escritura)
# ======================================================================
class InsertarMySQL:
    """Operaciones que modifican datos. Recibe la conexión, no hereda de ella."""

    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def insertar(self, tabla: str, datos: dict[str, Any]) -> int:
        """INSERT de una fila. Devuelve el id autogenerado."""
        if not datos:
            raise ValueError("No se proporcionaron datos para insertar.")
        columnas = ", ".join(_identificador(c) for c in datos)
        marcas = ", ".join(["%s"] * len(datos))
        consulta = f"INSERT INTO {_identificador(tabla)} ({columnas}) VALUES ({marcas})"
        _, ultimo_id = self.conexion.escribir(consulta, list(datos.values()))
        return ultimo_id

class ActualizarMySQL:

    def __init__(self,conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def actualizar(self, tabla: str, datos: dict[str, Any], filtros) -> int:
        """UPDATE con filtros obligatorios. Devuelve las filas modificadas."""
        if not datos:
            raise ValueError("No se proporcionaron datos para actualizar.")
        where, params_where = _construir_where(filtros)
        if not where:
            raise ValueError("Indica filtros: no se permite UPDATE sin WHERE.")
        asignaciones = ", ".join(f"{_identificador(c)} = %s" for c in datos)
        consulta = f"UPDATE {_identificador(tabla)} SET {asignaciones} WHERE {where}"
        filas, _ = self.conexion.escribir(consulta, list(datos.values()) + params_where)
        return filas

class BorrarMySQL:

    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def borrar(self, tabla: str, filtros) -> int:
        """DELETE con filtros obligatorios. Devuelve las filas eliminadas."""
        where, params = _construir_where(filtros)
        if not where:
            raise ValueError("Indica filtros: no se permite DELETE sin WHERE.")
        consulta = f"DELETE FROM {_identificador(tabla)} WHERE {where}"
        filas, _ = self.conexion.escribir(consulta, params)
        return filas

class AVGMYSQL:
    """
    aplicacion del AVG(*)
    """
    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion
    def promedio(self, tabla: str, columna: str, filtros=None) -> float:
        """Calcula el promedio de una columna, con filtros opcionales."""
        consulta = f"SELECT AVG({_identificador(columna)}) AS promedio FROM {_identificador(tabla)}"
        where, params = _construir_where(filtros)
        if where:
            consulta += f" WHERE {where}"
        return float(self.conexion.leer(consulta, params)["promedio"].iloc[0])






class SumMySQL:
    """Calcula la suma de una columna numérica en MySQL."""

    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def suma(
        self, tabla: str, columna: str, filtros: dict[str, Any] | None = None
    ) -> float | None:
        """Calcula la suma de una columna, con filtros opcionales."""
        consulta = (
            f"SELECT SUM({_identificador(columna)}) AS suma "
            f"FROM {_identificador(tabla)}"
        )
        where, params = _construir_where(filtros)
        if where:
            consulta += f" WHERE {where}"
        df = self.conexion.leer(consulta, params)
        return _valor_escalar_float(df, "suma")


class GroupByMySQL:
    """Agrupa por una columna y cuenta las filas de cada grupo en MySQL."""

    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def agrupar(
        self, tabla: str, columna: str, filtros: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Agrupa por una columna y devuelve el conteo de cada grupo."""
        col = _identificador(columna)
        consulta = (
            f"SELECT {col}, COUNT(*) AS cantidad "
            f"FROM {_identificador(tabla)}"
        )
        where, params = _construir_where(filtros)
        if where:
            consulta += f" WHERE {where}"
        consulta += f" GROUP BY {col}"
        return self.conexion.leer(consulta, params)


class DistinctMySQL:
    """Obtiene los valores distintos de una columna en MySQL."""

    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def distintos(
        self, tabla: str, columna: str, filtros: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Devuelve los valores distintos de una columna, con filtros opcionales."""
        consulta = (
            f"SELECT DISTINCT {_identificador(columna)} "
            f"FROM {_identificador(tabla)}"
        )
        where, params = _construir_where(filtros)
        if where:
            consulta += f" WHERE {where}"
        return self.conexion.leer(consulta, params)


class MinMySQL:
    """Obtiene el valor mínimo de una columna en MySQL."""

    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def minimo(
        self, tabla: str, columna: str, filtros: dict[str, Any] | None = None
    ) -> Any | None:
        """Calcula el valor mínimo de una columna, con filtros opcionales."""
        consulta = (
            f"SELECT MIN({_identificador(columna)}) AS minimo "
            f"FROM {_identificador(tabla)}"
        )
        where, params = _construir_where(filtros)
        if where:
            consulta += f" WHERE {where}"
        df = self.conexion.leer(consulta, params)
        return _valor_escalar(df, "minimo")


class MaxMySQL:
    """Obtiene el valor máximo de una columna en MySQL."""

    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def maximo(
        self, tabla: str, columna: str, filtros: dict[str, Any] | None = None
    ) -> Any | None:
        """Calcula el valor máximo de una columna, con filtros opcionales."""
        consulta = (
            f"SELECT MAX({_identificador(columna)}) AS maximo "
            f"FROM {_identificador(tabla)}"
        )
        where, params = _construir_where(filtros)
        if where:
            consulta += f" WHERE {where}"
        df = self.conexion.leer(consulta, params)
        return _valor_escalar(df, "maximo")

class DesviacionEstandarMySQL:
    """Calcula la desviación estándar de una columna numérica en MySQL."""

    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion

    def desviacion_estandar(
        self,
        tabla: str,
        columna: str,
        filtros: dict[str, Any] | None = None,
        tipo: Literal["pop", "samp"] = "pop",
    ) -> float | None:
        """
        Calcula la desviación estándar poblacional ('pop') o muestral ('samp').

        Retorna None si no hay datos o todos los valores son NULL.
        """
        funcion_sql = "STDDEV_POP" if tipo == "pop" else "STDDEV_SAMP"
        tabla_segura = _identificador(tabla)
        columna_segura = _identificador(columna)

        consulta = (
            f"SELECT {funcion_sql}({columna_segura}) AS desviacion "
            f"FROM {tabla_segura}"
        )
        where, params = _construir_where(filtros)
        if where:
            consulta += f" WHERE {where}"

        df = self.conexion.leer(consulta, params)
        if df.empty:
            return None

        valor = df["desviacion"].iloc[0]
        if pd.isna(valor):
            return None

        return float(valor)

class VarianzaMySQL:
    """
    aplicacion de la VarianzaMySQL

    """
    def __init__(self, conexion: ConexionMySQL) -> None:
        self.conexion = conexion
    
    def varianza(self, tabla: str, columna: str, filtros=None) -> float:
        """Calcula la varianza de una columna, con filtros opcionales."""
        consulta = f"SELECT VARIANCE({_identificador(columna)}) AS varianza FROM {_identificador(tabla)}"
        where, params = _construir_where(filtros)
        if where:
            consulta += f" WHERE {where}"
        return float(self.conexion.leer(consulta, params)["varianza"].iloc[0])

class unionSQL:
    """

    """


class innerjoin:
    """
    aplicacion de join inner
    """

    def __init__(self,tabla:list[str],columna:list[str],conexion: ConexionMySQL) -> None:
        self.tabla = tabla
        self.columna = columna
        self.conexion = conexion

    def joininner(self) -> pd.DataFrame:
        """Realiza un inner join entre dos tablas en MySQL."""
        if len(self.tabla) != 2 or len(self.columna) != 2:
            raise ValueError("Se requieren exactamente dos tablas y dos columnas para el join.")
        
        tabla1_segura = _identificador(self.tabla[0])
        tabla2_segura = _identificador(self.tabla[1])
        columna1_segura = _identificador(self.columna[0])
        columna2_segura = _identificador(self.columna[1])

        consulta = (
            f"SELECT * FROM {tabla1_segura} "
            f"INNER JOIN {tabla2_segura} "
            f"ON {tabla1_segura}.{columna1_segura} = {tabla2_segura}.{columna2_segura}"
        )
        
        return self.conexion.leer(consulta)


class leftjoin:
    """
    aplicacion de join left
    """

    def __init__(self,tabla:list[str],columna:list[str],conexion: ConexionMySQL) -> None:
        self.tabla = tabla
        self.columna = columna
        self.conexion = conexion

    def joinleft(self) -> pd.DataFrame:
        """Realiza un left join entre dos tablas en MySQL."""
        if len(self.tabla) != 2 or len(self.columna) != 2:
            raise ValueError("Se requieren exactamente dos tablas y dos columnas para el join.")
        
        tabla1_segura = _identificador(self.tabla[0])
        tabla2_segura = _identificador(self.tabla[1])
        columna1_segura = _identificador(self.columna[0])
        columna2_segura = _identificador(self.columna[1])

        consulta = (
            f"SELECT * FROM {tabla1_segura} "
            f"LEFT JOIN {tabla2_segura} "
            f"ON {tabla1_segura}.{columna1_segura} = {tabla2_segura}.{columna2_segura}"
        )
        
        return self.conexion.leer(consulta)


class rightjoin:
    """
    aplicacion de join right
    """

    def __init__(self,tabla:list[str],columna:list[str],conexion: ConexionMySQL) -> None:
        self.tabla = tabla
        self.columna = columna
        self.conexion = conexion

    def joinright(self) -> pd.DataFrame:
        """Realiza un right join entre dos tablas en MySQL."""
        if len(self.tabla) != 2 or len(self.columna) != 2:
            raise ValueError("Se requieren exactamente dos tablas y dos columnas para el join.")
        
        tabla1_segura = _identificador(self.tabla[0])
        tabla2_segura = _identificador(self.tabla[1])
        columna1_segura = _identificador(self.columna[0])
        columna2_segura = _identificador(self.columna[1])

        consulta = (
            f"SELECT * FROM {tabla1_segura} "
            f"RIGHT JOIN {tabla2_segura} "
            f"ON {tabla1_segura}.{columna1_segura} = {tabla2_segura}.{columna2_segura}"
        )
        
        return self.conexion.leer(consulta)

class outerjoin:
    """
    aplicacion de join outer
    """

    def __init__(self,tabla:list[str],columna:list[str],conexion: ConexionMySQL) -> None:
        self.tabla = tabla
        self.columna = columna
        self.conexion = conexion

    def joinouter(self) -> pd.DataFrame:
        """Realiza un outer join entre dos tablas en MySQL."""
        if len(self.tabla) != 2 or len(self.columna) != 2:
            raise ValueError("Se requieren exactamente dos tablas y dos columnas para el join.")
        
        tabla1_segura = _identificador(self.tabla[0])
        tabla2_segura = _identificador(self.tabla[1])
        columna1_segura = _identificador(self.columna[0])
        columna2_segura = _identificador(self.columna[1])

        consulta = (
            f"SELECT * FROM {tabla1_segura} "
            f"LEFT JOIN {tabla2_segura} "
            f"ON {tabla1_segura}.{columna1_segura} = {tabla2_segura}.{columna2_segura} "
            f"UNION "
            f"SELECT * FROM {tabla1_segura} "
            f"RIGHT JOIN {tabla2_segura} "
            f"ON {tabla1_segura}.{columna1_segura} = {tabla2_segura}.{columna2_segura}"
        )
        
        return self.conexion.leer(consulta)

class CrossJoin:
    """
    aplicacion de join cross
    """

    def __init__(self,tabla:list[str],conexion: ConexionMySQL) -> None:
        self.tabla = tabla
        self.conexion = conexion

    def joincross(self) -> pd.DataFrame:
        """Realiza un cross join entre dos tablas en MySQL."""
        if len(self.tabla) != 2:
            raise ValueError("Se requieren exactamente dos tablas para el cross join.")
        
        tabla1_segura = _identificador(self.tabla[0])
        tabla2_segura = _identificador(self.tabla[1])

        consulta = (
            f"SELECT * FROM {tabla1_segura} "
            f"CROSS JOIN {tabla2_segura}"
        )
        
        return self.conexion.leer(consulta)

class Fulljoin:
    """
    aplicacion de join full
    """

    def __init__(self,tabla:list[str],columna:list[str],conexion: ConexionMySQL) -> None:
        self.tabla = tabla
        self.columna = columna
        self.conexion = conexion

    def joinfull(self) -> pd.DataFrame:
        """Realiza un full outer join entre dos tablas en MySQL."""
        if len(self.tabla) != 2 or len(self.columna) != 2:
            raise ValueError("Se requieren exactamente dos tablas y dos columnas para el join.")
        
        tabla1_segura = _identificador(self.tabla[0])
        tabla2_segura = _identificador(self.tabla[1])
        columna1_segura = _identificador(self.columna[0])
        columna2_segura = _identificador(self.columna[1])

        consulta = (
            f"SELECT * FROM {tabla1_segura} "
            f"LEFT JOIN {tabla2_segura} "
            f"ON {tabla1_segura}.{columna1_segura} = {tabla2_segura}.{columna2_segura} "
            f"UNION "
            f"SELECT * FROM {tabla1_segura} "
            f"RIGHT JOIN {tabla2_segura} "
            f"ON {tabla1_segura}.{columna1_segura} = {tabla2_segura}.{columna2_segura}"
        )
        
        return self.conexion.leer(consulta)
