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
import matplotlib.pyplot as plt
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

    


class graficar_campos:
    """
    Graficamos los campos escogidos del sistema
    """
#    def __init__(self, df: pd.DataFrame) -> None:
#        self.df = df
#    def barras(self, categoria: str, valor: str, agregacion: str = "sum", salida=None):
#        totales = group
