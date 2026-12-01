# libreria-para-analisis-de-datos
ES una libreria que nos va a permitir el facilitamiento para poder procesar grandes volumenes de datos reduciendo el codigo final y los diferentes modulos 
Librería en Python para leer, limpiar y exportar datos con pandas, construida con principios SOLID y tres patrones de diseño creacionales (Singleton, Factory y Builder). Está pensada para flujos de análisis y ciencia de datos donde se quiere cambiar de formato o de receta de limpieza sin reescribir código.

# Librería de análisis de datos con patrones creacionales

Librería en Python para **leer, limpiar y exportar datos** con pandas, construida con
principios **SOLID** y tres **patrones de diseño creacionales** (Singleton, Factory y Builder).
Está pensada para flujos de análisis y ciencia de datos donde se quiere cambiar de formato
o de receta de limpieza sin reescribir código.

## Características

- **Lectura** de archivos **CSV** y bases de datos **SQLite** (por nombre de tabla o consulta SQL).
- **Limpieza** configurable: normalizar columnas, quitar filas vacías y duplicados, recortar textos y rellenar nulos.
- **Exportación** a **HTML** (con paginación, búsqueda y orden), **Excel** y **CSV**.
- **Búsqueda automática de archivos**: si pasas solo `"archivo.csv"`, lo busca en la carpeta del script que llama.
- **Extensible**: agrega formatos o pasos de limpieza sin modificar el código existente.
- Probada con datasets de 90,000 filas.

## Instalación

Requiere **Python 3.9 o superior**.

```bash
pip install pandas openpyxl
```

`openpyxl` solo es necesario para exportar a Excel. Copia `component.py` a tu proyecto e impórtalo:

```python
from component import LeerDatos, LimpiarDatos, MostrarDatos
```

## Uso rápido

```python
from component import LeerDatos, LimpiarDatos, MostrarDatos

datos = LeerDatos("archivo.csv")          # 1. leer
limpio = LimpiarDatos(datos)              # 2. limpiar (receta estándar)
vista = MostrarDatos(limpio)              # 3. exportar

vista.exportar("html", "salida.html", titulo="Ventas")
vista.exportar("excel", "salida.xlsx")
vista.exportar("csv", "salida.csv")
```

Los archivos de salida se crean junto a tu script, sin importar desde dónde lo ejecutes.

### Leer una base de datos SQLite

```python
# Nombre de tabla
datos = LeerDatos("mi_base.db", consulta="clientes")

# Consulta SQL
datos = LeerDatos("mi_base.db", consulta="SELECT * FROM clientes WHERE edad > 30")
```

### Limpieza personalizada con el Builder

```python
from component import LimpiadorBuilder, LimpiarDatos

limpiador = (
    LimpiadorBuilder()
    .normalizar_columnas()     # "Nombre Cliente " -> "nombre_cliente"
    .quitar_vacios()           # filas totalmente vacías
    .recortar_textos()         # " Ana " -> "Ana"
    .quitar_duplicados()
    .rellenar_nulos("sin dato")  # mediana en numéricas, texto en el resto
    .build()
)

limpio = LimpiarDatos(datos, limpiador)

print(limpio.df)           # datos limpios
print(limpio.df_original)  # datos sin tocar
print(limpio.columnas)     # nombres de columnas normalizados
```

Si no pasas un limpiador, se usa la receta estándar: normalizar columnas, quitar vacíos, recortar textos y quitar duplicados.

### Configuración global (Singleton)

```python
from component import Configuracion

config = Configuracion()
config.abrir_al_exportar = False       # no abrir los archivos al exportar
config.carpeta_salida = "resultados"   # carpeta para las exportaciones relativas
```

`Configuracion()` siempre devuelve la misma instancia en todo el programa.

## Patrones de diseño creacionales

| Patrón | Clases | Qué resuelve |
|---|---|---|
| **Singleton** | `Configuracion` | Una única configuración compartida por toda la aplicación. |
| **Factory** | `FabricaLectores`, `FabricaExportadores` | Crea el lector según la extensión del archivo y el exportador según el formato pedido. |
| **Builder** | `LimpiadorBuilder` | Arma el proceso de limpieza paso a paso con una interfaz fluida. |

Las fábricas usan un **registro**: es una fábrica simple con registro de clases, no el Factory Method clásico con subclases.

## Principios SOLID

| Principio | Cómo se aplica |
|---|---|
| **S** · Responsabilidad única | Rutas, lectura, limpieza y exportación están en clases separadas. |
| **O** · Abierto/cerrado | Se agregan formatos y pasos nuevos registrándolos, sin editar código existente. |
| **L** · Sustitución de Liskov | Cualquier `Lector`, `Exportador` o `PasoLimpieza` se puede intercambiar por otro. |
| **I** · Segregación de interfaces | Cada interfaz tiene un solo método: `leer`, `exportar` o `aplicar`. |
| **D** · Inversión de dependencias | `LeerDatos` y `LimpiarDatos` aceptan un lector o limpiador inyectado. |

## Arquitectura

```
LeerDatos ──usa──> FabricaLectores ──crea──> Lector (LectorCSV, LectorSQLite)

LimpiarDatos ──usa──> Limpiador <──construye── LimpiadorBuilder
                          └── ejecuta PasoLimpieza (NormalizarColumnas, EliminarVacios, ...)

MostrarDatos ──usa──> FabricaExportadores ──crea──> Exportador (HTML, Excel, CSV)

Configuracion (Singleton)  ·  ResolutorRutas (ubicación de archivos)
```

## Extender la librería

### Nuevo formato de lectura

```python
import pandas as pd
from component import Lector, FabricaLectores

class LectorJSON(Lector):
    def leer(self, fuente, consulta=None):
        return pd.read_json(fuente)

FabricaLectores.registrar(".json", LectorJSON)

datos = LeerDatos("datos.json")   # ya funciona
```

### Nuevo formato de exportación

```python
from component import Exportador, FabricaExportadores

class ExportadorParquet(Exportador):
    def exportar(self, df, destino):
        df.to_parquet(destino)
        return destino

FabricaExportadores.registrar("parquet", ExportadorParquet)

vista.exportar("parquet", "salida.parquet")
```

### Nuevo paso de limpieza

```python
from component import PasoLimpieza, LimpiadorBuilder

class QuitarNegativos(PasoLimpieza):
    def __init__(self, columna):
        self.columna = columna

    def aplicar(self, df):
        return df[df[self.columna] >= 0]

limpiador = (
    LimpiadorBuilder.estandar()
    .agregar_paso(QuitarNegativos("total"))
    .build()
)
```

## Referencia de la API

| Clase | Descripción |
|---|---|
| `LeerDatos(fuente, consulta=None, base=None, lector=None)` | Carga datos. Expone `.df` y `.fuente`. |
| `LimpiarDatos(datos, limpiador=None)` | Limpia un DataFrame u objeto con `.df`. Expone `.df`, `.df_original` y `.columnas`. |
| `LimpiadorBuilder` | Construye un `Limpiador`. Métodos: `normalizar_columnas`, `quitar_vacios`, `recortar_textos`, `quitar_duplicados`, `rellenar_nulos`, `agregar_paso`, `build`. |
| `MostrarDatos(datos)` | Exporta con `exportar(formato, destino, abrir=None, **opciones)`. Devuelve la ruta del archivo. |
| `Configuracion()` | Singleton con `carpeta_salida` y `abrir_al_exportar`. |
| `FabricaLectores` / `FabricaExportadores` | Fábricas con `registrar(...)` y `crear(...)`. |

Formatos de exportación disponibles: `"html"`, `"excel"` (o `"xlsx"`) y `"csv"`.

## Limitaciones conocidas

- Para bases de datos solo hay soporte de **SQLite**. Para MySQL o PostgreSQL se puede agregar un lector nuevo con SQLAlchemy.
- El HTML necesita **conexión a internet** para cargar jQuery y DataTables desde sus CDN.
- Excel admite hasta 1,048,576 filas por hoja.
- La apertura automática de Excel usa `os.startfile`, que solo existe en Windows. En otros sistemas se usa el navegador.
- Con datasets muy grandes, el HTML puede tardar en cargar. Filtra o agrupa antes de exportar.

## Estructura del proyecto

```
mi_proyecto/
├── component.py     # la librería
├── main.py          # ejemplo de uso
├── archivo.csv      # datos de ejemplo

<img width="1161" height="670" alt="image" src="https://github.com/user-attachments/assets/c4b747c3-7d6f-4266-b2d9-70bedb9d2bf8" />

└── README.md
```

## Licencia

Define aquí la licencia de tu proyecto (por ejemplo, MIT).
