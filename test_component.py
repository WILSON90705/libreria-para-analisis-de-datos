"""Pruebas con pytest.

Ajusta el nombre del mÃ³dulo en la lÃ­nea `import component as m`
(debe coincidir con el nombre de tu archivo .py, sin la extensiÃ³n).

Ejecutar:  pytest -v
"""
import sqlite3
from unittest.mock import MagicMock

import matplotlib

matplotlib.use("Agg")  # sin ventanas durante las pruebas

import pandas as pd
import pytest

import component as m


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------
@pytest.fixture(autouse=True)
def config_limpia():
    """Restaura la Configuracion (singleton) despuÃ©s de cada prueba."""
    cfg = m.Configuracion()
    previo = (cfg.carpeta_salida, cfg.abrir_al_exportar)
    cfg.abrir_al_exportar = False
    yield cfg
    cfg.carpeta_salida, cfg.abrir_al_exportar = previo


@pytest.fixture
def df_sucio():
    return pd.DataFrame(
        {
            " Nombre Cliente ": ["  Ana ", "Luis", "Luis", None],
            "Total": [10.0, 20.0, 20.0, None],
        }
    )


@pytest.fixture
def csv_basico(tmp_path):
    ruta = tmp_path / "ventas.csv"
    ruta.write_text("id,ciudad,total\n1,Cali,10\n2,BogotÃ¡,20\n3,Cali,30\n", encoding="utf-8")
    return ruta


@pytest.fixture
def db_sqlite(tmp_path):
    ruta = tmp_path / "datos.db"
    con = sqlite3.connect(ruta)
    con.execute("CREATE TABLE clientes (id INTEGER, nombre TEXT)")
    con.executemany("INSERT INTO clientes VALUES (?, ?)", [(1, "Ana"), (2, "Luis")])
    con.commit()
    con.close()
    return ruta


# ----------------------------------------------------------------------
# Configuracion (Singleton)
# ----------------------------------------------------------------------
def test_configuracion_es_singleton():
    assert m.Configuracion() is m.Configuracion()


def test_configuracion_comparte_estado():
    m.Configuracion().carpeta_salida = "algo"
    assert m.Configuracion().carpeta_salida == "algo"


# ----------------------------------------------------------------------
# ResolutorRutas
# ----------------------------------------------------------------------
def test_resolver_entrada_ruta_existente(csv_basico):
    assert m.ResolutorRutas.resolver_entrada(csv_basico) == csv_basico.resolve()


def test_resolver_entrada_usa_carpeta_base(csv_basico):
    ruta = m.ResolutorRutas.resolver_entrada("ventas.csv", base=csv_basico.parent)
    assert ruta == csv_basico.resolve()


def test_resolver_entrada_no_existe(tmp_path):
    with pytest.raises(FileNotFoundError):
        m.ResolutorRutas.resolver_entrada("no_existe_xyz.csv", base=tmp_path)


def test_resolver_salida_absoluta(tmp_path):
    destino = tmp_path / "x.csv"
    assert m.ResolutorRutas.resolver_salida(destino) == destino


def test_resolver_salida_relativa_usa_configuracion(tmp_path):
    m.Configuracion().carpeta_salida = tmp_path
    assert m.ResolutorRutas.resolver_salida("x.csv") == (tmp_path / "x.csv").resolve()


# ----------------------------------------------------------------------
# Lectura
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "nombre, clase",
    [
        ("a.csv", m.LectorCSV),
        ("a.CSV", m.LectorCSV),
        ("a.db", m.LectorSQLite),
        ("a.sqlite", m.LectorSQLite),
        ("a.sqlite3", m.LectorSQLite),
    ],
)
def test_fabrica_lectores(nombre, clase):
    assert isinstance(m.FabricaLectores.crear(m.Path(nombre)), clase)


def test_fabrica_lectores_formato_no_soportado():
    with pytest.raises(ValueError, match="no soportado"):
        m.FabricaLectores.crear(m.Path("a.xyz"))


def test_fabrica_lectores_registrar_formato_nuevo():
    class LectorFalso(m.Lector):
        def leer(self, fuente, consulta=None):
            return pd.DataFrame({"a": [1]})

    m.FabricaLectores.registrar(".fake", LectorFalso)
    try:
        assert isinstance(m.FabricaLectores.crear(m.Path("x.fake")), LectorFalso)
    finally:
        m.FabricaLectores._registro.pop(".fake")


def test_leer_datos_csv(csv_basico):
    datos = m.LeerDatos(csv_basico)
    assert list(datos.df.columns) == ["id", "ciudad", "total"]
    assert len(datos.df) == 3


def test_leer_datos_sqlite_por_nombre_de_tabla(db_sqlite):
    datos = m.LeerDatos(db_sqlite, consulta="clientes")
    assert len(datos.df) == 2


def test_leer_datos_sqlite_con_consulta(db_sqlite):
    datos = m.LeerDatos(db_sqlite, consulta="SELECT * FROM clientes WHERE id = 2")
    assert datos.df["nombre"].tolist() == ["Luis"]


def test_sqlite_sin_consulta_falla(db_sqlite):
    with pytest.raises(ValueError):
        m.LeerDatos(db_sqlite)


def test_leer_datos_acepta_lector_inyectado(csv_basico):
    lector = MagicMock(spec=m.Lector)
    lector.leer.return_value = pd.DataFrame({"z": [1]})
    datos = m.LeerDatos(csv_basico, lector=lector)
    assert datos.df["z"].tolist() == [1]
    lector.leer.assert_called_once()


# ----------------------------------------------------------------------
# Pasos de limpieza
# ----------------------------------------------------------------------
def test_normalizar_columnas(df_sucio):
    r = m.NormalizarColumnas().aplicar(df_sucio)
    assert list(r.columns) == ["nombre_cliente", "total"]
    assert " Nombre Cliente " in df_sucio.columns  # no muta el original


def test_eliminar_vacios():
    df = pd.DataFrame({"a": [1, None], "b": [2, None]})
    assert len(m.EliminarVacios().aplicar(df)) == 1


def test_eliminar_duplicados():
    df = pd.DataFrame({"a": [1, 1, 2]})
    assert len(m.EliminarDuplicados().aplicar(df)) == 2


def test_recortar_textos():
    df = pd.DataFrame({"a": ["  hola ", None, 5]})
    r = m.RecortarTextos().aplicar(df)
    assert r["a"].iloc[0] == "hola"
    assert pd.isna(r["a"].iloc[1])


def test_rellenar_nulos():
    df = pd.DataFrame({"n": [1.0, None, 3.0], "t": ["a", None, "c"]})
    r = m.RellenarNulos("sin dato").aplicar(df)
    assert r["n"].tolist() == [1.0, 2.0, 3.0]
    assert r["t"].tolist() == ["a", "sin dato", "c"]


def test_limpiador_ejecuta_en_orden_y_resetea_indice():
    df = pd.DataFrame({"a": [1, 1, 2]})
    r = m.Limpiador([m.EliminarDuplicados()]).limpiar(df)
    assert r.index.tolist() == [0, 1]


# ----------------------------------------------------------------------
# Builder
# ----------------------------------------------------------------------
def test_builder_fluido_devuelve_self():
    b = m.LimpiadorBuilder()
    assert b.normalizar_columnas() is b
    assert b.quitar_duplicados() is b


def test_builder_agregar_paso_propio():
    class Duplicar(m.PasoLimpieza):
        def aplicar(self, df):
            return pd.concat([df, df])

    limpiador = m.LimpiadorBuilder().agregar_paso(Duplicar()).build()
    assert len(limpiador.limpiar(pd.DataFrame({"a": [1]}))) == 2


def test_builder_estandar(df_sucio):
    r = m.LimpiadorBuilder.estandar().build().limpiar(df_sucio)
    assert list(r.columns) == ["nombre_cliente", "total"]
    assert r["nombre_cliente"].iloc[0] == "Ana"
    assert len(r) == 2  # se quita el duplicado de "Luis"


def test_limpiar_datos_con_dataframe(df_sucio):
    limpio = m.LimpiarDatos(df_sucio)
    assert limpio.df_original is df_sucio
    assert limpio.columnas == ["nombre_cliente", "total"]


def test_limpiar_datos_con_objeto_con_df(csv_basico):
    limpio = m.LimpiarDatos(m.LeerDatos(csv_basico))
    assert len(limpio.df) == 3


# ----------------------------------------------------------------------
# ExportaciÃ³n
# ----------------------------------------------------------------------
@pytest.fixture
def df_simple():
    return pd.DataFrame({"id": [1, 2], "nombre": ["Ana", "Luis"]})


def test_exportador_csv(df_simple, tmp_path):
    destino = tmp_path / "s.csv"
    assert m.ExportadorCSV().exportar(df_simple, destino) == destino
    assert pd.read_csv(destino).equals(df_simple)


def test_exportador_excel(df_simple, tmp_path):
    pytest.importorskip("openpyxl")
    destino = tmp_path / "s.xlsx"
    m.ExportadorExcel().exportar(df_simple, destino)
    assert pd.read_excel(destino).equals(df_simple)


def test_exportador_html_contenido(df_simple, tmp_path):
    destino = tmp_path / "s.html"
    m.ExportadorHTML(titulo="Ventas <b>").exportar(df_simple, destino)
    html = destino.read_text(encoding="utf-8")
    assert "Ventas &lt;b&gt;" in html
    assert "Ana" in html
    assert "__FILAS__" not in html and "__COLUMNAS__" not in html


def test_exportador_html_no_rompe_script(tmp_path):
    df = pd.DataFrame({"id": [1], "t": ["evil</script>"]})
    destino = tmp_path / "s.html"
    m.ExportadorHTML().exportar(df, destino)
    assert "evil</script>" not in destino.read_text(encoding="utf-8")


def test_exportador_html_indice_de_columna_id(tmp_path):
    df = pd.DataFrame({"x": [1], "id": [2]})
    destino = tmp_path / "s.html"
    m.ExportadorHTML().exportar(df, destino)
    assert "tabla.column(1)" in destino.read_text(encoding="utf-8")


@pytest.mark.parametrize("formato", ["html", "excel", "xlsx", "csv", "CSV"])
def test_fabrica_exportadores_formatos(formato):
    assert isinstance(m.FabricaExportadores.crear(formato), m.Exportador)


def test_fabrica_exportadores_formato_invalido():
    with pytest.raises(ValueError, match="no soportado"):
        m.FabricaExportadores.crear("pdf")


def test_mostrar_datos_exportar_csv(df_simple, tmp_path):
    m.Configuracion().carpeta_salida = tmp_path
    ruta = m.MostrarDatos(df_simple).exportar("csv", "out.csv", abrir=False)
    assert ruta.exists()


def test_mostrar_datos_abre_archivo_si_se_pide(df_simple, tmp_path, monkeypatch):
    llamado = MagicMock()
    monkeypatch.setattr(m, "_abrir_archivo", llamado)
    m.MostrarDatos(df_simple).exportar("csv", tmp_path / "out.csv", abrir=True)
    llamado.assert_called_once()


def test_mostrar_datos_respeta_configuracion(df_simple, tmp_path, monkeypatch):
    llamado = MagicMock()
    monkeypatch.setattr(m, "_abrir_archivo", llamado)
    m.Configuracion().abrir_al_exportar = False
    m.MostrarDatos(df_simple).exportar("csv", tmp_path / "out.csv")
    llamado.assert_not_called()


def test_mostrar_datos_exportar_html(df_simple, tmp_path):
    ruta = m.MostrarDatos(df_simple).exportar_html(tmp_path / "s.html", titulo="T", abrir=False)
    assert "<title>T</title>" in ruta.read_text(encoding="utf-8")


def test_mostrar_datos_acepta_objeto_con_df(df_simple, tmp_path):
    contenedor = MagicMock(df=df_simple)
    ruta = m.MostrarDatos(contenedor).exportar("csv", tmp_path / "o.csv", abrir=False)
    assert ruta.exists()


# ----------------------------------------------------------------------
# GrÃ¡ficos
# ----------------------------------------------------------------------
@pytest.fixture
def df_ventas():
    return pd.DataFrame({"ciudad": ["Cali", "Cali", "BogotÃ¡"], "total": [10, 30, 20]})


def test_graficar_guarda_imagen(df_ventas, tmp_path):
    m.Configuracion().carpeta_salida = tmp_path
    fig = m.GraficarCampos(df_ventas).campos_a_graficar(
        "ciudad", "total", salida="g.png", mostrar=False
    )
    assert (tmp_path / "g.png").exists()
    assert fig is not None


def test_graficar_suma_y_promedio(df_ventas):
    g = m.GraficarCampos(df_ventas)
    fig = g.campos_a_graficar("ciudad", "total", "sum", mostrar=False)
    alturas = sorted(r.get_height() for r in fig.axes[0].patches)
    assert alturas == [20, 40]
    fig = g.campos_a_graficar("ciudad", "total", "mean", mostrar=False)
    alturas = sorted(r.get_height() for r in fig.axes[0].patches)
    assert alturas == [20, 20]


def test_graficar_agregacion_invalida(df_ventas):
    with pytest.raises(ValueError):
        m.GraficarCampos(df_ventas).campos_a_graficar("ciudad", "total", "max", mostrar=False)


def test_graficar_columna_inexistente(df_ventas):
    with pytest.raises(KeyError):
        m.GraficarCampos(df_ventas).campos_a_graficar("nope", "total", mostrar=False)


# ----------------------------------------------------------------------
# Utilidades SQL
# ----------------------------------------------------------------------
@pytest.mark.parametrize("nombre", ["tabla", "_x1", "Col_2"])
def test_identificador_valido(nombre):
    assert m._identificador(nombre) == f"`{nombre}`"


@pytest.mark.parametrize("nombre", ["1abc", "a b", "a;DROP", "a`b", ""])
def test_identificador_invalido(nombre):
    with pytest.raises(ValueError):
        m._identificador(nombre)


def test_where_vacio():
    assert m._construir_where(None) == ("", [])
    assert m._construir_where({}) == ("", [])


def test_where_con_dict():
    where, params = m._construir_where({"ciudad": "Cali", "edad": 30})
    assert where == "`ciudad` = %s AND `edad` = %s"
    assert params == ["Cali", 30]


def test_where_con_tuplas_y_operador():
    where, params = m._construir_where([("total", ">", 100), ("nombre", "like", "A%")])
    assert where == "`total` > %s AND `nombre` LIKE %s"
    assert params == [100, "A%"]


def test_where_none_es_is_null():
    where, params = m._construir_where({"x": None})
    assert where == "`x` IS NULL" and params == []
    where, _ = m._construir_where([("x", "!=", None)])
    assert where == "`x` IS NOT NULL"


def test_where_operador_no_permitido():
    with pytest.raises(ValueError):
        m._construir_where([("a", "; DROP TABLE x --", 1)])


def test_where_columna_maliciosa():
    with pytest.raises(ValueError):
        m._construir_where({"a; DROP TABLE x": 1})


# ----------------------------------------------------------------------
# MySQL (con mocks: no necesita servidor)
# ----------------------------------------------------------------------
@pytest.fixture
def conexion_falsa():
    return MagicMock(spec=m.ConexionMySQL)


def test_conexion_verificar_sin_conectar():
    con = m.ConexionMySQL("h", "u", "p", "d")
    with pytest.raises(ConnectionError):
        con.leer("SELECT 1")


def test_conexion_conectar_error(monkeypatch):
    def falla(**_):
        raise m.mysql.connector.Error("boom")

    monkeypatch.setattr(m.mysql.connector, "connect", falla)
    with pytest.raises(ConnectionError, match="No se pudo conectar"):
        m.ConexionMySQL("h", "u", "p", "d").conectar()


def test_conexion_context_manager_cierra(monkeypatch):
    falsa = MagicMock()
    falsa.is_connected.return_value = True
    monkeypatch.setattr(m.mysql.connector, "connect", lambda **_: falsa)
    with m.ConexionMySQL("h", "u", "p", "d") as db:
        assert db.connection is falsa
    falsa.close.assert_called_once()
    assert db.connection is None


def test_conexion_leer_devuelve_dataframe(monkeypatch):
    cursor = MagicMock()
    cursor.description = [("id",), ("n",)]
    cursor.fetchall.return_value = [(1, "a"), (2, "b")]
    falsa = MagicMock()
    falsa.is_connected.return_value = True
    falsa.cursor.return_value = cursor
    monkeypatch.setattr(m.mysql.connector, "connect", lambda **_: falsa)

    with m.ConexionMySQL("h", "u", "p", "d") as db:
        df = db.leer("SELECT * FROM t")
    assert list(df.columns) == ["id", "n"]
    cursor.close.assert_called_once()


def test_conexion_escribir_rollback_si_falla(monkeypatch):
    cursor = MagicMock()
    cursor.execute.side_effect = m.mysql.connector.Error("fallo")
    falsa = MagicMock()
    falsa.is_connected.return_value = True
    falsa.cursor.return_value = cursor
    monkeypatch.setattr(m.mysql.connector, "connect", lambda **_: falsa)

    with m.ConexionMySQL("h", "u", "p", "d") as db:
        with pytest.raises(m.mysql.connector.Error):
            db.escribir("INSERT ...")
    falsa.rollback.assert_called_once()
    cursor.close.assert_called_once()


def test_lector_mysql_solo_select(conexion_falsa):
    lector = m.LectorMySQL(conexion_falsa)
    with pytest.raises(ValueError):
        lector.consultar("DELETE FROM t")
    conexion_falsa.leer.assert_not_called()


def test_lector_mysql_acepta_select_y_with(conexion_falsa):
    lector = m.LectorMySQL(conexion_falsa)
    lector.consultar("  SELECT 1")
    lector.consultar("WITH a AS (SELECT 1) SELECT * FROM a")
    assert conexion_falsa.leer.call_count == 2


def test_lector_mysql_filtrar(conexion_falsa):
    m.LectorMySQL(conexion_falsa).filtrar("ventas", {"ciudad": "Cali"})
    sql, params = conexion_falsa.leer.call_args.args
    assert sql == "SELECT * FROM `ventas` WHERE `ciudad` = %s"
    assert params == ["Cali"]


def test_lector_mysql_filtrar_exige_filtros(conexion_falsa):
    with pytest.raises(ValueError):
        m.LectorMySQL(conexion_falsa).filtrar("ventas", {})


def test_lector_mysql_ordenar(conexion_falsa):
    m.LectorMySQL(conexion_falsa).ordenar("ventas", "total", ascendente=False, limite=5)
    sql, params = conexion_falsa.leer.call_args.args
    assert sql == "SELECT * FROM `ventas` ORDER BY `total` DESC LIMIT %s"
    assert params == [5]


def test_lector_mysql_contar(conexion_falsa):
    conexion_falsa.leer.return_value = pd.DataFrame({"n": [7]})
    assert m.LectorMySQL(conexion_falsa).contar("ventas", {"ciudad": "Cali"}) == 7
    sql, _ = conexion_falsa.leer.call_args.args
    assert "WHERE `ciudad` = %s" in sql


def test_insertar_mysql(conexion_falsa):
    conexion_falsa.escribir.return_value = (1, 42)
    nuevo_id = m.InsertarMySQL(conexion_falsa).insertar("clientes", {"nombre": "Ana", "edad": 30})
    assert nuevo_id == 42
    sql, params = conexion_falsa.escribir.call_args.args
    assert sql == "INSERT INTO `clientes` (`nombre`, `edad`) VALUES (%s, %s)"
    assert params == ["Ana", 30]


def test_insertar_mysql_sin_datos(conexion_falsa):
    with pytest.raises(ValueError):
        m.InsertarMySQL(conexion_falsa).insertar("clientes", {})


def test_actualizar_mysql(conexion_falsa):
    conexion_falsa.escribir.return_value = (2, 0)
    filas = m.ActualizarMySQL(conexion_falsa).actualizar(
        "clientes", {"ciudad": "Cali"}, {"id": 5}
    )
    assert filas == 2
    sql, params = conexion_falsa.escribir.call_args.args
    assert sql == "UPDATE `clientes` SET `ciudad` = %s WHERE `id` = %s"
    assert params == ["Cali", 5]


def test_actualizar_mysql_exige_where(conexion_falsa):
    with pytest.raises(ValueError, match="WHERE"):
        m.ActualizarMySQL(conexion_falsa).actualizar("clientes", {"a": 1}, {})
    conexion_falsa.escribir.assert_not_called()


def test_actualizar_mysql_sin_datos(conexion_falsa):
    with pytest.raises(ValueError):
        m.ActualizarMySQL(conexion_falsa).actualizar("clientes", {}, {"id": 1})
