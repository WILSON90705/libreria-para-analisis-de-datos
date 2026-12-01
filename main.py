from component import (
    Configuracion,
    LeerDatos,
    LimpiadorBuilder,
    LimpiarDatos,
    MostrarDatos,
)

# Singleton: una sola configuración para toda la app
config = Configuracion()
config.abrir_al_exportar = True      
datos = LeerDatos("archivo.csv")
print("Filas leídas:", datos.df.shape)


limpiador = (
    LimpiadorBuilder()
    .normalizar_columnas()
    .quitar_vacios()
    .recortar_textos()
    .quitar_duplicados()
    .build()
)
limpio = LimpiarDatos(datos, limpiador)
print("Filas después de limpiar:", limpio.df.shape)

vista = MostrarDatos(limpio)
print(vista.exportar("html", "salida.html", titulo="Ventas"))
print(vista.exportar("excel", "salida.xlsx"))