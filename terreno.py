import numpy as np

TAMAÑO_TERRENO = 100
RESOLUCION = 20

NOMBRES_CULTIVOS = ["Grano de maíz", "Tomate rojo", "Chile verde"]
PESOS_CULTIVOS = np.array([1.0, 1.8, 1.3])

HUMEDAD_BASE = 25.0
MANCHAS_HUMEDAD = [
    (70, 25, 18, +12.0),
    (25, 70, 20, -10.0),
]
GRADIENTE_X = 0.05

SALINIDAD_BASE = 2.0
GRADIENTE_Y_SAL = 0.012
MANCHAS_SALINIDAD = [
    (80, 80, 15, +2.0),
]

MATERIA_ORGANICA_BASE = 0.70
MANCHAS_MATERIA_ORGANICA = [
    (30, 30, 20, -0.35),
    (75, 65, 20, +0.15),
]

ELEVACION_BASE = 10.0
PENDIENTE_Y = 0.008
MANCHAS_ELEVACION = [
    (30, 40, 14, +0.5),
    (60, 70, 15, -0.5),
    (75, 30, 10, +0.3),
]

PERDIDA_MO_MAXIMA = 0.30

COEF_VARIABILIDAD = 1.0
COEF_ESTRES = 1.0
COEF_DEPRESION = 0.5
COEF_EROSION = 0.5

PESO_SALINIDAD = 0.5
PESO_MATERIA_ORGANICA = 0.5


def crear_puntos_terreno():
    lineas = np.linspace(0, TAMAÑO_TERRENO, RESOLUCION)
    xx, yy = np.meshgrid(lineas, lineas)
    return np.column_stack([xx.ravel(), yy.ravel()])


def asignar_cultivos(puntos):
    limites = [TAMAÑO_TERRENO / 3, 2 * TAMAÑO_TERRENO / 3]
    return np.digitize(puntos[:, 0], limites)


def _sumar_manchas(valores, puntos, manchas):
    x, y = puntos[:, 0], puntos[:, 1]
    for cx, cy, radio, cambio in manchas:
        distancia2 = (x - cx) ** 2 + (y - cy) ** 2
        valores = valores + cambio * np.exp(-distancia2 / (2 * radio ** 2))
    return valores


def _normalizar(valores):
    return (valores - valores.min()) / (valores.max() - valores.min())


def _magnitud_cambio(valores, paso=1.0):
    mapa = valores.reshape(RESOLUCION, RESOLUCION)
    cambio_y, cambio_x = np.gradient(mapa, paso)
    magnitud = np.sqrt(cambio_x ** 2 + cambio_y ** 2)
    return (magnitud / magnitud.max()).ravel()


def simular_humedad(puntos):
    base = HUMEDAD_BASE + GRADIENTE_X * puntos[:, 0]
    return _sumar_manchas(base, puntos, MANCHAS_HUMEDAD)


def simular_salinidad(puntos):
    base = SALINIDAD_BASE + GRADIENTE_Y_SAL * (TAMAÑO_TERRENO - puntos[:, 1])
    return _sumar_manchas(base, puntos, MANCHAS_SALINIDAD)


def simular_materia_organica(puntos):
    base = np.full(len(puntos), MATERIA_ORGANICA_BASE)
    mo = _sumar_manchas(base, puntos, MANCHAS_MATERIA_ORGANICA)
    return np.clip(mo, 0.2, 1.0)


def simular_elevacion(puntos):
    base = ELEVACION_BASE + PENDIENTE_Y * puntos[:, 1]
    return _sumar_manchas(base, puntos, MANCHAS_ELEVACION)


def calcular_erosion(elevacion):
    paso = TAMAÑO_TERRENO / (RESOLUCION - 1)
    return _magnitud_cambio(elevacion, paso)


def aplicar_perdida_materia_organica(materia_organica, erosion):
    return materia_organica * (1 - PERDIDA_MO_MAXIMA * erosion)


def calcular_variabilidad(humedad):
    return _magnitud_cambio(humedad)


def calcular_estres_suelo(salinidad, materia_organica):
    return (PESO_SALINIDAD * _normalizar(salinidad)
            + PESO_MATERIA_ORGANICA * (1 - _normalizar(materia_organica)))


def calcular_depresion(elevacion):
    return 1 - _normalizar(elevacion)


def calcular_importancia(cultivos, variabilidad, estres, depresion, erosion):
    return (PESOS_CULTIVOS[cultivos]
            * (1 + COEF_VARIABILIDAD * variabilidad)
            * (1 + COEF_ESTRES * estres)
            * (1 + COEF_DEPRESION * depresion)
            * (1 + COEF_EROSION * erosion))


def crear_terreno():
    puntos = crear_puntos_terreno()
    cultivos = asignar_cultivos(puntos)

    humedad = simular_humedad(puntos)
    salinidad = simular_salinidad(puntos)
    elevacion = simular_elevacion(puntos)
    erosion = calcular_erosion(elevacion)

    materia_organica = aplicar_perdida_materia_organica(
        simular_materia_organica(puntos), erosion)

    importancia = calcular_importancia(
        cultivos,
        calcular_variabilidad(humedad),
        calcular_estres_suelo(salinidad, materia_organica),
        calcular_depresion(elevacion),
        erosion,
    )

    return {
        "puntos": puntos,
        "cultivos": cultivos,
        "humedad": humedad,
        "salinidad": salinidad,
        "materia_organica": materia_organica,
        "elevacion": elevacion,
        "erosion": erosion,
        "importancia": importancia,
    }
