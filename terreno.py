"""
MODULO 1: TERRENO
=================
Aquí se define el "mapa del problema": dónde están los puntos del terreno
y qué cultivo hay en cada uno. Este módulo NO sabe nada de PSO.

Paso 2 (cultivos): cada punto del terreno pertenece a un cultivo y cada
cultivo tiene un peso de importancia. Más peso = es más importante que
un sensor quede cerca de ese punto.
"""

import numpy as np

# --- Parámetros del terreno ---------------------------------------------
TAMAÑO_TERRENO = 100   # el terreno va de 0 a 100 m en x y en y
RESOLUCION = 20        # cuadrícula de 20 x 20 puntos = 400 puntos

# --- Cultivos -----------------------------------------------------------
# El índice de cada cultivo es su número: 0 = maíz, 1 = tomate, 2 = chile
NOMBRES_CULTIVOS = ["Maíz", "Tomate", "Chile"]

# Peso de importancia de cada cultivo (EJEMPLO: tú debes justificar tus
# valores según los requerimientos hídricos de cada cultivo).
#   Maíz  -> 1.0 (peso base)
#   Tomate-> 2.0 (más sensible al estrés hídrico)
#   Chile -> 1.5 (sensibilidad intermedia)
PESOS_CULTIVOS = np.array([1.1, 1.9, 1.3])


def crear_puntos_terreno():
    """Devuelve una tabla de forma (400, 2) con las coordenadas (x, y)
    de todos los puntos del terreno."""
    lineas = np.linspace(0, TAMAÑO_TERRENO, RESOLUCION)
    xx, yy = np.meshgrid(lineas, lineas)
    return np.column_stack([xx.ravel(), yy.ravel()])


def asignar_cultivos(puntos):
    """Reparte el terreno en 3 franjas verticales, una por cultivo.

    x de 0 a 33    -> cultivo 0 (maíz)
    x de 33 a 66   -> cultivo 1 (tomate)
    x de 66 a 100  -> cultivo 2 (chile)

    Devuelve un vector de 400 números (0, 1 o 2): el cultivo de cada punto.
    """
    limites = [TAMAÑO_TERRENO / 3, 2 * TAMAÑO_TERRENO / 3]
    return np.digitize(puntos[:, 0], limites)


def calcular_importancia(cultivos):
    """Convierte el cultivo de cada punto en su peso de importancia.
    Ejemplo: cultivos = [0, 1, 2]  ->  importancia = [1.0, 2.0, 1.5]
    """
    return PESOS_CULTIVOS[cultivos]


def crear_terreno():
    """Arma todo el terreno y lo devuelve listo para usar."""
    puntos = crear_puntos_terreno()
    cultivos = asignar_cultivos(puntos)
    importancia = calcular_importancia(cultivos)
    return puntos, cultivos, importancia
