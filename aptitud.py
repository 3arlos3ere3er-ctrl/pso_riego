"""
MODULO 2: FUNCION DE APTITUD (FITNESS)
======================================
Recibe una partícula (una propuesta de colocación de sensores) y devuelve
UN número que dice qué tan mala es. PSO busca MINIMIZAR ese número.

Este módulo es la parte del problema que cambiará en los pasos siguientes
(humedad, salinidad, elevación...). El ciclo de PSO nunca cambia.
"""

import numpy as np


def fitness(particula, puntos, importancia, n_sensores):
    """Distancia PONDERADA promedio de los puntos del terreno a su
    sensor más cercano.

    Parámetros
    ----------
    particula   : vector [x1, y1, x2, y2, ...] con las coordenadas de los sensores
    puntos      : tabla (400, 2) con los puntos del terreno
    importancia : vector (400,) con el peso de cada punto (según su cultivo)
    n_sensores  : cuántos sensores hay
    """
    # 1) Vector plano -> tabla (n_sensores, 2): una fila por sensor
    sensores = particula.reshape(n_sensores, 2)

    # 2) Distancia de cada punto a cada sensor -> tabla (400, n_sensores)
    distancias = np.linalg.norm(
        puntos[:, None, :] - sensores[None, :, :], axis=2
    )

    # 3) Para cada punto, la distancia a su sensor MAS CERCANO
    distancia_minima = distancias.min(axis=1)

    # 4) Promedio PONDERADO: los puntos importantes pesan más.
    #    (Antes era: distancia_minima.mean(), todos valían igual.)
    return (distancia_minima * importancia).sum() / importancia.sum()
