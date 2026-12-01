"""
MODULO 3: EJECUCION (main)
==========================
Contiene el ciclo de PSO. Une el terreno y la función de aptitud.
Este archivo NO cambia cuando agreguemos variables nuevas al problema.
"""

import numpy as np
from terreno import TAMAÑO_TERRENO, crear_terreno
from aptitud import fitness
from visualizacion import visualizar_resultados

# --- Parámetros del problema ---
N_SENSORES = 5

# --- Parámetros de PSO ---
N_PARTICULAS = 30
N_ITERACIONES = 100
W = 0.7     # inercia
C1 = 1.5    # atracción a su mejor posición personal (pbest)
C2 = 1.5    # atracción a la mejor posición del enjambre (gbest)

DIMENSIONES = N_SENSORES * 2
rng = np.random.default_rng(42)

# --- Terreno (viene de terreno.py) ---
PUNTOS, CULTIVOS, IMPORTANCIA = crear_terreno()


def evaluar(particula):
    """Atajo: llama a fitness con los datos del terreno."""
    return fitness(particula, PUNTOS, IMPORTANCIA, N_SENSORES)


# --- Inicialización del enjambre ---
posiciones = rng.uniform(0, TAMAÑO_TERRENO, size=(N_PARTICULAS, DIMENSIONES))
velocidades = rng.uniform(-5, 5, size=(N_PARTICULAS, DIMENSIONES))
pbest_pos = posiciones.copy()
pbest_valor = np.array([evaluar(p) for p in posiciones])
indice_mejor = pbest_valor.argmin()
gbest_pos = pbest_pos[indice_mejor].copy()
gbest_valor = pbest_valor[indice_mejor]
historial = [gbest_valor]

# --- Ciclo principal ---
for iteracion in range(N_ITERACIONES):
    r1 = rng.random((N_PARTICULAS, DIMENSIONES))
    r2 = rng.random((N_PARTICULAS, DIMENSIONES))

    # Velocidad = inercia + empujón al pbest + empujón al gbest
    velocidades = (
        W * velocidades
        + C1 * r1 * (pbest_pos - posiciones)
        + C2 * r2 * (gbest_pos - posiciones)
    )

    posiciones = posiciones + velocidades
    posiciones = np.clip(posiciones, 0, TAMAÑO_TERRENO)

    for i in range(N_PARTICULAS):
        valor = evaluar(posiciones[i])
        if valor < pbest_valor[i]:
            pbest_valor[i] = valor
            pbest_pos[i] = posiciones[i].copy()
            if valor < gbest_valor:
                gbest_valor = valor
                gbest_pos = posiciones[i].copy()

    historial.append(gbest_valor)

    if (iteracion + 1) % 20 == 0:
        print(f"Iteración {iteracion + 1:3d} | mejor fitness = {gbest_valor:.4f}")

# --- Resultados ---
sensores_finales = gbest_pos.reshape(N_SENSORES, 2)
print("\nPosiciones finales de los sensores (x, y):")
for k, (x, y) in enumerate(sensores_finales, start=1):
    print(f"  Sensor {k}: ({x:.2f}, {y:.2f})")
print(f"Distancia ponderada final: {gbest_valor:.4f}")

visualizar_resultados(PUNTOS, sensores_finales, historial, CULTIVOS, IMPORTANCIA)