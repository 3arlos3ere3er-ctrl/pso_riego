from terreno import TAMAÑO_TERRENO, crear_terreno
from aptitud import fitness_enjambre
from pso import ejecutar_pso
from visualizacion import visualizar_resultados


N_SENSORES = 3
N_PARTICULAS = 100
N_ITERACIONES = 50
W = 0.8
C1 = 1.5
C2 = 1
SEMILLA = 9

TERRENO = crear_terreno()
PUNTOS = TERRENO["puntos"]
IMPORTANCIA = TERRENO["importancia"]


def evaluar(posiciones):
    return fitness_enjambre(posiciones, PUNTOS, IMPORTANCIA, N_SENSORES)


gbest_pos, gbest_valor, historial = ejecutar_pso(
    evaluar,
    n_dimensiones=N_SENSORES * 2,
    limite=TAMAÑO_TERRENO,
    n_particulas=N_PARTICULAS,
    n_iteraciones=N_ITERACIONES,
    w=W, c1=C1, c2=C2,
    semilla=SEMILLA,
    imprimir=True,
)

sensores_finales = gbest_pos.reshape(N_SENSORES, 2)
print("\nPosiciones finales de los sensores (x, y):")
for k, (x, y) in enumerate(sensores_finales, start=1):
    print(f"  Sensor {k}: ({x:.2f}, {y:.2f})")
print(f"Distancia ponderada final: {gbest_valor:.4f}")

visualizar_resultados(TERRENO, sensores_finales, historial)
