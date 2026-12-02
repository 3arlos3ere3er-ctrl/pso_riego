import numpy as np
from pyswarms.single.global_best import GlobalBestPSO


def ejecutar_pso(funcion_aptitud, n_dimensiones, limite,
                 n_particulas=100, n_iteraciones=50,
                 w=0.8, c1=1.5, c2=1.0, semilla=9, imprimir=False):
    np.random.seed(semilla)
    opciones = {"w": w, "c1": c1, "c2": c2}
    limites = (np.zeros(n_dimensiones), np.full(n_dimensiones, limite))

    optimizador = GlobalBestPSO(
        n_particles=n_particulas,
        dimensions=n_dimensiones,
        options=opciones,
        bounds=limites,
    )

    gbest_valor, gbest_pos = optimizador.optimize(
        funcion_aptitud, iters=n_iteraciones, verbose=imprimir
    )
    historial = optimizador.cost_history

    return gbest_pos, gbest_valor, historial
