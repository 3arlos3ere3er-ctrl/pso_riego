import numpy as np


def fitness(particula, puntos, importancia, n_sensores):
    sensores = particula.reshape(n_sensores, 2)
    distancias = np.linalg.norm(
        puntos[:, None, :] - sensores[None, :, :], axis=2
    )
    distancia_minima = distancias.min(axis=1)
    return (distancia_minima * importancia).sum() / importancia.sum()


def fitness_enjambre(posiciones, puntos, importancia, n_sensores):
    return np.array([
        fitness(particula, puntos, importancia, n_sensores)
        for particula in posiciones
    ])
