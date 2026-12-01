import numpy as np
import matplotlib.pyplot as plt
from terreno import NOMBRES_CULTIVOS, TAMAÑO_TERRENO

COLORES_CULTIVOS = ["goldenrod", "tomato", "forestgreen"]


def visualizar_resultados(puntos, sensores, historial, cultivos, importancia):
    fig, ejes = plt.subplots(1, 3, figsize=(16, 5))

    # --- Panel 1: cultivos + sensores ---
    ax = ejes[0]
    for c, nombre in enumerate(NOMBRES_CULTIVOS):
        m = cultivos == c
        ax.scatter(puntos[m, 0], puntos[m, 1], s=18,
                   c=COLORES_CULTIVOS[c], label=nombre)
    ax.scatter(sensores[:, 0], sensores[:, 1], s=250, c="black",
               marker="*", label="Sensores")
    ax.set_title("Cultivos y posición final de sensores")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_aspect("equal")

    # --- Panel 2: mapa de calor de importancia ---
    ax = ejes[1]
    n = int(np.sqrt(len(puntos)))                 # 20 puntos por lado
    mapa = importancia.reshape(n, n)              # 400 valores -> tabla 20x20
    im = ax.imshow(mapa, origin="lower", cmap="YlOrRd",
                   extent=[0, TAMAÑO_TERRENO, 0, TAMAÑO_TERRENO])
    ax.scatter(sensores[:, 0], sensores[:, 1], s=250, c="black", marker="*")
    ax.set_title("Mapa de calor de importancia")
    ax.set_xlabel("x (m)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Peso")

    # --- Panel 3: convergencia ---
    ax = ejes[2]
    ax.plot(historial)
    ax.set_title("Convergencia del PSO")
    ax.set_xlabel("Iteración")
    ax.set_ylabel("Mejor fitness")
    ax.grid(True)

    plt.tight_layout()
    plt.savefig("resultado_pso.png", dpi=120)
    plt.show()
