import numpy as np
import matplotlib.pyplot as plt
from terreno import NOMBRES_CULTIVOS, TAMAÑO_TERRENO

COLORES_CULTIVOS = ["goldenrod", "tomato", "forestgreen"]
EXTENT = [0, TAMAÑO_TERRENO, 0, TAMAÑO_TERRENO]


def _dibujar_sensores(ax, sensores):
    ax.scatter(sensores[:, 0], sensores[:, 1], s=220, c="black",
               marker=".", edgecolors="white", label="Sensores")


def _mapa_de_calor(fig, ax, valores, sensores, titulo, etiqueta, cmap):
    n = int(np.sqrt(len(valores)))
    im = ax.imshow(valores.reshape(n, n), origin="lower", cmap=cmap, extent=EXTENT)
    _dibujar_sensores(ax, sensores)
    ax.set_title(titulo, fontsize=11)
    ax.set_xlabel("x (m)")
    fig.colorbar(im, ax=ax, fraction=0.046, label=etiqueta)


def visualizar_resultados(terreno, sensores, historial):
    puntos = terreno["puntos"]
    cultivos = terreno["cultivos"]

    fig, ejes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")

    ax = ejes[0, 0]
    for c, nombre in enumerate(NOMBRES_CULTIVOS):
        m = cultivos == c
        ax.scatter(puntos[m, 0], puntos[m, 1], s=14,
                   c=COLORES_CULTIVOS[c], label=nombre)
    _dibujar_sensores(ax, sensores)
    ax.set_title("Cultivos y sensores", fontsize=11)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.set_aspect("equal")

    _mapa_de_calor(fig, ejes[0, 1], terreno["humedad"], sensores,
                   "Humedad simulada", "Humedad (%)", "Blues")
    _mapa_de_calor(fig, ejes[0, 2], terreno["salinidad"], sensores,
                   "Salinidad simulada", "CE (dS/m)", "Purples")
    _mapa_de_calor(fig, ejes[0, 3], terreno["materia_organica"], sensores,
                   "Materia orgánica (tras erosión)", "M.O. (%)", "YlGn")
    _mapa_de_calor(fig, ejes[1, 0], terreno["elevacion"], sensores,
                   "Elevación simulada", "Elevación (m)", "terrain")
    _mapa_de_calor(fig, ejes[1, 1], terreno["erosion"], sensores,
                   "Índice de erosión", "Erosión (0-1)", "Oranges")
    _mapa_de_calor(fig, ejes[1, 2], terreno["importancia"], sensores,
                   "Importancia final", "Peso", "YlOrRd")

    ax = ejes[1, 3]
    ax.plot(historial)
    ax.set_title("Convergencia del PSO", fontsize=11)
    ax.set_xlabel("Iteración")
    ax.set_ylabel("Mejor fitness")
    ax.grid(True)

    plt.savefig("resultado_pso.png", dpi=100)
    plt.show()
