import matplotlib.pyplot as plt
import numpy as np

mapas = plt.colormaps()#["Blues", "Greens", "Purples", "YlGnBu", "PuBuGn", "Greys", "magma_r", "viridis_r"]
gradiente = np.linspace(0, 1, 256).reshape(1, -1)

fig, axes = plt.subplots(len(mapas), 1, figsize=(8, 4))
for ax, nombre in zip(axes, mapas):
    ax.imshow(gradiente, aspect="auto", cmap=nombre)
    ax.set_ylabel(nombre, rotation=0, ha="right", va="center", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
plt.show()