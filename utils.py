from pathlib import Path
import numpy as np
import cv2 as cv
from tqdm import tqdm#barraprogreso
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def cargar_imagenes(carpeta:Path,nombre_archivo_out:str ="dataset"):
    """
    Carga las imagenes y las guarda en un .npz de numpy para que esten ya en modo numero para cargarlas en el futuro mas veces
    """
    lista_img=[]
    labels=[]
    if not carpeta.exists():
        print("La carpeta no Existe o no se ha Encontrado")
        return None,None
    else:
        archivos = [f for f in carpeta.iterdir() if f.is_file()]
        for archivo in tqdm(archivos,desc="Cargando imagenes",unit="imagenes"):
            labels.append(archivo.stem)#sin extension
            img = cv.imread(str(archivo), cv.IMREAD_GRAYSCALE)
            if img is None:
                continue
            lista_img.append(img)

        lista_img = np.array(lista_img, dtype=np.uint8)
        labels = np.array(labels)
        np.savez(f"./data/{nombre_archivo_out}.npz", labels=labels, imgs=lista_img)

        # cv.imshow(labels[0],lista_img[0])
        # cv.waitKey(0)
        # cv.destroyAllWindows()
    return lista_img,labels


def procesar_tablero(tablero:np.ndarray,nombre_FEN:str):
    """
        Returnea las casillas en modo array y el fen en modo string. por separado
    """
    casillas=[]
    for fila in np.vsplit(tablero,8): #son 8 casillas
        for casilla in np.hsplit(fila,8):
            casillas.append(casilla)

    casillas=np.array(casillas, dtype=np.uint8)
    etiquetas=[]
    if nombre_FEN is not None:
        fila_FEN=nombre_FEN.split("-")
        color_blanco=True #ARRIBA IZQUIERDA ->SIEMPRE BLANCO
        for fila in fila_FEN:
            for char in fila:
                if char in ["1","2","3","4","5","6","7","8"]:
                    for _ in range(int(char)):
                        etiquetas.append("HB" if color_blanco else "HN")
                        color_blanco = not color_blanco
                else:
                    etiquetas.append(char)
                    color_blanco = not color_blanco
            color_blanco = not color_blanco
    return casillas,etiquetas

def mostrar_imagen(matriz,nombre="Imagen"):
    cv.imshow(nombre,matriz)
    cv.waitKey(0)
    cv.destroyAllWindows()


#HOGDescriptor para obtener paramoetros de cada casulla
hog = cv.HOGDescriptor(
    _winSize=(48,48),
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9)

def procesar_casilla(casilla: np.ndarray) -> np.ndarray:
    """
    Recive una casilla y devuelve el Histograma de gradientes mediante HOGDescriptor
    """
    cas = casilla[1:49, 1:49]#Dejar margen a los lados

    feat_hog = hog.compute(cas).flatten()

    # histograma de brillo en 32 bins
    hist = cv.calcHist([cas], [0], None, [32], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-7)  # Normalizamos entre 0 y 1 para equilibrar con HOG

    # concatenamos ambos en un único vector de 932 números por casilla
    return np.hstack([feat_hog, hist])


def matriz_conf(fens_test,predicciones):
    """
        Genera y guarda una matriz de confusión
    """
    clases = sorted(list(set(fens_test)))
    cm = confusion_matrix(fens_test, predicciones, labels=clases)
    fig, ax = plt.subplots(figsize=(11, 9))
    norm_log = SymLogNorm(linthresh=1, linscale=0.5, vmin=0, vmax=cm.max())
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases)

    disp.plot(
        ax=ax,
        cmap="YlGnBu",
        values_format="d",  # Números enteros sin notación científica
        xticks_rotation=45,
        im_kw={"norm": norm_log}
    )

    plt.title("Matriz de Confusión - Clasificador kNN Ajedrez")
    plt.tight_layout()
    plt.savefig("matriz_confusion.png", dpi=300)  # La guarda en alta calidad porque sino no se leen los numeros
