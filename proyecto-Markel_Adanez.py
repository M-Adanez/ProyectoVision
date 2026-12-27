#PREPROCESADO DE IMAGENES
import cv2 as cv
from pathlib import Path
import utils as utils
import sys
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

#NO PUEDO SUBIR LOS ARCHIVOS NI EL MODELO A ALUD PORQUE PESAN DEMASIADO, PONGO LOS ENLACES DE DESCARGA
path_proyecto=Path("./")
PATH_MODELOS=path_proyecto/ "modelos" #primero entrenar modelo o descargar: https://drive.google.com/file/d/1rA561MwmpHRyIg-a6KT5-rIXZN9ObN1I/view?usp=sharing
PATH_DATA=path_proyecto/"data" #rellenar con datos de repositorio https://github.com/M-Adanez/ProyectoVision/tree/main/data

PATH_DATA.mkdir(parents=True, exist_ok=True)
PATH_MODELOS.mkdir(parents=True, exist_ok=True)


if LEER_DESDE_ARCHIVO:=True:
    
    datos = np.load(str(PATH_DATA/"dataset_mezclado.npz"))
    lista_imagenes = datos["imgs"]
    etiquetas = datos["labels"]

else:
    carpeta=PATH_DATA / "dataset"
    
    lista_imagenes,etiquetas=utils.cargar_imagenes(carpeta,"dataset_mezclado")

print("LONGITUD NPZ:",len(lista_imagenes))


if lista_imagenes.all()==None:
    sys.exit(1)

# print(lista_imagenes[0])
# casillas,fens=utils.procesar_tablero(lista_imagenes[7],etiquetas[7])

# for i in range(15):
#     print(fens[i])
#     utils.mostrar_imagen(casillas[i])

casillas_procesadas=[]
etiquetas_indiv=[]
for i in range(len(lista_imagenes)):
    casillas, labels_casillas = utils.procesar_tablero(lista_imagenes[i], etiquetas[i])
    for casilla, fen in zip(casillas, labels_casillas):
        casillas_procesadas.append(utils.procesar_casilla(casilla))
        etiquetas_indiv.append(fen)

casillas_procesadas=np.array(casillas_procesadas)
etiquetas_indiv=np.array(etiquetas_indiv)

#ENTRENAMIENTO

#separar train test con seed
imgs_train, imgs_test, fens_train, fens_test = train_test_split(
    casillas_procesadas, etiquetas_indiv, test_size=0.2, random_state=42
)
print("Train:", imgs_train.shape, fens_train.shape)
print("Test:", imgs_test.shape, fens_test.shape)

if ENTRENAR:=True:
    knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=-1)
    knn.fit(imgs_train, fens_train)

    with open(PATH_MODELOS / "modelo_knn_ajedrez.pkl", "wb") as archivo:
        pickle.dump(knn, archivo)
else:
    with open(PATH_MODELOS/"modelo_knn_ajedrez.pkl", "rb") as archivo:
        knn = pickle.load(archivo)

predicciones = knn.predict(imgs_test)
precision = accuracy_score(fens_test, predicciones)

print(f"Accuracy:{precision * 100:.2f}%\n")
print("Resultados:")
print(classification_report(fens_test, predicciones))

utils.matriz_conf(fens_test,predicciones)


