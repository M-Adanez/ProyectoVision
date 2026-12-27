import cv2 as cv
from utils import *
from pathlib import Path

import pickle

path_proyecto=Path("./")
PATH_INFERIR=path_proyecto / "inferir"
PATH_MODELOS=path_proyecto / "modelos"


try:
    with open(PATH_MODELOS/"modelo_knn_ajedrez.pkl", "rb") as archivo:
        knn = pickle.load(archivo)
except:
    print("No se ha encontrado modelo en la ruta especificada")
    
def inferir(imagen):
    h, w = imagen.shape[:2]
    
    # COntar cuantos pixeles tiene que tener
    nuevo_h = (h // 8) * 8
    nuevo_w = (w // 8) * 8
    
    # Asegurar multiplo de 8
    inicio_h = (h - nuevo_h) // 2
    inicio_w = (w - nuevo_w) // 2
    
    imagen = imagen[inicio_h:inicio_h + nuevo_h, inicio_w:inicio_w + nuevo_w]

    tablero,_=procesar_tablero(tablero=imagen,nombre_FEN=None)
    fen=""
    i=1
    for casilla in tablero:
        info_casilla=procesar_casilla(casilla)
        pred=knn.predict(info_casilla.reshape(1,-1))[0]

        #ver si es hueco
        if pred in ["HB","HN"]:
            if fen and fen[-1].isdigit():
                fen=fen[:-1]+str(int(fen[-1])+1)
            else:
                fen=fen+"1"
        else:
            fen=fen+pred
            #añadir guion
        if i%8==0:
            fen=fen+"-"
        i+=1
    return fen[:-1]#quitar el guion del fianl

for file in PATH_INFERIR.iterdir():
    if file.is_file():
        # print(file.name)
        imagen=cv.imread(file)
        mostrar_imagen(imagen)
        print(inferir(imagen))