# ==========================================================
# UIII Ac8 - PREPROCESAMIENTO DE IMAGENES FACIALES
# Nombre: Ian Gutierrez Saucedo
# NC: 0091
# Python - OpenCV - NumPy - Matplotlib
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import math

# ==========================================================
# 1. CONFIGURACION
# ==========================================================

carpeta_original = "img-original-0091"
carpeta_resultados = "resultados-img-0091"

os.makedirs(carpeta_original, exist_ok=True)
os.makedirs(carpeta_resultados, exist_ok=True)

# ==========================================================
# 2. FUNCION PARA MOSTRAR Y GUARDAR IMAGENES
# ==========================================================

def mostrar_imagen(titulo, imagen, nombre):

    plt.figure(figsize=(7, 5))

    if len(imagen.shape) == 2:
        plt.imshow(imagen, cmap="gray")
    else:
        imagen_rgb = cv2.cvtColor(
            imagen,
            cv2.COLOR_BGR2RGB
        )
        plt.imshow(imagen_rgb)

    plt.title(titulo)
    plt.axis("off")
    plt.tight_layout()

    ruta = os.path.join(
        carpeta_resultados,
        nombre + ".png"
    )

    plt.savefig(ruta, bbox_inches="tight")
    plt.show()
    plt.close()

    return ruta

# ==========================================================
# 3. CARGA DE IMAGENES
# ==========================================================

archivos = [
    archivo for archivo in os.listdir(carpeta_original)
    if archivo.lower().endswith(
        (".jpg", ".jpeg", ".png", ".bmp")
    )
]

if len(archivos) == 0:
    print("Agrega imagenes en img-original-0091")

# ==========================================================
# 4. CLASIFICADORES HAAR
# ==========================================================

ruta_haar = cv2.data.haarcascades

face_cascade = cv2.CascadeClassifier(
    ruta_haar + "haarcascade_frontalface_default.xml"
)

face_alt = cv2.CascadeClassifier(
    ruta_haar + "haarcascade_frontalface_alt.xml"
)

face_alt2 = cv2.CascadeClassifier(
    ruta_haar + "haarcascade_frontalface_alt2.xml"
)

face_tree = cv2.CascadeClassifier(
    ruta_haar + "haarcascade_frontalface_alt_tree.xml"
)

eyes_cascade = cv2.CascadeClassifier(
    ruta_haar + "haarcascade_eye.xml"
)

eyes_glasses = cv2.CascadeClassifier(
    ruta_haar + "haarcascade_eye_tree_eyeglasses.xml"
)

# ==========================================================
# 5. PROCESAMIENTO DE IMAGENES
# ==========================================================

for archivo in archivos:

    nombre = os.path.splitext(archivo)[0]

    ruta = os.path.join(
        carpeta_original,
        archivo
    )

    print("\nProcesando:", archivo)

    # ======================================================
    # 5.1 CARGA DE IMAGENES
    # ======================================================

    img = cv2.imread(
        ruta,
        cv2.IMREAD_COLOR
    )

    if img is None:
        print("No se pudo cargar la imagen")
        continue

    print("Tipo:", type(img))
    print("Dimensiones (Alto, Ancho, Canales):", img.shape)

    mostrar_imagen(
        "Imagen original",
        img,
        nombre + "_01_original"
    )

    # ======================================================
    # 5.2 SEPARACION DE CANALES BGR (A COLOR COMO EN LA GUIA)
    # ======================================================

    # Canal Azul (apagamos Verde [1] y Rojo [2])
    canal_azul = img.copy()
    canal_azul[:, :, 1] = 0
    canal_azul[:, :, 2] = 0

    # Canal Verde (apagamos Azul [0] y Rojo [2])
    canal_verde = img.copy()
    canal_verde[:, :, 0] = 0
    canal_verde[:, :, 2] = 0

    # Canal Rojo (apagamos Azul [0] y Verde [1])
    canal_rojo = img.copy()
    canal_rojo[:, :, 0] = 0
    canal_rojo[:, :, 1] = 0

    mostrar_imagen(
        "Canal azul (B)",
        canal_azul,
        nombre + "_02_azul"
    )

    mostrar_imagen(
        "Canal verde (G)",
        canal_verde,
        nombre + "_03_verde"
    )

    mostrar_imagen(
        "Canal rojo (R)",
        canal_rojo,
        nombre + "_04_rojo"
    )

    # ======================================================
    # 5.3 VERSION EN ESCALA DE GRISES
    # ======================================================

    gris = cv2.imread(
        ruta,
        cv2.IMREAD_GRAYSCALE
    )

    mostrar_imagen(
        "Imagen en escala de grises",
        gris,
        nombre + "_05_grises"
    )

    # ======================================================
    # 5.4 COMPARATIVA DE CLASIFICADORES DE ROSTRO
    # ======================================================

    clasificadores_rostro = [
        ("default", face_cascade),
        ("alt", face_alt),
        ("alt2", face_alt2),
        ("alt_tree", face_tree)
    ]

    for nombre_clasificador, clasificador in clasificadores_rostro:

        faces_detected = clasificador.detectMultiScale(
            gris,
            scaleFactor=1.1,
            minNeighbors=5
        )

        imagen_deteccion = img.copy()

        for (x, y, w, h) in faces_detected:
            cv2.rectangle(
                imagen_deteccion,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        mostrar_imagen(
            "Deteccion de rostro: " + nombre_clasificador,
            imagen_deteccion,
            nombre + "_06_rostro_" + nombre_clasificador
        )

    # ======================================================
    # 5.5 DETECCION PRINCIPAL DE ROSTRO
    # ======================================================

    faces_detected = face_cascade.detectMultiScale(
        gris,
        scaleFactor=1.1,
        minNeighbors=5
    )

    if len(faces_detected) == 0:
        print("No se detecto ningun rostro")
        continue

    # Elegir el rostro mas grande (mayor area)
    x, y, w, h = max(
        faces_detected,
        key=lambda cara: cara[2] * cara[3]
    )

    face_gray = gris[y:y+h, x:x+w]

    # ======================================================
    # 5.6 DETECCION DE OJOS (MITAD SUPERIOR DEL ROSTRO)
    # ======================================================

    # Limitamos la busqueda al 60% superior de la cara para evitar confundir boca/nariz con ojos
    mitad_superior_gray = face_gray[0:int(h * 0.6), :]

    clasificadores_ojos = [
        ("normal", eyes_cascade),
        ("gafas", eyes_glasses)
    ]

    ojos_detectados = []

    for nombre_clasificador, clasificador in clasificadores_ojos:

        eyes = clasificador.detectMultiScale(
            mitad_superior_gray,
            scaleFactor=1.1,
            minNeighbors=5
        )

        # Si detecta mas de 2 objetos, nos quedamos con los 2 de mayor area
        if len(eyes) > 2:
            eyes = sorted(
                eyes,
                key=lambda ojo: ojo[2] * ojo[3],
                reverse=True
            )[:2]

        imagen_ojos = img.copy()

        cv2.rectangle(
            imagen_ojos,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(
                imagen_ojos,
                (x + ex, y + ey),
                (x + ex + ew, y + ey + eh),
                (255, 255, 255),
                2
            )

        mostrar_imagen(
            "Deteccion de ojos: " + nombre_clasificador,
            imagen_ojos,
            nombre + "_07_ojos_" + nombre_clasificador
        )

        if nombre_clasificador == "normal" and len(eyes) == 2:
            ojos_detectados = eyes
        elif nombre_clasificador == "gafas" and len(ojos_detectados) < 2 and len(eyes) == 2:
            # Respaldo por si la persona usa lentes y el normal fallo
            ojos_detectados = eyes

    # ======================================================
    # 5.7 ENDEREZAR LA IMAGEN COMPLETA
    # ======================================================

    img_enderezada = img.copy()
    x_recto, y_recto, w_recto, h_recto = x, y, w, h

    if len(ojos_detectados) == 2:

        centros = []
        for (ex, ey, ew, eh) in ojos_detectados:
            centros.append((
                ex + ew / 2,
                ey + eh / 2
            ))

        # Ordenar de izquierda a derecha por coordenada X
        centros = sorted(
            centros,
            key=lambda punto: punto[0]
        )

        ojo_izquierdo = centros[0]
        ojo_derecho = centros[1]

        dx = ojo_derecho[0] - ojo_izquierdo[0]
        dy = ojo_derecho[1] - ojo_izquierdo[1]

        angle = math.degrees(
            math.atan2(dy, dx)
        )

        alto_img, ancho_img = img.shape[:2]
        centro_rostro = (x + w / 2, y + h / 2)

        M = cv2.getRotationMatrix2D(
            centro_rostro,
            angle,
            1.0
        )

        # Rotamos la imagen completa para no cortar esquinas ni orejas
        img_enderezada = cv2.warpAffine(
            img,
            M,
            (ancho_img, alto_img)
        )

        print(f"Angulo de inclinacion corregido: {angle:.2f} grados")

        # Volvemos a detectar el rostro sobre la imagen ya enderezada (como indica la guia)
        gris_enderezada = cv2.cvtColor(
            img_enderezada,
            cv2.COLOR_BGR2GRAY
        )

        faces_rectas = face_cascade.detectMultiScale(
            gris_enderezada,
            scaleFactor=1.1,
            minNeighbors=5
        )

        if len(faces_rectas) > 0:
            x_recto, y_recto, w_recto, h_recto = max(
                faces_rectas,
                key=lambda cara: cara[2] * cara[3]
            )
    else:
        print("No se detectaron dos ojos para enderezar; se conserva orientacion original")

    mostrar_imagen(
        "Imagen enderezada",
        img_enderezada,
        nombre + "_08_enderezado"
    )

    # ======================================================
    # 5.8 RECORTE DE LA CARA ENDEREZADA CON PADDING
    # ======================================================

    padding = 20

    alto, ancho = img_enderezada.shape[:2]

    x1 = max(0, x_recto - padding)
    y1 = max(0, y_recto - padding)
    x2 = min(ancho, x_recto + w_recto + padding)
    y2 = min(alto, y_recto + h_recto + padding)

    crop = img_enderezada[y1:y2, x1:x2].copy()

    mostrar_imagen(
        "Recorte de rostro enderezado con padding",
        crop,
        nombre + "_09_crop"
    )

    # ======================================================
    # 5.9 REDIMENSIONAMIENTO DE IMAGENES (COMPARATIVA)
    # ======================================================

    # INTER_AREA: ideal para reducir tamano
    img_area = cv2.resize(
        crop,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    # INTER_LINEAR: balance velocidad/calidad
    img_linear = cv2.resize(
        crop,
        (224, 224),
        interpolation=cv2.INTER_LINEAR
    )

    # INTER_CUBIC: mayor calidad al ampliar (mas lento)
    img_cubic = cv2.resize(
        crop,
        (224, 224),
        interpolation=cv2.INTER_CUBIC
    )

    mostrar_imagen(
        "INTER_AREA 224x224",
        img_area,
        nombre + "_10_inter_area"
    )

    mostrar_imagen(
        "INTER_LINEAR 224x224",
        img_linear,
        nombre + "_11_inter_linear"
    )

    mostrar_imagen(
        "INTER_CUBIC 224x224",
        img_cubic,
        nombre + "_12_inter_cubic"
    )

    # ======================================================
    # 5.10 NORMALIZACION VISUAL (CONTRASTE 0-255)
    # ======================================================

    norm_img = np.zeros(
        (224, 224, 3),
        dtype=np.uint8
    )

    norm_img = cv2.normalize(
        img_area,
        norm_img,
        0,
        255,
        cv2.NORM_MINMAX
    )

    mostrar_imagen(
        "Normalizacion visual NORM_MINMAX",
        norm_img,
        nombre + "_13_normalizacion"
    )

    # ======================================================
    # 5.11 NORMALIZACION PARA DEEP LEARNING (0.0 - 1.0)
    # ======================================================

    imagen_float = norm_img.astype(np.float32)

    imagen_normalizada = imagen_float / 255.0

    np.save(
        os.path.join(
            carpeta_resultados,
            nombre + "_matriz_normalizada.npy"
        ),
        imagen_normalizada
    )

    print("Forma tensor final:", imagen_normalizada.shape)
    print("Valor minimo:", imagen_normalizada.min())
    print("Valor maximo:", imagen_normalizada.max())
    print("Imagen terminada:", archivo)

# ==========================================================
# 6. FINALIZACION
# ==========================================================

print("\n====================================")
print("PROCESAMIENTO FINALIZADO")
print("Revisa resultados-img-0091")
print("====================================")
print("programa realizado por Ian Gutierrez NC=0091")


