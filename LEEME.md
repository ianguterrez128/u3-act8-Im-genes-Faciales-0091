# Guia de Preprocesamiento de Imagenes Faciales

**UIII Ac8 - Vision Artificial**  
**Nombre:** Ian Gutierrez Saucedo  
**NC:** 0091

## Objetivo

Aplicar preprocesamiento facial usando OpenCV y NumPy.

## Como ejecutar

1. Coloca imagenes JPG, JPEG, PNG o BMP en `img-original-0091`.
2. Ejecuta `u3-act8-procesamiento_facial-0091.py`.
3. Abre este LEEME.md para consultar los resultados.

## Etapas incluidas

1. Carga de imagenes.
2. Separacion de canales BGR.
3. Escala de grises.
4. Deteccion con cuatro clasificadores de rostro.
5. Deteccion con dos clasificadores de ojos.
6. Enderezamiento.
7. Recorte con padding.
8. Redimensionamiento a 224 x 224.
9. Comparacion INTER_AREA, INTER_LINEAR e INTER_CUBIC.
10. Normalizacion visual.
11. Normalizacion numerica y matriz NPY.

## Resultados de las imagenes

## Imagen: Cate Blanchett.jpg

- Alto: 1281
- Ancho: 960
- Canales: 3

#### 1. Imagen original

![1. Imagen original](<resultados-img-0091/01-originales/Cate Blanchett_original.jpg>)

#### 2. Canal azul

![2. Canal azul](<resultados-img-0091/02-canales-bgr/Cate Blanchett_azul.jpg>)

#### 3. Canal verde

![3. Canal verde](<resultados-img-0091/02-canales-bgr/Cate Blanchett_verde.jpg>)

#### 4. Canal rojo

![4. Canal rojo](<resultados-img-0091/02-canales-bgr/Cate Blanchett_rojo.jpg>)

#### 5. Imagen en escala de grises

![5. Imagen en escala de grises](<resultados-img-0091/03-escala-grises/Cate Blanchett_gris.jpg>)

#### 6. Deteccion de rostro frontalface_default

![6. Deteccion de rostro frontalface_default](<resultados-img-0091/04-deteccion-rostros/Cate Blanchett_rostros_frontalface_default.jpg>)

#### 6. Deteccion de rostro frontalface_alt

![6. Deteccion de rostro frontalface_alt](<resultados-img-0091/04-deteccion-rostros/Cate Blanchett_rostros_frontalface_alt.jpg>)

#### 6. Deteccion de rostro frontalface_alt2

![6. Deteccion de rostro frontalface_alt2](<resultados-img-0091/04-deteccion-rostros/Cate Blanchett_rostros_frontalface_alt2.jpg>)

#### 6. Deteccion de rostro frontalface_alt_tree

![6. Deteccion de rostro frontalface_alt_tree](<resultados-img-0091/04-deteccion-rostros/Cate Blanchett_rostros_frontalface_alt_tree.jpg>)

#### 7. Deteccion de ojos eye

![7. Deteccion de ojos eye](<resultados-img-0091/05-deteccion-ojos/Cate Blanchett_ojos_eye.jpg>)

#### 7. Deteccion de ojos eye_tree_eyeglasses

![7. Deteccion de ojos eye_tree_eyeglasses](<resultados-img-0091/05-deteccion-ojos/Cate Blanchett_ojos_eye_tree_eyeglasses.jpg>)

#### 8. Rostro enderezado

![8. Rostro enderezado](<resultados-img-0091/06-rostros-enderezados/Cate Blanchett_enderezado.jpg>)

- Angulo calculado: -2.86 grados
- Se detectaron dos ojos: Si
#### 9. Recorte de la cara con padding

![9. Recorte de la cara con padding](<resultados-img-0091/07-recortes/Cate Blanchett_recorte.jpg>)

#### 10. Redimensionamiento INTER_AREA 224x224

![10. Redimensionamiento INTER_AREA 224x224](<resultados-img-0091/08-redimensionamiento/Cate Blanchett_INTER_AREA.jpg>)

#### 11. Redimensionamiento INTER_LINEAR 224x224

![11. Redimensionamiento INTER_LINEAR 224x224](<resultados-img-0091/08-redimensionamiento/Cate Blanchett_INTER_LINEAR.jpg>)

#### 12. Redimensionamiento INTER_CUBIC 224x224

![12. Redimensionamiento INTER_CUBIC 224x224](<resultados-img-0091/08-redimensionamiento/Cate Blanchett_INTER_CUBIC.jpg>)

#### 13. Normalizacion visual NORM_MINMAX

![13. Normalizacion visual NORM_MINMAX](<resultados-img-0091/09-normalizacion/Cate Blanchett_normalizada.jpg>)

#### 14. Matriz NumPy normalizada

Archivo: `resultados-img-0091/10-matrices/Cate Blanchett_normalizada.npy`

- Forma: (224, 224, 3)
- Tipo: float32
- Minimo: 0.0000
- Maximo: 1.0000

---

## Referencias

- Guia de Jaime Duran sobre preprocesamiento facial con OpenCV.
- https://www.youtube.com/watch?v=GebcshN4OdE
- https://www.youtube.com/watch?v=z1Cvn3_4yGo
- https://github.com/vjgpt/Face-and-Emotion-Recognition