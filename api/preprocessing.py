import base64 #importamos base64 para decodificar las imágenes que llegan en formato base64 a través de la API
import binascii #importamos binascii para manejar errores relacionados con la decodificación base64
from io import BytesIO #importamos BytesIO para manejar las imágenes decodificadas como flujos de bytes, 
#lo que permite abrirlas con Pillow

import PIL
import numpy as np
from PIL import Image, ImageOps #importamos Image y ImageOps de Pillow para manejar y preprocesar 
#las imágenes recibidas a través de la API - abrir imagen, convertir a escala de grises, redimensionar, etc.
from fastapi import HTTPException, status #importamos HTTPException y status de FastAPI para manejar 
#errores y devolver respuestas con códigos de estado adecuados

#resumen: Este módulo contiene funciones para preprocesar imágenes recibidas en formato base64 a través 
# de la API. Incluye:
#1. remove_base64_header: Elimina el encabezado de una imagen base64 si viene en formato data URL.
#2. decode_base64_image: Decodifica una imagen base64 y la convierte en un objeto PIL.Image, 
# validando errores comunes.
#3. prepare_mnist_image: Preprocesa una imagen para que tenga el mismo formato usado durante el 
# entrenamiento del modelo MNIST (28x28, escala de grises, normalizada).
#4. preprocess_base64_image: Función principal que combina los pasos anteriores para recibir una 
# imagen en base64, decodificarla y transformarla en un array compatible con el modelo entrenado.


def remove_base64_header(image_base64: str) -> str:
    """
    Elimina el encabezado de una imagen base64 si viene en formato data URL.

    Algunas aplicaciones web envían imágenes así:
        data:image/png;base64,iVBORw0KGgoAAA...

    Pero para decodificar la imagen solo necesitamos la parte después de la coma:
        iVBORw0KGgoAAA...

    Args:
        image_base64: Texto base64 recibido desde el cliente.

    Returns:
        Texto base64 limpio, sin encabezado.
    """

    if "," in image_base64:
        return image_base64.split(",", 1)[1]

    return image_base64


def decode_base64_image(image_base64: str) -> Image.Image:
    """
    Decodifica una imagen base64 y la convierte en un objeto PIL.Image.

    Valida y maneja errores básicos:
    - imagen vacía
    - base64 inválido
    - contenido que no corresponde a una imagen
    - imagen corrupta

    Args:
        image_base64: Imagen codificada en base64.

    Returns:
        Imagen cargada con Pillow.

    Raises:
        HTTPException: Si la imagen está vacía, el base64 es inválido
        o el contenido no es una imagen válida.
    """

    if image_base64 is None or not image_base64.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="La imagen base64 no puede estar vacía."
        )

    clean_base64 = remove_base64_header(image_base64.strip())

    try:
        image_bytes = base64.b64decode(clean_base64, validate=True) #validarte true obliga a que el base64 
                                                #sea correcto, si no lo es se lanza una excepción binascii.Error
    except (binascii.Error, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="El contenido enviado no es un base64 válido."
        )

    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="La imagen decodificada está vacía."
        )

    try:
        image = Image.open(BytesIO(image_bytes))
        image.verify() #valida que corresponda a un formato de imagen válido, si no lo es se lanza una excepción 
                        #PIL.UnidentifiedImageError
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="El contenido enviado no corresponde a una imagen válida."
        )

    try:
        image = Image.open(BytesIO(image_bytes)) 
    except Exception: # demas casos de corrupción o problemas al abrir la imagen
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No fue posible abrir la imagen enviada."
        )

    return image


# En esta funcion hacemos el preprocesamiento para que quede con el mismo formato que se usó durante 
# el entrenamiento del modelo MNIST: image = image.convert("L") convertimos a escala de grises, 
# ImageOps.fit con size=(28, 28) redimensiona la imagen a 28x28 píxeles.
def prepare_mnist_image(image: Image.Image) -> np.ndarray:
    """
    Preprocesa una imagen para que tenga el mismo formato usado durante el entrenamiento.

    Durante el entrenamiento usamos MNIST con imágenes:
    - en escala de grises
    - tamaño 28x28
    - valores normalizados entre 0 y 1
    - forma final: (1, 28, 28)

    Args:
        image: Imagen PIL recibida desde la API.

    Returns:
        Array NumPy listo para inferencia con el modelo.
    """

    image = image.convert("L")

    image = ImageOps.fit(
        image,
        size=(28, 28),
        method=Image.Resampling.LANCZOS
    )

    image_array = np.array(image).astype("float32")

    image_array = image_array / 255.0

    mean_pixel_value = image_array.mean()

    if mean_pixel_value > 0.5: #si la imagen es mayormente clara, invertimos los colores para que el fondo sea negro
        image_array = 1.0 - image_array

    image_array = np.expand_dims(image_array, axis=0) #agregamos una dimensión para que la forma final sea (1, 28, 28) como se usó durante el entrenamiento
    # a (1, 28, 28) se refiere a: 1 imagen, 28 píxeles de alto, 28 píxeles de ancho
    return image_array


def preprocess_base64_image(image_base64: str) -> np.ndarray:
    """
    Función principal de preprocesamiento.

    Recibe una imagen en base64, la decodifica y la transforma en un array
    compatible con el modelo entrenado.

    Args:
        image_base64: Imagen codificada en base64.

    Returns:
        Array NumPy con forma (1, 28, 28).
    """

    image = decode_base64_image(image_base64)
    processed_image = prepare_mnist_image(image)

    return processed_image
