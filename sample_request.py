import base64
from pathlib import Path

import requests

#resumen: Este módulo es un script de ejemplo para enviar una imagen al endpoint /predict 
# de la API y mostrar la respuesta.

API_URL = "http://127.0.0.1:8000/predict"


def image_to_base64(image_path: str) -> str:
    """
    Convierte una imagen local a texto base64.

    Args:
        image_path: Ruta de la imagen local.

    Returns:
        Imagen codificada como string base64.
    """

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"No existe la imagen: {path}")

    with open(path, "rb") as image_file:
        image_bytes = image_file.read()

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    return image_base64


def predict_digit(image_path: str) -> dict:
    """
    Envía una imagen en base64 al endpoint /predict.

    Args:
        image_path: Ruta de la imagen que se quiere clasificar.

    Returns:
        Respuesta JSON de la API.
    """

    image_base64 = image_to_base64(image_path)

    payload = {
        "image_base64": image_base64
    }

    response = requests.post(API_URL, json=payload, timeout=30)

    response.raise_for_status()

    return response.json()


if __name__ == "__main__":
    image_path = "data/test_digit.png"

    result = predict_digit(image_path)

    print("Respuesta de la API:")
    print(result)