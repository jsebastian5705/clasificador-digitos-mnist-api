from typing import Dict #importamos Dict para definir el tipo de datos de un diccionario en las respuestas de la API
from pydantic import BaseModel, Field

#resumen: Este módulo define los esquemas de entrada y salida para la API utilizando Pydantic.
#incluye:
#1. PredictionRequest: Esquema de entrada para el endpoint /predict, que espera un JSON con una imagen 
# codificada en base64.
#2. PredictionResponse: Esquema de salida para el endpoint /predict, que incluye la clase predicha, 
# la confianza y las probabilidades para cada dígito.
#3. HealthResponse: Esquema de salida para el endpoint de salud, que indica el estado de la API.

class PredictionRequest(BaseModel): #Define cómo debe verse el JSON que llega a /predict.
    """
    Esquema de entrada para el endpoint /predict.

    La API espera recibir un JSON con una imagen codificada en base64.
    """

    image_base64: str = Field(
        ...,
        description="Imagen codificada en base64. Puede incluir o no el prefijo data:image/png;base64,"
    )


class PredictionResponse(BaseModel):
    """
    Esquema de salida para el endpoint /predict.

    prediction:
        Dígito predicho por el modelo, entre 0 y 9.

    confidence:
        Probabilidad asociada a la clase predicha.

    probabilities:
        Diccionario con la probabilidad estimada para cada dígito.

    ejemplo de respuesta:
        {
        "0": 0.01,
        "1": 0.02,
        "2": 0.90
        }
    """

    prediction: int = Field(..., description="Dígito predicho por el modelo.")
    confidence: float = Field(..., description="Confianza de la predicción.")
    probabilities: Dict[str, float] = Field(
        ...,
        description="Probabilidades por cada clase del 0 al 9."
    )


class HealthResponse(BaseModel):
    """
    Esquema de salida para verificar el estado de la API.
    """

    status: str
