import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from fastapi import HTTPException, status

#resumen: Este módulo contiene la clase MNISTPredictor, que es responsable de cargar el modelo 
# entrenado y realizar predicciones sobre imágenes preprocesadas. Incluye:
#1. __init__: Inicializa el predictor, cargando el modelo desde la ruta especificada o desde 
# la variable de entorno MODEL_PATH.
#2. _load_model: Método privado que carga el modelo Keras desde disco, manejando errores 
# si el archivo no existe o no puede cargarse.
#3. predict: Método que realiza la predicción sobre una imagen ya preprocesada, validando 
# el formato de la imagen y devolviendo la clase predicha, la confianza y las probabilidades 
# para cada clase.

#ruta por defecto del modelo exportado desde el notebook, 
# se puede sobrescribir con la variable de entorno MODEL_PATH 
# o enviando un argumento al inicializar MNISTPredictor
DEFAULT_MODEL_PATH = "models/clasificador_digitos_mnist.keras" 

#clase que encapsula la lógica para cargar el modelo y realizar predicciones, 
# se instancia una sola vez al iniciar la API y se reutiliza para cada petición de predicción
class MNISTPredictor:
    """
    Clase responsable de cargar el modelo entrenado y realizar predicciones.

    Importante:
    Esta clase NO entrena el modelo.
    Solo carga el modelo exportado desde el notebook.
    """

    def __init__(self, model_path: str | None = None):
        """
        Inicializa el predictor.

        Args:
            model_path: Ruta del archivo del modelo exportado.
                        Si no se envía, se lee desde variable de entorno MODEL_PATH.
        """

        self.model_path = model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)
        self.model = self._load_model()
        # carga el modelo en memoria al iniciar la API para que las predicciones sean rápidas, 
        # no queremos cargar el modelo cada vez que llega una petición de predicción, 
        # eso sería muy ineficiente

    def _load_model(self) -> tf.keras.Model:
        """
        Carga el modelo Keras desde disco.

        Returns:
            Modelo Keras cargado.

        Raises:
            HTTPException: Si el archivo del modelo no existe o no puede cargarse.
        """

        model_file = Path(self.model_path)

        if not model_file.exists():
            raise RuntimeError(
                f"No se encontró el modelo en la ruta: {model_file.resolve()}"
            )

        try:
            model = tf.keras.models.load_model(model_file)
        except Exception as exc:
            raise RuntimeError(
                f"No fue posible cargar el modelo desde {model_file.resolve()}. Error: {exc}"
            ) from exc

        return model

    #valida que la imagen preprocesada no sea None y que tenga la forma correcta (1, 28, 28) 
    # antes de hacer la predicción,
    # si no es así, lanza una HTTPException con un error 400 indicando el problema con la 
    # imagen enviada para inferencia
    # devuelvwe un diccionario con la clase predicha, la confianza y las probabilidades para cada clase
    def predict(self, processed_image: np.ndarray) -> Tuple[int, float, Dict[str, float]]:
        """
        Realiza la predicción sobre una imagen ya preprocesada.

        Args:
            processed_image: Array NumPy con forma esperada por el modelo: (1, 28, 28).

        Returns:
            prediction:
                Clase predicha entre 0 y 9.

            confidence:
                Probabilidad de la clase predicha.

            probabilities:
                Probabilidad estimada para cada clase.
        """

        if processed_image is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="La imagen preprocesada no puede ser None."
            )

        if processed_image.shape != (1, 28, 28):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Formato inválido para inferencia. Se esperaba (1, 28, 28), se recibió {processed_image.shape}."
            )

        probabilities_array = self.model.predict(processed_image, verbose=0)[0]

        prediction = int(np.argmax(probabilities_array))
        confidence = float(probabilities_array[prediction])

        probabilities = {
            str(index): float(probability)
            for index, probability in enumerate(probabilities_array)
        }

        return prediction, confidence, probabilities