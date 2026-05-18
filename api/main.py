# conxlib: asynccontextmanager es un decorador que se utiliza para definir funciones 
# asíncronas que pueden ser usadas como context managers.
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse

from api.preprocessing import preprocess_base64_image
from api.predictor import MNISTPredictor
from api.schemas import HealthResponse, PredictionRequest, PredictionResponse

#resumen: Este es el módulo principal de la API, que define los endpoints y la lógica para 
# cargar el modelo y manejar las peticiones. Incluye:
#1. Lifespan: Función que se ejecuta al iniciar y cerrar la API, utilizada para cargar el 
# modelo una sola vez al arrancar la aplicación.
#2. Endpoints: - GET /: Endpoint raíz para verificar que la API está funcionando.
#             - GET /health: Endpoint de salud para verificar que la API está viva. 
#             - GET /model-info: Endpoint informativo sobre el modelo cargado.
#             - POST /predict: Endpoint principal de inferencia, que recibe una imagen en 
#               base64 y devuelve la predicción, confianza y probabilidades.
#             - GET /demo: Página HTML simple para probar la API dibujando o cargando imágenes.
#3. Manejo de errores: Se utilizan HTTPException para devolver respuestas con códigos de estado
# adecuados en caso de problemas como modelo no cargado, imagen inválida, etc.
#4. Carga del modelo: Se instancia un objeto MNISTPredictor al iniciar la API, que carga 
# el modelo desde disco y lo mantiene en memoria para responder rápidamente a las peticiones de predicción.
#5. Documentación automática: Al usar FastAPI y Pydantic, se genera automáticamente la documentación
# de la API en /docs, con los esquemas de entrada y salida definidos en api/schemas.py. 
# Esto facilita la prueba y el uso de la API por parte de otros desarrolladores o clientes.
#6. Demo interactiva: La página en /demo permite a los usuarios interactuar con la API de forma visual,
# dibujando dígitos o cargando imágenes, y viendo los resultados de las predicciones de manera inmediata, 
# lo que es útil para demostraciones o pruebas rápidas sin necesidad de usar herramientas 
# externas como Postman o curl.
# En resumen, este módulo es el corazón de la API, donde se define cómo se reciben las peticiones,
# se procesa la información, se realiza la inferencia y se devuelven las respuestas, 
# todo ello con un manejo adecuado de errores y una estructura clara para facilitar su 
# mantenimiento y extensión futura.

load_dotenv() #carga variables desde archivo .env, como MODEL_PATH para la ruta del modelo 
#exportado desde el notebook

predictor: MNISTPredictor | None = None #objeto que contiene el modelo cargado, 
#se inicializa en None y se asigna al cargar el modelo en el ciclo de vida de la aplicación,
# esto permite manejar el caso en que el modelo no se cargue correctamente 
# y evitar errores al intentar predecir sin un modelo disponible.


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Ciclo de vida de la aplicación.

    Esta función se ejecuta al iniciar y cerrar la API.

    La usamos para cargar el modelo una sola vez al arrancar la aplicación,
    evitando cargarlo en cada request.
    """

    global predictor

    try:
        predictor = MNISTPredictor()
        print("Modelo cargado correctamente.")
    except RuntimeError as exc:
        print(f"Error cargando el modelo: {exc}")
        predictor = None

    yield

    print("Cerrando aplicación.")


app = FastAPI(
    title="MNIST Digit Classifier API",
    description="API para clasificar imágenes manuscritas de dígitos del 0 al 9 usando un modelo entrenado con MNIST.",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    """
    Endpoint raíz de la API.

    Sirve para verificar rápidamente que el servicio está funcionando.
    """

    return {
        "message": "MNIST Digit Classifier API is running",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "demo": "/demo"
    }


@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Endpoint de salud.

    Verifica si la API está viva.
    """

    return {
        "status": "ok"
    }


@app.get("/model-info")
def model_info():
    """
    Endpoint informativo sobre el modelo cargado.
    ruta del modelo
    forma de entrada
    forma de salida
    framework usado

    Es útil para depuración y demo.
    """

    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo no está cargado."
        )

    return {
        "model_path": predictor.model_path,
        "input_shape": str(predictor.model.input_shape),
        "output_shape": str(predictor.model.output_shape),
        "task": "Clasificación de dígitos manuscritos 0-9",
        "framework": "TensorFlow/Keras"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_digit(request: PredictionRequest):
    """
    Endpoint principal de inferencia.

    Recibe:
        JSON con una imagen codificada en base64.

    Retorna:
        Dígito predicho, confianza y probabilidades por clase.

    Ejemplo de entrada:
        {
            "image_base64": "..."
        }

    Ejemplo de salida:
        {
            "prediction": 7,
            "confidence": 0.98,
            "probabilities": {
                "0": 0.01,
                "1": 0.00,
                ...
            }
        }
    """

    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo no está disponible. Verifica que el archivo exportado exista."
        )

    #convierte la imagen en array numpy listo para el modelo
    processed_image = preprocess_base64_image(request.image_base64)

    #hace la prediccion
    prediction, confidence, probabilities = predictor.predict(processed_image)

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": probabilities
    }

#endpoint que devuelve una página HTML simple para probar la API dibujando o cargando imágenes,
# esto es útil para demostraciones o pruebas rápidas sin necesidad de usar herramientas 
# externas como Postman o curl. La página permite dibujar un dígito con el mouse o 
# cargar una imagen desde el computador,
@app.get("/demo", response_class=HTMLResponse) 
def demo_page():
    """
    Página HTML simple para probar la API.

    Permite:
    - dibujar un dígito con el mouse
    - cargar una imagen desde el computador
    - enviar la imagen en base64 al endpoint /predict
    - visualizar la respuesta
    """

    html_content = """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
        <title>MNIST Digit Classifier Demo</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background: #f4f6f8;
                margin: 0;
                padding: 0;
                color: #1f2937;
            }

            .container {
                max-width: 900px;
                margin: 40px auto;
                background: white;
                padding: 32px;
                border-radius: 16px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.08);
            }

            h1 {
                margin-top: 0;
                color: #111827;
            }

            .description {
                color: #4b5563;
                line-height: 1.5;
            }

            .grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 24px;
                margin-top: 24px;
            }

            .card {
                border: 1px solid #e5e7eb;
                border-radius: 12px;
                padding: 20px;
                background: #fafafa;
            }

            canvas {
                background: black;
                border: 2px solid #111827;
                border-radius: 12px;
                cursor: crosshair;
                width: 280px;
                height: 280px;
                display: block;
                margin-bottom: 16px;
            }

            button {
                background: #2563eb;
                color: white;
                border: none;
                padding: 10px 16px;
                border-radius: 8px;
                cursor: pointer;
                font-weight: bold;
                margin-right: 8px;
                margin-top: 8px;
            }

            button.secondary {
                background: #6b7280;
            }

            button.danger {
                background: #dc2626;
            }

            input[type="file"] {
                margin-top: 12px;
                margin-bottom: 16px;
            }

            .result {
                margin-top: 24px;
                padding: 20px;
                background: #ecfdf5;
                border: 1px solid #10b981;
                border-radius: 12px;
                display: none;
            }

            .error {
                margin-top: 24px;
                padding: 20px;
                background: #fef2f2;
                border: 1px solid #ef4444;
                border-radius: 12px;
                color: #991b1b;
                display: none;
            }

            .prediction {
                font-size: 48px;
                font-weight: bold;
                color: #047857;
            }

            pre {
                background: #111827;
                color: #f9fafb;
                padding: 16px;
                border-radius: 8px;
                overflow-x: auto;
            }

            @media (max-width: 768px) {
                .grid {
                    grid-template-columns: 1fr;
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Clasificador de Dígitos Manuscritos MNIST</h1>
            <p class="description">
                Dibuja un dígito del 0 al 9 con el mouse o carga una imagen.
                La imagen se enviará en base64 al endpoint <strong>POST /predict</strong>.
            </p>

            <div class="grid">
                <div class="card">
                    <h2>Dibujar dígito</h2>
                    <canvas id="canvas" width="280" height="280"></canvas>
                    <button onclick="predictFromCanvas()">Predecir dibujo</button>
                    <button class="danger" onclick="clearCanvas()">Limpiar</button>
                </div>

                <div class="card">
                    <h2>Cargar imagen</h2>
                    <p class="description">
                        Puedes cargar una imagen PNG, JPG o JPEG con un dígito manuscrito.
                    </p>
                    <input type="file" id="fileInput" accept="image/png,image/jpeg,image/jpg" />
                    <br />
                    <button onclick="predictFromFile()">Predecir imagen cargada</button>
                </div>
            </div>

            <div id="result" class="result">
                <h2>Resultado</h2>
                <div>Predicción:</div>
                <div id="prediction" class="prediction"></div>
                <div id="confidence"></div>
                <h3>Respuesta completa</h3>
                <pre id="rawResponse"></pre>
            </div>

            <div id="error" class="error"></div>
        </div>

        <script>
            const canvas = document.getElementById("canvas");
            const ctx = canvas.getContext("2d");

            let drawing = false;

            function initializeCanvas() {
                ctx.fillStyle = "black";
                ctx.fillRect(0, 0, canvas.width, canvas.height);

                ctx.strokeStyle = "white";
                ctx.lineWidth = 22;
                ctx.lineCap = "round";
                ctx.lineJoin = "round";
            }

            function getMousePosition(event) {
                const rect = canvas.getBoundingClientRect();

                return {
                    x: (event.clientX - rect.left) * (canvas.width / rect.width),
                    y: (event.clientY - rect.top) * (canvas.height / rect.height)
                };
            }

            canvas.addEventListener("mousedown", function(event) {
                drawing = true;
                const position = getMousePosition(event);
                ctx.beginPath();
                ctx.moveTo(position.x, position.y);
            });

            canvas.addEventListener("mousemove", function(event) {
                if (!drawing) {
                    return;
                }

                const position = getMousePosition(event);
                ctx.lineTo(position.x, position.y);
                ctx.stroke();
            });

            canvas.addEventListener("mouseup", function() {
                drawing = false;
            });

            canvas.addEventListener("mouseleave", function() {
                drawing = false;
            });

            function clearCanvas() {
                initializeCanvas();
                hideMessages();
            }

            function hideMessages() {
                document.getElementById("result").style.display = "none";
                document.getElementById("error").style.display = "none";
            }

            function showError(message) {
                const errorDiv = document.getElementById("error");
                errorDiv.innerText = message;
                errorDiv.style.display = "block";
                document.getElementById("result").style.display = "none";
            }

            function showResult(data) {
                document.getElementById("prediction").innerText = data.prediction;
                document.getElementById("confidence").innerText =
                    "Confianza: " + (data.confidence * 100).toFixed(2) + "%";
                document.getElementById("rawResponse").innerText =
                    JSON.stringify(data, null, 2);

                document.getElementById("result").style.display = "block";
                document.getElementById("error").style.display = "none";
            }

            async function sendPredictionRequest(imageBase64) {
                hideMessages();

                try {
                    const response = await fetch("/predict", {
                        method: "POST",
                        headers: {
                            "Content-Type": "application/json"
                        },
                        body: JSON.stringify({
                            image_base64: imageBase64
                        })
                    });

                    const data = await response.json();

                    if (!response.ok) {
                        showError(data.detail || "Ocurrió un error al hacer la predicción.");
                        return;
                    }

                    showResult(data);
                } catch (error) {
                    showError("No fue posible conectar con la API: " + error.message);
                }
            }

            function predictFromCanvas() {
                const imageBase64 = canvas.toDataURL("image/png");
                sendPredictionRequest(imageBase64);
            }

            function predictFromFile() {
                const fileInput = document.getElementById("fileInput");
                const file = fileInput.files[0];

                if (!file) {
                    showError("Primero debes seleccionar una imagen.");
                    return;
                }

                const reader = new FileReader();

                reader.onload = function(event) {
                    const imageBase64 = event.target.result;
                    sendPredictionRequest(imageBase64);
                };

                reader.onerror = function() {
                    showError("No fue posible leer el archivo seleccionado.");
                };

                reader.readAsDataURL(file);
            }

            initializeCanvas();
        </script>
    </body>
    </html>
    """

    return HTMLResponse(content=html_content)
