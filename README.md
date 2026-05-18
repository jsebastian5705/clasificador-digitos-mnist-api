.venv\Scripts\Activate.ps1
uvicorn api.main:app --reload

# Clasificador ML de digitos manuscritos con interacción via API

En este proyecto de ciencia de datos y machine learning se crea un modelo que clasifica imagenes de los digitos del 0 al 9 usando MNIST

### Objetivo:

Crear un pipeline que permita entrenar un modelo de clasificacion y utilizarlo via API con una app.

```text
Notebook ML
↓
Entrenamiento con MNIST
↓
Evaluación del modelo
↓
Exportación del modelo
↓
API en Python
↓
Recepción de imagen base64
↓
Predicción del dígito
```

### Principales componentes solicitados:

1. Notebook donde entrenaremos el modelo y lo exportaremos 
2. Api - generada e ibntegrada con fastapi
3. Modelo exportado en formatos solicitados
4. pruebas basicas
5. Documentacion de ejecución

### Estructura del proyecto


```text
clasificador_digitos_con_API/
│
├── notebooks/
├── models/
├── api/
├── tests/
├── data/
├── requirements.txt
├── sample_request.py
├── .gitignore
├── .env.example
└── README.md
```

###  Instalacion y activacion del entorno virtual
python -m venv .venv

windows - .venv\Scripts\Activate.ps1

pip install --upgrade pip

pip install -r requirements.txt


### Ejecutar la API

uvicorn api.main:app --reload

#### Documentacion integrada con aplicaciones fastapi:

http://127.0.0.1:8000/docs

### Cómo ejecutar el notebook - cómo exportar el modelo

Notebook de Machine Learning para entrenamiento, evaluación y exportación del modelo.
notebooks/01_train_mnist_model.ipynb

### Cómo levantar la API
desde la terminal en la base del proyecto /CLASIFICADOR_DIGITOS_CON_API
activar el entorno virtual .venv\Scripts\Activate.ps1
ejectutar desde la carpeta raiz: uvicorn api.main:app --reload
Ctrl + clic en http://127.0.0.1:8000 
![alt text](image.png)

endpoints de prueba
![alt text](image-1.png)

- /health
![alt text](image-2.png)

- /model-info
![alt text](image-3.png)

### ejemplo de consumo del endpoint
endpoints:
- /predict -> principal (se consume) aplica las trasformaciones, ejecuta el modelo y da el resultado
![alt text](image-4.png)

se puede consumir el edpoint de diferentes formas:
1. por medio del edpoint /docs
![alt text](image-5.png)

clic en /predict Predict Digit
dar clic en **Try it out**
![alt text](image-6.png)

cambiar el string por el codiogo en base 64 y dar clic en execute (tiene manejo de errores)
![alt text](image-7.png)

*Nota* en la carpeta data deje un ejemplo de un numero en base64 si se quiere utilizar data/test_digit.txt

se copia y se pega:
![alt text](image-8.png)

esto genera la predicción consumiendo el endpoint POST /predict:
![alt text](image-9.png)

2. se implemento un enpoint /demo para dibujar con el mouse el digito manuscrito y tambien para cargar imagenes
![alt text](image-10.png)

ingresar la imagen con mouse:
![alt text](image-11.png)

ingresar la imagen con extension tipo imagen - deje un .png en la ruta data para hacer prueba pero se puede utilizar cualquier imagen con digitos manuscritos: /data/test_digit.png
![alt text](image-13.png)
![alt text](image-12.png)

3. por medio de un request programe un script que utiliza la imagen de prueba para consumir el endpoint de prediccion - archivo sample_request.py - se ejecuta con la api corriendo y se abre otra consola con la salida:
![alt text](image-14.png)

casos de error manejados - imagen vacia, base64 invalido, base64 valido pero no imagen, modelo no disponible
main.py            → define los endpoints de la API
schemas.py         → define los esquemas de entrada y salida
preprocessing.py   → decodifica y preprocesa la imagen base64
predictor.py       → carga el modelo y realiza la predicción

#### pasos siguientes sugeridos

dockerrizacion con archivo .dockerignore
construir imagen docker
ejecutar el contenedor dcoker y la pai queda disponible en http://127.0.0.1:8000


Despplegue por ejemplo en AWS - AWS Fargate permite ejecutar contenedores con Amazon ECS sin administrar directamente servidores o clusters de EC2, lo que lo hace una alternativa conveniente para APIs dockerizadas.

la opcion mas simple es EC2
