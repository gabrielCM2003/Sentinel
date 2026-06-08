# SENTINEL — Sistema de Vigilancia con Dron y Visión por Computadora

Sistema en Python que conecta un dron DJI a una computadora a través de un teléfono
Android, ejecuta detección de objetos y personas en tiempo real con **YOLOv8**,
reconocimiento facial con **FaceNet + FAISS**, seguimiento con filtro de Kalman, y
ofrece control de vuelo asistido junto con un HUD táctico de telemetría. Incluye
reconocimiento de voz en español mediante **Vosk** y transmisión por una interfaz web.

> ⚠️ **Aviso de privacidad:** este proyecto realiza reconocimiento facial. La base de
> datos de rostros (`rostros_conocidos/`) **no** se incluye en el repositorio por
> tratarse de datos biométricos personales. Úsalo de forma responsable y respetando
> la legislación de protección de datos aplicable.

## Características

- Detección de personas y objetos en tiempo real con YOLOv8.
- Reconocimiento facial con FaceNet (InceptionResnetV1) e índice FAISS.
- Seguimiento de objetivos con filtro de Kalman e IoU.
- HUD táctico con telemetría renderizada mediante PIL.
- Reconocimiento de voz offline en español con Vosk.
- Transmisión de video por interfaz web (Flask + Waitress).
- Puente con el teléfono Android vía scrcpy y ADB.

## Requisitos

- Python 3.10 o superior
- macOS con Apple Silicon (los modelos `.mlpackage` usan Core ML)
- Un teléfono Android con depuración USB activada
- ADB (Android Debug Bridge) instalado
- Un dron DJI compatible

## Instalación

```bash
# 1. Clona el repositorio
git clone https://github.com/TU_USUARIO/sentinel.git
cd sentinel

# 2. (Recomendado) Crea un entorno virtual
python -m venv venv
source venv/bin/activate        # En Windows: venv\Scripts\activate

# 3. Instala las dependencias
pip install -r requirements.txt
```

## Modelos incluidos

| Modelo | Descripción |
|--------|-------------|
| `yolov8n-pose.mlpackage` | Detección de pose / esqueleto |
| `best.mlpackage`         | Modelo entrenado a medida |
| `model.mlpackage`        | Modelo de detección |
| `mejorar_video.mlpackage`| Mejora de imagen |
| `vosk-model-small-es-0.42/` | Modelo de reconocimiento de voz en español (Vosk) |

## Configuración de la base de datos facial

La carpeta `rostros_conocidos/` no viene incluida. Para usar el reconocimiento
facial debes crearla y generar tu propio índice FAISS con las personas que quieras
reconocer (solo con su consentimiento). El programa espera dentro de esa carpeta:

```
rostros_conocidos/
├── indice_faiss.bin     # índice FAISS de embeddings
└── nombres_bd.json      # mapeo de IDs a nombres
```

## Uso

```bash
python test.py
```

Asegúrate de tener el teléfono Android conectado por USB con depuración activada
antes de iniciar.

## Autor

Josué Gabriel Cortés Muñoz
