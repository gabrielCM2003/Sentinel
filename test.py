# ==========================================
# 0. ESCUDO ANTI-COLAPSOS
# ==========================================
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import cv2
import numpy as np
import threading
import queue
import time
import math
import vosk
import sounddevice as sd
import json
import csv
import datetime
import subprocess
from collections import Counter, deque
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter

# PIL para tipografía profesional con antialiasing (DejaVu/Liberation Sans).
# OpenCV solo provee fuentes Hershey estilo años 90; PIL renderiza TrueType.
from PIL import Image, ImageDraw, ImageFont

import torch
from torchvision import transforms
from facenet_pytorch import MTCNN, InceptionResnetV1
import faiss
import coremltools as ct

import scrcpy
from adbutils import adb

from flask import Flask, Response, render_template_string
from waitress import serve

# ==========================================
# 1. CONSTANTES Y CONFIGURACIÓN MAESTRA
# ==========================================
TEL_ANCHO, TEL_ALTO = 2400, 1080
JOY_IZQ_X, JOY_IZQ_Y = 628, 808
JOY_DER_X, JOY_DER_Y = 1866, 831

PATH_MODELO_PERSONA  = '/Users/gabriel/Documents/ia_research/best.mlpackage'
PATH_MODELO_ROSTRO   = '/Users/gabriel/Documents/ia_research/model.mlpackage'
PATH_MODELO_POSE     = '/Users/gabriel/Documents/ia_research/yolov8n-pose.mlpackage'
PATH_CARPETA_ROSTROS = '/Users/gabriel/Documents/ia_research/rostros_conocidos'
PATH_MODELO_VOZ      = '/Users/gabriel/Documents/ia_research/vosk-model-small-es-0.42'
PATH_MODELO_MEJORA   = '/Users/gabriel/Documents/ia_research/mejorar_video.mlpackage'
# Nombre del log de telemetría (Ej. telemetria_20260426_143000.csv)
ARCHIVO_TELEMETRIA = f"telemetria_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

# ── RECORTE DE LA UI DEL TELÉFONO (scrcpy captura toda la pantalla) ──────────
# scrcpy muestra TODA la pantalla del Moto Edge 30, incluyendo la barra superior
# de la app DJI (banner de advertencia, batería, wifi, botones de grabación) y
# la barra inferior de telemetría (altitud, velocidad, hora). Esos elementos de
# UI estaban entrando al pipeline de visión: YOLO y detectar_obstaculo los
# trataban como parte de la escena, provocando falsos obstáculos.
#
# Recortamos esos márgenes ANTES de cualquier procesamiento. Los valores son
# FRACCIONES de la altura/anchura total y debes AJUSTARLOS a ojo según tu
# pantalla: sube RECORTE_UI_SUP hasta que desaparezca la barra superior, y
# RECORTE_UI_INF hasta que desaparezca la inferior. Pon 0.0 para no recortar.
# (Nota: recortar reduce el campo de visión útil del dron; es un compromiso.)
RECORTE_UI_ACTIVO = True
RECORTE_UI_SUP    = 0.11   # fracción de altura recortada ARRIBA (barra DJI)
RECORTE_UI_INF    = 0.10   # fracción de altura recortada ABAJO (telemetría DJI)
RECORTE_UI_IZQ    = 0.0    # fracción recortada a la IZQUIERDA (normalmente 0)
RECORTE_UI_DER    = 0.0    # fracción recortada a la DERECHA (normalmente 0)



ZONA_MUERTA_X        = 70
ZONA_MUERTA_Z        = 30
VELOCIDAD_MAXIMA     = 350
TIEMPO_SWIPE_MS      = 25

MAPA_ESCALA_PX_METRO      = 20.0
VEL_ROTACION_GRADOS_SEG   = 45.0
VEL_TRASLACION_METROS_SEG = 1.5
POTENCIA_SWIPE_NAV        = 200

TARGET_H_RATIO       = 0.70
TARGET_ROSTRO_RATIO  = 0.33
ZONA_MUERTA_Y        = 30
FPS_ALPHA            = 0.9
GESTO_DISPLAY_SEG    = 2.5

DASHBOARD_PORT = 8080

# ==========================================
# 2. ESTADO SEGURO DEL SISTEMA Y SEMÁFOROS
# ==========================================
evento_apagado       = threading.Event()
candado_datos        = threading.Lock()
candado_yolo_persona = threading.Lock()
candado_yolo_rostro  = threading.Lock()
candado_yolo_pose    = threading.Lock()
candado_facenet      = threading.Lock()
cola_audio           = queue.Queue()
cola_habla           = queue.Queue()
ultimo_aviso_hablado = {}

# ── IDENTIDAD DE PRODUCTO ───────────────────────────────────────────────────
# Nombre y versión visibles en el HUD. Centralizado aquí para cambiarlo en un
# solo sitio (y para que cada captura de pantalla lleve la marca).
PRODUCTO_NOMBRE  = "SENTINEL"
PRODUCTO_VERSION = "v1.0"
PRODUCTO_TAGLINE = "AUTONOMOUS TRACKING"

# Overlays técnicos sobre el video (cuadros YOLO + clase/confianza, keypoints).
# El HUD militar retro los muestra por defecto (vista de diagnóstico táctico).
# La tecla 'D' los oculta para una vista de video limpia. Cuando es True se
# ocultan; cuando es False (por defecto) se ven.
MODO_PRESENTACION = False

modo_seguimiento = False
cajas_ia         = []
cajas_pose       = []   # esqueleto SOLO del objetivo (alimenta gestos/acciones)
# Esqueletos de TODAS las personas en pantalla, sólo para visualización. Cada
# elemento es un array (17, 2) de keypoints COCO en coordenadas del frame. Lo
# rellena bucle_ia (motor de pose multi-persona) y lo lee el bucle de interfaz
# para dibujar el esqueleto minimalista de cada persona detectada.
cajas_pose_todas: list = []
nombre_objetivo  = "Cargando BD..."
# Lista de personas detectadas y (cuando se pudo) identificadas. La rellena
# bucle_ia tras cada pasada de YOLO+FaceNet rápido, la lee el HUD para dibujar
# un recuadro y etiqueta sobre el rostro de CADA persona en pantalla.
# Cada elemento: {"id", "bbox" (xywh), "nombre", "score", "rostro_bbox" (x1,y1,x2,y2) o None}
personas_identificadas: list[dict] = []

datos_vuelo  = {"detectado": False, "desp_x": 0, "desp_y": 0, "desp_z": 0,
                "target_bbox": (0, 0, 0, 0), "peligro_choque": False,
                "ultimo_gesto": "NADA", "tiempo_gesto": 0.0,
                "reid_score": 0.0, "reid_activo": False,
                "accion_actual": "DE_PIE", "confianza_accion": 0.0,
                "conf_deteccion": 0.0,          # confianza YOLO del bbox objetivo
                "dist_estimada_m": 0.0,          # distancia estimada al objetivo (m)
                "vel_target_x": 0.0,             # velocidad angular horizontal (px/frame)
                "vel_target_y": 0.0,             # velocidad vertical estimada
                "kpts_count": 0,                 # keypoints de pose detectados
                "frames_perdidos": 0,            # frames consecutivos sin detección
                "tiempo_tracking_inicio": 0.0,   # timestamp cuando se inició el track
                "conteo_objetos": {}}
estado_manual = {"activo": False, "centro_x": 0, "centro_y": 0,
                 "destino_x": 0, "destino_y": 0, "es_tap": False,
                 "click_seleccion": None}  # ← NUEVO: Almacena el (x,y) del click
nav_estado    = {"navegando": False, "pos_x": 300, "pos_y": 300,
                 "yaw": 0.0, "alerta_obstaculo": False}

# ── BÚSQUEDA POR BARRIDO 360° ────────────────────────────────────────────
# Cuando el operador selecciona un rostro de la GALERÍA (click en la tira de
# miniaturas del HUD), el dron entra en modo búsqueda: gira sobre su propio eje
# (yaw continuo) hasta completar 360°. En cada frame, bucle_ia identifica los
# rostros visibles; si alguno coincide con el objetivo de galería durante
# CONFIRMACIONES_REQ frames, se fija como objetivo de seguimiento y la búsqueda
# termina. Si completa el giro sin encontrarlo → vuelve a modo manual (decisión
# del operador). Si detecta obstáculo durante el giro → frena el barrido.
busqueda_estado = {
    "activa":            False,   # True mientras gira buscando
    "objetivo_nombre":   None,    # nombre (galería) que se está buscando, en MAYÚSCULAS
    "yaw_acumulado":     0.0,     # grados girados desde el inicio del barrido
    "t_ultimo_tick":     0.0,     # timestamp del último avance de yaw (para integrar grados)
    "confirmaciones":    0,       # frames consecutivos con match del objetivo
    "bbox_encontrado":   None,    # bbox xywh donde se confirmó al objetivo
    "t_inicio":          0.0,     # timestamp del inicio del barrido (para timeout global)
}
# Parámetros del barrido (ajustables)
BUSQUEDA_VEL_YAW_GRADOS_SEG = 40.0   # velocidad de rotación durante la búsqueda
BUSQUEDA_POTENCIA_YAW       = 120    # magnitud dx del joystick para girar (yaw)
BUSQUEDA_CONFIRMACIONES_REQ = 3      # frames con match antes de fijar (anti-falso-positivo)
BUSQUEDA_GRADOS_TOTAL       = 370.0  # un poco más de 360 para cubrir el punto de inicio
BUSQUEDA_TIMEOUT_SEG        = 25.0   # límite duro: aborta a manual aunque siga frenado por obstáculos

# Historial en RAM para las gráficas en tiempo real (80 frames de memoria)
historial_pid = {
    'x':    deque([0]*80, maxlen=80),
    'y':    deque([0]*80, maxlen=80),
    'z':    deque([0]*80, maxlen=80),
    'fps':  deque([0]*80, maxlen=80),
    'reid': deque([0.0]*80, maxlen=80),
    'conf': deque([0.0]*80, maxlen=80),
    'dist': deque([0.0]*80, maxlen=80),
}

tiempo_anterior_fps = time.time()
tiempo_arranque     = time.time()          # ← para calcular uptime del sistema
fps_suavizado       = 0
origen_drag         = (0, 0)
dim_actual_frame    = (800, 360)
vosk.SetLogLevel(-1)

indice_faiss = faiss.IndexFlatIP(512)
nombres_bd   = []

# Miniaturas de la galería para la tira clicable del HUD. Cada entrada:
# {"nombre": str, "thumb": np.ndarray BGR ~64x64}. La rellena cargar_galeria_miniaturas().
galeria_miniaturas: list[dict] = []
# Zonas clicables de la tira (las calcula el HUD al dibujar, las lee el mouse).
# Cada entrada: {"nombre": str, "x1","y1","x2","y2"} en coords del canvas nativo.
_zonas_galeria_click: list[dict] = []
# Zonas clicables en espacio de PANTALLA (opción A): los botones de nombre se
# dibujan sobre la imagen final con letterbox, en el negro. El mouse las lee
# ANTES de la conversión letterbox. Las rellena dibujar_overlays_pantalla().
_zonas_galeria_pantalla: list[dict] = []

# Buffer global para el stream MJPEG del dashboard
candado_frame_web = threading.Lock()
ultimo_frame_jpg  = None  # bytes JPEG del último frame renderizado
evento_nuevo_frame = threading.Event()
# Nº de clientes conectados al stream/telemetría web. Si es 0, el bucle de
# interfaz se salta la costosa codificación JPEG (no hay nadie mirando).
clientes_web = 0
candado_clientes_web = threading.Lock()

disp_pytorch = torch.device(
    'mps' if (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()) else 'cpu'
)

print("🧠 Iniciando Facenet...")
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(disp_pytorch)

print("💡 Cargando IA de Restauración Táctica (Zero-DCE++)...")
try:
    ia_luz = ct.models.MLModel(PATH_MODELO_MEJORA)
except Exception as e:
    print(f"⚠️ Error cargando Zero-DCE: {e}")
    ia_luz = None

# ==========================================
# CARGA DE MODELOS YOLO
# ==========================================
print("🧠 Cargando IAs de Visión Espacial (YOLO CoreML)...")
model_persona = YOLO(PATH_MODELO_PERSONA, task='detect')
model_rostro  = YOLO(PATH_MODELO_ROSTRO,  task='detect')
model_pose    = YOLO(PATH_MODELO_POSE,    task='pose')

print("📋 Clases modelo_persona:", model_persona.names)

CLASE_PERSONA_IDX = [
    k for k, v in model_persona.names.items()
    if any(p in v.lower() for p in ['person', 'persona', 'human', 'people'])
]
if not CLASE_PERSONA_IDX:
    print("⚠️  ADVERTENCIA: No se encontró clase 'person'.")
    CLASE_PERSONA_IDX = [0]


def calentar_modelos():
    print("⚙️ Calentando el Apple Neural Engine...")
    _ = model_persona(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
    _ = model_rostro(np.zeros((640, 640, 3), dtype=np.uint8),  verbose=False)
    _ = model_pose(np.zeros((640, 640, 3), dtype=np.uint8),    verbose=False)
    if ia_luz:
        tensor_in = (np.zeros((160, 160, 3)).transpose((2, 0, 1)) / 255.0).astype(np.float32)
        _ = ia_luz.predict({"imagen_entrada": np.expand_dims(tensor_in, axis=0)})
    with torch.no_grad():
        _ = resnet(torch.zeros((1, 3, 160, 160)).to(disp_pytorch))
    print("✅ Todos los motores CoreML están estables y listos.")


# ==========================================
# 3. HERRAMIENTAS DE PREPROCESADO  (ROBUSTAS PARA CÁMARAS DE BAJA CALIDAD)
# ==========================================
# Pool de objetos CLAHE precreados con distintos clipLimit; reutilizar evita
# reconstruir el objeto en cada frame (es caro). Se elige el más cercano al
# clip deseado en preprocesar_rostro / preprocesar_frame_yolo.
_clahe_suave  = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))   # alta calidad de entrada
_clahe_medio  = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))   # entrada normal (legacy)
_clahe_fuerte = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))   # entrada muy plana / baja luz

# OPT #2: caché de la evaluación de calidad del frame completo. La calidad de un
# stream (brillo, nitidez, reflejos) es estable entre frames consecutivos, así
# que reevaluamos sólo cada _CAL_REEVAL_CADA frames en preprocesar_frame_yolo.
_cal_cache = None
_cal_contador = 0
_CAL_REEVAL_CADA = 15   # reevaluar calidad ~1 vez por segundo a 15 fps de YOLO

# Umbrales para decidir adaptativamente qué hacer. Calibrados para webcams
# baratas y celulares con video remoto comprimido por scrcpy.
UMBRAL_NITIDEZ_BAJA      = 80.0    # varianza Laplaciano: <80 = imagen borrosa
UMBRAL_BRILLO_BAJO       = 70.0    # media canal V: <70 = escena oscura
UMBRAL_BRILLO_ALTO       = 185.0   # media canal V: >185 = sobreexpuesta
UMBRAL_CONTRASTE_BAJO    = 35.0    # desviación L*: <35 = imagen "plana"/gris
UMBRAL_REFLEJOS_PCT      = 0.015   # >1.5% de píxeles saturados → hay reflejos a tratar
UMBRAL_LADO_BAJA_RES     = 140     # si el lado más corto del crop es <140 px, super-res agresiva
UMBRAL_LADO_MUY_BAJA_RES = 70      # <70 px → reescalado en 2 pasos + detail enhance
TARGET_SR                = 224     # super-res genera a 224 px; alinear_rostro hace el downsample
                                   # final a 160 con INTER_AREA (más nítido que upsamplear directo a 160)

KERNEL_NITIDEZ = np.array([
    [ 0,  -0.5,  0],
    [-0.5,  3,  -0.5],
    [ 0,  -0.5,  0]
], dtype=np.float32)

LANDMARKS_REF_5PT = np.array([
    [55.0,  65.0], [105.0, 65.0], [80.0,  90.0],
    [60.0,  115.0], [100.0, 115.0],
], dtype=np.float32)


def alinear_rostro(imagen_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    try:
        pts_src = landmarks[:5].astype(np.float32)
        M, _ = cv2.estimateAffinePartial2D(pts_src, LANDMARKS_REF_5PT, method=cv2.LMEDS)
        if M is None: return None
        # LANCZOS4 preserva mejor el detalle al hacer warp en rostros pequeños
        # que INTER_LINEAR (importante cuando la fuente es de baja resolución).
        return cv2.warpAffine(imagen_bgr, M, (160, 160), flags=cv2.INTER_LANCZOS4)
    except Exception as e:
        print(f"⚠️ alinear_rostro falló: {e}")
        return None


def _evaluar_calidad_imagen(img_bgr: np.ndarray) -> dict:
    """
    Pasada única y barata sobre la imagen para decidir qué tratamientos aplicar.
    Devuelve métricas que las funciones de preprocesado consumen para
    activarse condicionalmente (en lugar de aplicar todo siempre, lo cual
    sería costoso y a veces contraproducente sobre imagen ya buena).
    """
    # Trabajamos sobre una versión reducida cuando la imagen es grande; las
    # métricas estadísticas (media, std, %saturación) son invariantes a escala
    # y la varianza Laplaciano es ~equivalente para detectar borrosidad.
    h, w = img_bgr.shape[:2]
    if max(h, w) > 320:
        escala = 320.0 / max(h, w)
        muestra = cv2.resize(img_bgr, (int(w * escala), int(h * escala)),
                             interpolation=cv2.INTER_AREA)
    else:
        muestra = img_bgr

    gris = cv2.cvtColor(muestra, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(muestra, cv2.COLOR_BGR2HSV)

    nitidez   = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    brillo    = float(hsv[:, :, 2].mean())
    contraste = float(gris.std())
    # Pixeles muy brillantes Y muy desaturados → reflejos especulares
    pct_reflejos = float(((hsv[:, :, 2] > 245) & (hsv[:, :, 1] < 35)).mean())
    lado_corto = min(h, w)

    return {
        "nitidez":      nitidez,
        "brillo":       brillo,
        "contraste":    contraste,
        "pct_reflejos": pct_reflejos,
        "lado_corto":   lado_corto,
        "borrosa":      nitidez < UMBRAL_NITIDEZ_BAJA,
        "oscura":       brillo  < UMBRAL_BRILLO_BAJO,
        "quemada":      brillo  > UMBRAL_BRILLO_ALTO,
        "plana":        contraste < UMBRAL_CONTRASTE_BAJO,
        "con_reflejos": pct_reflejos > UMBRAL_REFLEJOS_PCT,
        "baja_res":     lado_corto < UMBRAL_LADO_BAJA_RES,
    }


def suprimir_reflejos(img_bgr: np.ndarray, pct_reflejos: float = -1.0) -> np.ndarray:
    """
    Detecta reflejos especulares (zonas blancas saturadas, típicas en gafas,
    piel sudada, plástico) y las rellena con inpainting de vecinos. Se ejecuta
    sólo cuando hace falta para no destruir highlights legítimos (ojos, dientes).
    """
    # OPT #3: calculamos el HSV UNA sola vez y lo reutilizamos para el pct y la
    # máscara (antes se hacía cvtColor a HSV dos veces sobre la misma imagen).
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    if pct_reflejos < 0:
        pct_reflejos = float(((hsv[:, :, 2] > 245) & (hsv[:, :, 1] < 35)).mean())
    if pct_reflejos < UMBRAL_REFLEJOS_PCT:
        return img_bgr

    # Máscara binaria de zonas saturadas blancas (reusa el hsv ya calculado)
    mascara = ((hsv[:, :, 2] > 245) & (hsv[:, :, 1] < 35)).astype(np.uint8) * 255
    # Pequeña dilatación: el inpainting toma contexto del borde
    mascara = cv2.dilate(mascara, np.ones((3, 3), np.uint8), iterations=1)
    # TELEA es ~2x más rápido que NS y suficiente para parches pequeños
    try:
        return cv2.inpaint(img_bgr, mascara, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    except cv2.error:
        return img_bgr


def super_resolucion_agresiva(img_bgr: np.ndarray, target_lado: int = TARGET_SR) -> np.ndarray:
    """
    Upscaling AGRESIVO para rostros pequeños. Estrategia:
      - Si el factor de escala es ≥2.5x, hacemos el reescalado EN DOS PASOS
        (x2 con Lanczos4 → unsharp suave → x(resto) con Lanczos4). Esto reduce
        notablemente los artefactos de ringing que aparecen al hacer un salto
        grande de una sola vez, técnica clásica en super-resolución pre-neural.
      - Trabajamos a un target sobredimensionado (224 px por defecto). El
        downsample final a 160 px lo hace alinear_rostro con INTER_AREA, que
        promedia píxeles y produce un crop final más nítido y con menos ruido
        que generar directo a 160 px.
      - Unsharp masking en DOS escalas: una con sigma pequeña (recupera bordes
        finos: pestañas, líneas labio) y otra con sigma media (bordes
        estructurales: nariz, mandíbula). Suma de pesos calibrada para no
        sobre-realzar.
      - El unsharp se aplica sobre el canal Y de YCrCb, no en BGR. Así el
        realce no induce ringing de color (halos cian/magenta en bordes
        oscuros) que confundirían al embedding.
    """
    h, w = img_bgr.shape[:2]
    if min(h, w) >= target_lado:
        # Ya es suficientemente grande, sólo aplicamos micro-realce
        return _unsharp_luma_multiescala(img_bgr, fuerza_fina=0.6, fuerza_media=0.4)

    factor = target_lado / min(h, w)

    if factor >= 2.5:
        # Reescalado en dos pasos: primero x2, después el resto
        paso1 = (w * 2, h * 2)
        intermedia = cv2.resize(img_bgr, paso1, interpolation=cv2.INTER_LANCZOS4)
        # Realce suave en el intermedio para que el segundo paso tenga bordes nítidos que preservar
        intermedia = _unsharp_luma_multiescala(intermedia, fuerza_fina=0.7, fuerza_media=0.3)
        nuevo = (int(w * factor), int(h * factor))
        ampliada = cv2.resize(intermedia, nuevo, interpolation=cv2.INTER_LANCZOS4)
    else:
        # Factor moderado: un solo paso es suficiente y más rápido
        nuevo = (int(w * factor), int(h * factor))
        ampliada = cv2.resize(img_bgr, nuevo, interpolation=cv2.INTER_LANCZOS4)

    # Realce multi-escala final. Fuerza más agresiva si el factor fue grande
    # (más interpolación = más suavizado a compensar).
    f_fina  = 1.0 if factor >= 3.0 else 0.85
    f_media = 0.55 if factor >= 3.0 else 0.45
    resultado = _unsharp_luma_multiescala(ampliada, fuerza_fina=f_fina, fuerza_media=f_media)

    # Para crops EXTREMADAMENTE pequeños (<70 px), añadimos detailEnhance que
    # extrae micro-textura. Es más caro, por eso lo gatemos por tamaño.
    if min(h, w) < UMBRAL_LADO_MUY_BAJA_RES:
        try:
            resultado = cv2.detailEnhance(resultado, sigma_s=10, sigma_r=0.15)
        except cv2.error:
            pass

    return resultado


def _unsharp_luma_multiescala(img_bgr: np.ndarray,
                               fuerza_fina: float = 0.8,
                               fuerza_media: float = 0.4) -> np.ndarray:
    """
    Unsharp masking aplicado SÓLO al canal Y (luminancia) de YCrCb, en dos
    escalas. Trabajar en luma evita halos de color en bordes; el realce
    bi-escala recupera bordes finos y medios sin sobre-realzar uno solo.
    """
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)

    desenfoque_fino  = cv2.GaussianBlur(y, (0, 0), sigmaX=0.8)
    desenfoque_medio = cv2.GaussianBlur(y, (0, 0), sigmaX=2.2)

    detalle_fino  = y - desenfoque_fino
    detalle_medio = y - desenfoque_medio

    y_realzado = y + fuerza_fina * detalle_fino + fuerza_media * detalle_medio
    ycrcb[:, :, 0] = np.clip(y_realzado, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


# Alias de compatibilidad: cualquier llamada antigua sigue funcionando
super_resolucion_ligera = super_resolucion_agresiva


def _balance_blancos_gray_world(img_bgr: np.ndarray, fuerza: float = 0.6) -> np.ndarray:
    """
    Corrige tinte de color (común en webcams baratas con WB defectuoso) por
    el método 'gray-world': asume que la media de cada canal debería ser igual.
    'fuerza' modula entre original (0) y corrección completa (1).
    """
    img_f = img_bgr.astype(np.float32)
    medias = img_f.reshape(-1, 3).mean(axis=0) + 1e-6
    media_global = medias.mean()
    ganancias = media_global / medias
    # Atenuamos la corrección para no sobre-corregir escenas con color real dominante
    ganancias = 1.0 + fuerza * (ganancias - 1.0)
    corregida = img_f * ganancias
    return np.clip(corregida, 0, 255).astype(np.uint8)


def preprocesar_rostro(imagen_bgr: np.ndarray, tamano_salida: int | None = None) -> np.ndarray:
    """
    Pipeline ADAPTATIVO para crops de rostro antes de embedding FaceNet.
    Se evalúa la calidad de la imagen UNA vez y se aplican sólo los pasos
    necesarios. Orden: super-res → anti-reflejos → denoise → CLAHE → unsharp
    → downsample INTER_AREA al tamaño de salida.

    tamano_salida: si se pasa (típicamente 160 para FaceNet), el procesado se
    hace en alta resolución (224 px tras super-res) y el downsample final
    usa INTER_AREA, que promedia píxeles y actúa como anti-aliasing. Esto
    da un crop final MÁS NÍTIDO que generar directo al tamaño de salida.
    Si es None, no se redimensiona al final (mantiene resolución de trabajo).
    """
    if imagen_bgr is None or imagen_bgr.size == 0:
        return imagen_bgr

    cal = _evaluar_calidad_imagen(imagen_bgr)
    img = imagen_bgr

    # 1. Super-resolución AGRESIVA cuando viene muy pequeña. Generamos a 224 px
    # (sobredimensionado respecto al input final de 160) para que el downsample
    # posterior actúe como anti-aliasing y produzca un crop más limpio.
    if cal["baja_res"]:
        img = super_resolucion_agresiva(img, target_lado=TARGET_SR)

    # 2. Supresión de reflejos sólo si hay zonas saturadas significativas
    if cal["con_reflejos"]:
        img = suprimir_reflejos(img, pct_reflejos=cal["pct_reflejos"])

    # 3. Denoising condicional. fastNlMeansDenoisingColored preserva bordes
    # mucho mejor que un Gaussian blur. Sólo lo aplicamos si la imagen está
    # claramente borrosa O plana (probable ruido de sensor en baja luz).
    if cal["borrosa"] or (cal["plana"] and cal["oscura"]):
        # h=5 es muy conservador; preserva textura facial
        try:
            img = cv2.fastNlMeansDenoisingColored(img, None, h=5, hColor=5,
                                                  templateWindowSize=7,
                                                  searchWindowSize=15)
        except cv2.error:
            img = cv2.bilateralFilter(img, d=5, sigmaColor=35, sigmaSpace=35)

    # 4. Balance de blancos ligero si la escena es muy oscura (suele venir teñida)
    if cal["oscura"]:
        img = _balance_blancos_gray_world(img, fuerza=0.5)

    # 5. CLAHE adaptativo en canal L*. clipLimit más alto si la imagen está plana.
    if cal["plana"]:
        clahe_obj = _clahe_fuerte
    elif cal["oscura"] or cal["quemada"]:
        clahe_obj = _clahe_medio
    else:
        clahe_obj = _clahe_suave
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # 6. Unsharp masking adaptativo (más eficaz que filter2D con kernel fijo,
    # porque trabaja a la frecuencia espacial correcta para el tamaño del rostro).
    # Si la imagen entró borrosa, refuerza más; si entró nítida, refuerza poco.
    fuerza_sharp = 1.6 if cal["borrosa"] else 1.25
    desenfoque = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
    img = cv2.addWeighted(img, fuerza_sharp, desenfoque, 1.0 - fuerza_sharp, 0)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # 7. Downsample final al tamaño que pida el caller. INTER_AREA es la
    # interpolación correcta para REDUCIR resolución: promedia los píxeles
    # de la zona y produce un resultado más nítido y con menos aliasing que
    # INTER_LINEAR o INTER_CUBIC al achicar.
    if tamano_salida is not None and img.shape[:2] != (tamano_salida, tamano_salida):
        img = cv2.resize(img, (tamano_salida, tamano_salida), interpolation=cv2.INTER_AREA)

    return img


def recortar_ui_telefono(frame: np.ndarray) -> np.ndarray:
    """
    Recorta los márgenes de la imagen de scrcpy que corresponden a la UI de la
    app DJI (barras superior/inferior), dejando sólo el video real del dron.

    Se aplica UNA vez, al entrar el frame al pipeline, para que TODO lo que viene
    después (YOLO, detección de obstáculos, pose, identificación) opere sólo
    sobre la escena real y no sobre elementos de interfaz.

    Devuelve el frame recortado. Si el recorte está desactivado o dejaría una
    imagen vacía, devuelve el frame original.
    """
    if not RECORTE_UI_ACTIVO or frame is None or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    y1 = int(h * RECORTE_UI_SUP)
    y2 = int(h * (1.0 - RECORTE_UI_INF))
    x1 = int(w * RECORTE_UI_IZQ)
    x2 = int(w * (1.0 - RECORTE_UI_DER))
    # Salvaguarda: si los márgenes dejan una región inválida, no recortar
    if y2 - y1 < 32 or x2 - x1 < 32:
        return frame
    return frame[y1:y2, x1:x2]


def preprocesar_frame_yolo(frame: np.ndarray) -> np.ndarray:
    """
    Pipeline para frame COMPLETO antes de pasar a YOLO de detección.
    Más conservador que preprocesar_rostro porque corre cada frame y no
    queremos colapsar el FPS. Sólo activa pasos caros si la calidad lo exige.

    OPT #2: la evaluación de calidad (cvtColor a GRAY+HSV + Laplaciano) NO cambia
    frame a frame en un stream estable, así que la recalculamos sólo cada
    _CAL_REEVAL_CADA llamadas y reutilizamos el resultado cacheado en el resto.
    Esto ahorra dos conversiones de color y una varianza por frame.
    """
    global _cal_cache, _cal_contador
    if frame is None or frame.size == 0:
        return frame

    if _cal_cache is None or (_cal_contador % _CAL_REEVAL_CADA == 0):
        _cal_cache = _evaluar_calidad_imagen(frame)
    _cal_contador += 1
    cal = _cal_cache
    img = frame

    # Reflejos en el frame completo (ej. ventanas, focos sobre objetivo) — solo si
    # son notorios; en frame entero el inpainting es más caro pero sigue siendo viable.
    if cal["pct_reflejos"] > UMBRAL_REFLEJOS_PCT * 1.5:
        img = suprimir_reflejos(img, pct_reflejos=cal["pct_reflejos"])

    # Denoising rápido: bilateral en frame completo (NlMeans sería demasiado lento aquí).
    # Lo aplicamos solo si está borrosa o plana+oscura — caso típico de webcam mala.
    if cal["borrosa"] or (cal["plana"] and cal["oscura"]):
        img = cv2.bilateralFilter(img, d=5, sigmaColor=40, sigmaSpace=40)

    # CLAHE sólo cuando ayuda: imagen plana o muy oscura.
    if cal["plana"] or cal["oscura"]:
        clahe_obj = _clahe_fuerte if cal["plana"] else _clahe_medio
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Nitidez: unsharp ligero (más natural que el kernel-3-cruz original).
    # Si la imagen ya está nítida, no tocamos para no inducir artefactos.
    if cal["borrosa"] or cal["plana"]:
        desenfoque = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0)
        img = cv2.addWeighted(img, 1.35, desenfoque, -0.35, 0)

    return np.clip(img, 0, 255).astype(np.uint8)

def aumentar_imagen(img: np.ndarray):
    yield img
    yield cv2.flip(img, 1)
    h, w = img.shape[:2]
    for angulo in [-8, 8]:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1.0)
        yield cv2.warpAffine(img, M, (w, h))
    for factor in [0.80, 1.20]:
        yield np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

def recortar_con_margen(frame: np.ndarray, cx: float, cy: float, w: float, h: float,
                         margen_rel_x: float = 0.25, margen_rel_y: float = 0.25
                         ) -> tuple[np.ndarray, int, int]:
    alto_f, ancho_f = frame.shape[:2]
    mx = int(w * margen_rel_x)
    my = int(h * margen_rel_y)
    x1 = max(0, int(cx - w / 2) - mx)
    y1 = max(0, int(cy - h / 2) - my)
    x2 = min(ancho_f, int(cx + w / 2) + mx)
    y2 = min(alto_f,  int(cy + h / 2) + my)
    return frame[y1:y2, x1:x2], x1, y1


# ==========================================
# 4. CONTROLADORES MATEMÁTICOS
# ==========================================
class ControladorPID:
    def __init__(self, kp, ki, kd, limite, alpha_deriv=0.3):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.limite = limite
        self.alpha = alpha_deriv
        self.integral = 0
        self.error_previo = 0
        self.derivada_filtrada = 0
        self.tiempo_previo = time.time()

    def resetear(self):
        self.integral = 0
        self.error_previo = 0
        self.derivada_filtrada = 0

    def calcular(self, error):
        ahora = time.time()
        dt = max(ahora - self.tiempo_previo, 0.01)
        self.tiempo_previo = ahora

        derivada_raw = (error - self.error_previo) / dt
        self.derivada_filtrada = self.alpha * derivada_raw + (1.0 - self.alpha) * self.derivada_filtrada
        self.error_previo = error

        # FIX error 5: calcular lim_i antes de acumular el integral.
        # Si ki > 0 el límite es limite/ki (coherente con la salida máxima).
        # Si ki == 0 no tiene sentido acumular integral: se fuerza a cero y se
        # evita que crezca hasta 1e9 sin ningún efecto en la salida.
        salida_prov = self.kp * error + self.ki * self.integral + self.kd * self.derivada_filtrada
        if abs(salida_prov) < self.limite:
            if self.ki != 0:
                self.integral += error * dt
                lim_i = self.limite / abs(self.ki)
                self.integral = max(-lim_i, min(lim_i, self.integral))
            else:
                self.integral = 0.0  # ki=0 → el integral es irrelevante; mantenerlo en 0

        salida = self.kp * error + self.ki * self.integral + self.kd * self.derivada_filtrada
        return int(max(-self.limite, min(self.limite, salida)))


# ==========================================
# 5. TRACKER IoU ENTRE FRAMES
# ==========================================
class TrackerIoU:
    UMBRAL_IOU    = 0.30
    FRAMES_SKIP   = 2
    GRACIA_FRAMES = 5

    def __init__(self):
        self.kf                = self._crear_kf()
        self.caja_previa       = None
        self.frames_sin_det    = 0
        self.contador_frame    = 0
        self.kf_init           = False
        self.frames_desde_init = 0

    def _crear_kf(self) -> KalmanFilter:
        kf = KalmanFilter(dim_x=8, dim_z=4)
        kf.F = np.eye(8)
        for i in range(4): kf.F[i, i + 4] = 1.0
        kf.H = np.eye(4, 8)
        kf.R *= 5.0
        kf.Q[4:, 4:] *= 0.5
        kf.P[4:, 4:] *= 100.0
        return kf

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
        ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2
        bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
        bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / max(union, 1e-6)

    def tick(self):
        self.contador_frame += 1

    def necesita_yolo(self) -> bool:
        if self.caja_previa is None or self.frames_sin_det > 5: return True
        skip_dinamico = max(1, self.FRAMES_SKIP - self.frames_sin_det // 3)
        return self.contador_frame % skip_dinamico == 0

    def actualizar_con_deteccion(self, caja_xywh: tuple) -> tuple:
        if not self.kf_init:
            self.kf.x = np.array([*caja_xywh, 0., 0., 0., 0.]).reshape(8, 1)
            self.kf_init           = True
            self.frames_desde_init = 0
        else:
            self.kf.predict()
            pred = tuple(float(v) for v in self.kf.x[:4].flatten())
            if (self.frames_desde_init > self.GRACIA_FRAMES and self._iou(pred, caja_xywh) < self.UMBRAL_IOU):
                self.frames_sin_det += 1
                self.caja_previa = pred
                return pred
            self.kf.update(np.array(caja_xywh).reshape(4, 1))

        self.frames_desde_init += 1
        self.caja_previa    = tuple(float(v) for v in self.kf.x[:4].flatten())
        self.frames_sin_det = 0
        return self.caja_previa

    def predecir(self) -> tuple | None:
        if not self.kf_init: return None
        self.frames_sin_det += 1
        if self.frames_sin_det > 15:
            self.kf_init     = False
            self.caja_previa = None
            return None
        self.kf.predict()
        self.caja_previa = tuple(float(v) for v in self.kf.x[:4].flatten())
        return self.caja_previa

    def resetear(self):
        self.kf_init           = False
        self.caja_previa       = None
        self.frames_sin_det    = 0
        self.frames_desde_init = 0


# ==========================================
# 5b. MEJORA 1: RE-IDENTIFICADOR VISUAL
# ==========================================
class ReIdentificadorVisual:
    """
    Mantiene una firma visual del objetivo (histograma de color de la ropa
    en espacio HSV + proporción corporal h/w).

    Flujo de uso:
      · registrar_objetivo(frame, bbox_xywh)  →  llámalo cuando el tracking es estable.
      · comparar(frame, bbox_xywh) → float    →  0-1; mayor = más parecido al objetivo.
      · seleccionar_mejor(frame, candidatos)  →  devuelve (índice, score) del mejor candidato.

    El histograma se calcula solo sobre el TORSO (descarta el 25% superior que corresponde
    a la cabeza), lo que lo hace robusto a cambios de iluminación en el rostro y más
    discriminativo para distinguir prendas de ropa.
    """
    BINS_HUE         = 18    # 10° por bin, cubre todo el espectro de color
    BINS_SAT         = 8
    UMBRAL_ACEPTAR   = 0.52  # score mínimo para re-identificar
    FRAMES_ACTUALIZ  = 20    # cada cuántos frames estables se refresca la firma
    PESO_COLOR       = 0.72
    PESO_PROPORCION  = 0.28

    def __init__(self):
        self.histograma_ref : np.ndarray | None = None
        self.proporcion_ref : float | None      = None
        self.activo                             = False
        self._frames_confirmados                = 0
        self._candado                           = threading.Lock()

    # FIX 4: propiedad pública thread-safe para leer _frames_confirmados
    # desde otros hilos sin acceder directamente al atributo protegido.
    @property
    def frames_confirmados(self) -> int:
        with self._candado:
            return self._frames_confirmados

    # ------------------------------------------------------------------
    def _extraer_firma(self, frame: np.ndarray,
                       bbox_xywh: tuple) -> tuple[np.ndarray, float] | None:
        cx, cy, w, h = bbox_xywh
        if w < 25 or h < 40:
            return None

        alto_f, ancho_f = frame.shape[:2]
        # Región: desde el 25% superior de la bbox (hombros) hasta la mitad inferior
        x1 = max(0, int(cx - w * 0.5))
        x2 = min(ancho_f, int(cx + w * 0.5))
        y1 = max(0, int(cy - h * 0.10))   # hombros
        y2 = min(alto_f, int(cy + h * 0.50))  # cintura

        if (x2 - x1) < 12 or (y2 - y1) < 12:
            return None

        torso = frame[y1:y2, x1:x2]
        hsv   = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)

        hist = cv2.calcHist(
            [hsv], [0, 1], None,
            [self.BINS_HUE, self.BINS_SAT],
            [0, 180, 0, 256]
        ).flatten().astype(np.float32)
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)

        proporcion = h / max(w, 1.0)
        return hist, proporcion

    # ------------------------------------------------------------------
    def registrar_objetivo(self, frame: np.ndarray, bbox_xywh: tuple) -> bool:
        """
        Actualiza la firma de referencia.
        Devuelve True si se registró correctamente.
        """
        resultado = self._extraer_firma(frame, bbox_xywh)
        if resultado is None:
            return False
        hist, prop = resultado
        with self._candado:
            if self.histograma_ref is None:
                self.histograma_ref = hist
                self.proporcion_ref = prop
            else:
                # Promedio exponencial para suavizar cambios graduales de ropa/luz
                alpha = 0.15
                self.histograma_ref = (1 - alpha) * self.histograma_ref + alpha * hist
                cv2.normalize(self.histograma_ref, self.histograma_ref,
                              alpha=1.0, norm_type=cv2.NORM_L1)
                self.proporcion_ref = (1 - alpha) * self.proporcion_ref + alpha * prop
            self.activo = True
        return True

    # ------------------------------------------------------------------
    def comparar(self, frame: np.ndarray, bbox_xywh: tuple,
                 _hist_ref=None, _prop_ref=None) -> float:
        """Retorna score 0-1 (1 = idéntico al objetivo guardado).

        Si se pasan _hist_ref y _prop_ref (ya copiados bajo lock por el llamador)
        se omite la adquisición interna del lock — usado por seleccionar_mejor.
        """
        if _hist_ref is None:
            # Uso normal: adquirir lock y copiar la referencia
            with self._candado:
                if not self.activo or self.histograma_ref is None:
                    return 0.0
                hist_ref = self.histograma_ref.copy()
                prop_ref = self.proporcion_ref
        else:
            hist_ref = _hist_ref
            prop_ref = _prop_ref

        resultado = self._extraer_firma(frame, bbox_xywh)
        if resultado is None:
            return 0.0
        hist_cand, prop_cand = resultado

        score_color = 1.0 - float(cv2.compareHist(hist_ref, hist_cand, cv2.HISTCMP_BHATTACHARYYA))
        score_color = max(0.0, score_color)

        diff_prop   = abs(prop_cand - prop_ref) / max(prop_ref, 0.1)
        score_prop  = max(0.0, 1.0 - diff_prop * 2.0)

        return self.PESO_COLOR * score_color + self.PESO_PROPORCION * score_prop

    # ------------------------------------------------------------------
    def seleccionar_mejor(self, frame: np.ndarray,
                          candidatos_xywh: list[tuple]) -> tuple[int, float]:
        """
        Dado un conjunto de bbox candidatas, devuelve (índice, score)
        del candidato con mayor similitud al objetivo registrado.
        Si ninguno supera UMBRAL_ACEPTAR se devuelve (-1, 0.0).

        FIX error 10: el lock se adquiere UNA sola vez para copiar la referencia;
        los N scores se calculan fuera del lock sin overhead de N adquisiciones.
        """
        # Copiar referencia bajo lock una única vez
        with self._candado:
            if not self.activo or self.histograma_ref is None:
                return -1, 0.0
            hist_ref = self.histograma_ref.copy()
            prop_ref = self.proporcion_ref

        mejor_idx   = -1
        mejor_score = 0.0
        for i, bbox in enumerate(candidatos_xywh):
            score = self.comparar(frame, bbox, _hist_ref=hist_ref, _prop_ref=prop_ref)
            if score > mejor_score:
                mejor_score = score
                mejor_idx   = i

        if mejor_score < self.UMBRAL_ACEPTAR:
            return -1, mejor_score
        return mejor_idx, mejor_score

    # ------------------------------------------------------------------
    def tick_confirmado(self, frame: np.ndarray, bbox_xywh: tuple):
        """
        Llamar cuando el tracker confirma el objetivo (frames_sin_det == 0).
        Actualiza la firma periódicamente.
        """
        with self._candado:
            self._frames_confirmados += 1
            debe_actualizar = self._frames_confirmados % self.FRAMES_ACTUALIZ == 0
        if debe_actualizar:
            self.registrar_objetivo(frame, bbox_xywh)

    # ------------------------------------------------------------------
    def resetear(self):
        with self._candado:
            self.histograma_ref     = None
            self.proporcion_ref     = None
            self.activo             = False
            self._frames_confirmados = 0


# ==========================================
# 6. IDENTIFICADOR ROBUSTO
# ==========================================
class IdentificadorRobusto:
    def __init__(self, resnet, indice_faiss, nombres_bd, dispositivo,
                 buffer_size=8, umbral_similitud=0.68, umbral_nitidez=45.0):
        self.resnet         = resnet
        self.indice_faiss   = indice_faiss
        self.nombres_bd     = nombres_bd
        self.dispositivo    = dispositivo
        self.buffer_emb     = deque(maxlen=buffer_size)
        self.umbral_sim     = umbral_similitud
        self.umbral_nit     = umbral_nitidez
        self.transform_std  = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize((160, 160)),
            transforms.ToTensor(), transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        self.mtcnn_live = MTCNN(keep_all=False, device=torch.device('cpu'), select_largest=True,
                        post_process=False, margin=15)

    def resetear(self):
        self.buffer_emb.clear()

    def identificar(self, recorte_bgr: np.ndarray, ia_luz=None) -> str:
        if recorte_bgr is None or recorte_bgr.size == 0: return "VACÍO"

        # Gate de nitidez relajado: ahora preprocesar_rostro puede recuperar
        # imágenes ligeramente borrosas (denoise + unsharp adaptativo), por lo
        # que sólo descartamos cuando hay borrosidad EXTREMA (motion blur real).
        # Si la varianza Laplaciano cae por debajo de la mitad del umbral
        # configurado, asumimos que ni el preprocesado podrá recuperarla.
        nitidez = cv2.Laplacian(cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if nitidez < self.umbral_nit * 0.5:
            return self._consultar_buffer() or "MOVIMIENTO"

        img_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
        try:
            cajas, probs, landmarks = self.mtcnn_live.detect(img_rgb, landmarks=True)
        except Exception as e:
            print(f"⚠️ MTCNN falló: {e}")
            cajas, probs, landmarks = None, None, None  # FIX: probs también debe resetearse

        if cajas is not None and probs is not None and len(cajas) > 0 and landmarks is not None:  # FIX: probs también debe chequearse
            mejor_idx = int(np.argmax(probs))
            b  = cajas[mejor_idx].astype(int)
            lm = landmarks[mejor_idx]
            recorte_fino, x1, y1 = recortar_con_margen(
                recorte_bgr,
                cx=(b[0] + b[2]) / 2, cy=(b[1] + b[3]) / 2,
                w=b[2] - b[0],        h=b[3] - b[1],
                margen_rel_x=0.2,     margen_rel_y=0.2
            )
            if recorte_fino.size == 0: recorte_fino = recorte_bgr
            lm_adj = lm - np.array([x1, y1], dtype=np.float32)

            # MEJORA AGRESIVA: si el recorte del rostro es pequeño, hacemos
            # super-res ANTES de la alineación. Así warpAffine trabaja sobre
            # imagen de mayor resolución y los landmarks (que están en
            # coordenadas del recorte original) se escalan junto con ella.
            # Esto evita que la alineación amplifique aliasing en rostros
            # lejanos o de cámaras de baja resolución.
            h_rec, w_rec = recorte_fino.shape[:2]
            if min(h_rec, w_rec) < UMBRAL_LADO_BAJA_RES:
                factor_pre = TARGET_SR / min(h_rec, w_rec)
                recorte_fino = super_resolucion_agresiva(recorte_fino, target_lado=TARGET_SR)
                lm_adj = lm_adj * factor_pre  # escalar landmarks junto con la imagen

            alineado = alinear_rostro(recorte_fino, lm_adj)
            if alineado is None: alineado = cv2.resize(recorte_fino, (160, 160), interpolation=cv2.INTER_AREA)
        else:
            alineado = recorte_bgr  # dejar resolución original; preprocesar_rostro decide

        # preprocesar_rostro ahora hace el downsample final a 160 con INTER_AREA
        # (más nítido que un INTER_LINEAR externo). Trabaja sobre la mejor
        # resolución disponible y produce el crop óptimo para FaceNet.
        alineado = preprocesar_rostro(alineado, tamano_salida=160)
        tensor_rostro = self._tensor_desde_imagen(alineado, ia_luz)

        with torch.no_grad():
            emb = self.resnet(tensor_rostro).cpu().numpy()[0].astype('float32')
            emb /= (np.linalg.norm(emb) + 1e-8)

        self.buffer_emb.append(emb)
        return self._consultar_buffer()

    def _consultar_buffer(self) -> str:
        if not self.buffer_emb: return "BUSCANDO"
        if self.indice_faiss.ntotal == 0: return "BD VACÍA"

        emb_prom = np.mean(np.array(self.buffer_emb), axis=0).astype('float32')
        emb_prom /= (np.linalg.norm(emb_prom) + 1e-8)

        k = min(3, self.indice_faiss.ntotal)  # FIX: evitar k > ntotal en FAISS
        distancias, indices = self.indice_faiss.search(emb_prom.reshape(1, -1), k=k)
        votos: dict = {}
        votos_conteo: dict = {}  # FIX #4: contar cuántos vecinos votaron por cada nombre
        for dist, idx in zip(distancias[0], indices[0]):
            if dist > 0.55 and 0 <= idx < len(self.nombres_bd):  # FIX: idx puede ser -1 (FAISS padding)
                nombre = self.nombres_bd[idx]
                votos[nombre]        = votos.get(nombre, 0.0) + float(dist)
                votos_conteo[nombre] = votos_conteo.get(nombre, 0) + 1

        if not votos: return "DESCONOCIDO"
        ganador = max(votos, key=votos.get)
        # FIX #4: dividir entre el número de vecinos que votaron por el ganador
        # (no entre len(votos) que es la cantidad de nombres únicos, lo cual
        # hacía la comparación incoherente con umbral_sim).
        score_medio = votos[ganador] / votos_conteo[ganador]
        if score_medio >= self.umbral_sim * 0.8: return ganador
        return "DESCONOCIDO"

    def _tensor_desde_imagen(self, imagen_bgr: np.ndarray, ia_luz) -> torch.Tensor:
        if ia_luz is not None:
            try:
                t_in = (cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1) / 255.0).astype(np.float32)
                salida = list(ia_luz.predict({"imagen_entrada": np.expand_dims(t_in, 0)}).values())[0]
                if salida.ndim == 4: salida = salida[0]
                if salida.shape[0] != 3: salida = salida.transpose(2, 0, 1)
                if salida.shape[1:] != (160, 160):
                    salida = cv2.resize(salida.transpose(1, 2, 0), (160, 160)).transpose(2, 0, 1)
                t = torch.from_numpy(salida.astype(np.float32)).unsqueeze(0).to(self.dispositivo)
                return (t - 0.5) / 0.5
            except Exception as e:
                print(f"⚠️ ia_luz falló, usando transform estándar: {e}")
        return self.transform_std(cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.dispositivo)


class IdentificadorRapido:
    """
    Variante 'single-shot' del IdentificadorRobusto, optimizada para identificar
    MUCHOS rostros distintos en un mismo frame (uno por persona detectada).

    Diferencias clave vs IdentificadorRobusto:
      • SIN buffer de embeddings: cada llamada es independiente. El buffer del
        identificador robusto mezclaría embeddings de distintas personas y
        envenenaría el voto FAISS.
      • Una sola consulta a FAISS por rostro (no es necesario el voto por
        ventana temporal — el etiquetado en HUD se refresca cada ~10 frames
        de todos modos).
      • Reutiliza el mismo MTCNN y la misma resnet que el robusto: no
        duplicamos modelos en memoria.
      • Reutiliza el mismo PIPELINE de preprocesado (super-res agresiva,
        anti-reflejos, CLAHE adaptativo). Esto garantiza simetría con los
        embeddings de la BD (que también fueron construidos con ese pipeline).
    """
    UMBRAL_SIM = 0.55  # similitud coseno mínima para aceptar match (más estricto que robusto)

    def __init__(self, resnet, indice_faiss, nombres_bd, dispositivo, mtcnn_compartido=None):
        self.resnet       = resnet
        self.indice_faiss = indice_faiss
        self.nombres_bd   = nombres_bd
        self.dispositivo  = dispositivo
        # Si el caller nos pasa un MTCNN ya creado, lo reutilizamos. Evita
        # cargar dos veces el grafo en memoria.
        self.mtcnn = mtcnn_compartido or MTCNN(
            keep_all=False, device=torch.device('cpu'),
            select_largest=True, post_process=False, margin=15
        )

    def identificar_una_vez(self, recorte_bgr: np.ndarray) -> tuple[str, float]:
        """
        Devuelve (nombre, score). Si no hay match en BD → ("DESCONOCIDO", score).
        Si la imagen no sirve (vacía, muy borrosa, sin rostro) → ("DESCONOCIDO", 0.0).
        Nunca devuelve cadenas intermedias como "BUSCANDO" o "MOVIMIENTO" porque
        el HUD necesita una etiqueta estable para cada persona en el frame.
        """
        if recorte_bgr is None or recorte_bgr.size == 0:
            return "DESCONOCIDO", 0.0
        if self.indice_faiss.ntotal == 0:
            return "DESCONOCIDO", 0.0

        # Detectar rostro dentro del recorte del torso/persona
        img_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
        try:
            cajas, probs, landmarks = self.mtcnn.detect(img_rgb, landmarks=True)
        except Exception:
            return "DESCONOCIDO", 0.0

        if cajas is None or probs is None or len(cajas) == 0 or landmarks is None:
            return "DESCONOCIDO", 0.0

        mejor_idx = int(np.argmax(probs))
        b  = cajas[mejor_idx].astype(int)
        lm = landmarks[mejor_idx]
        recorte_fino, x1, y1 = recortar_con_margen(
            recorte_bgr,
            cx=(b[0] + b[2]) / 2, cy=(b[1] + b[3]) / 2,
            w=b[2] - b[0],        h=b[3] - b[1],
            margen_rel_x=0.2,     margen_rel_y=0.2,
        )
        if recorte_fino.size == 0:
            return "DESCONOCIDO", 0.0

        lm_adj = lm - np.array([x1, y1], dtype=np.float32)
        # Mismo flujo agresivo que en IdentificadorRobusto.identificar()
        h_rec, w_rec = recorte_fino.shape[:2]
        if min(h_rec, w_rec) < UMBRAL_LADO_BAJA_RES:
            factor_pre = TARGET_SR / min(h_rec, w_rec)
            recorte_fino = super_resolucion_agresiva(recorte_fino, target_lado=TARGET_SR)
            lm_adj = lm_adj * factor_pre

        alineado = alinear_rostro(recorte_fino, lm_adj)
        if alineado is None:
            alineado = cv2.resize(recorte_fino, (160, 160), interpolation=cv2.INTER_AREA)
        alineado = preprocesar_rostro(alineado, tamano_salida=160)

        # Embedding y consulta FAISS
        try:
            t = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ])(cv2.cvtColor(alineado, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.dispositivo)
            with torch.no_grad():
                emb = self.resnet(t).cpu().numpy()[0].astype('float32')
            emb /= (np.linalg.norm(emb) + 1e-8)
        except Exception:
            return "DESCONOCIDO", 0.0

        k = min(3, self.indice_faiss.ntotal)
        distancias, indices = self.indice_faiss.search(emb.reshape(1, -1), k=k)

        # Voto por proximidad sobre k vecinos. Esto reduce falsos positivos
        # cuando una persona desconocida tiene embedding cercano por azar a
        # un único vector de la BD.
        votos: dict = {}
        votos_n: dict = {}
        for dist, idx in zip(distancias[0], indices[0]):
            if dist > self.UMBRAL_SIM and 0 <= idx < len(self.nombres_bd):
                nombre = self.nombres_bd[idx]
                votos[nombre]   = votos.get(nombre, 0.0) + float(dist)
                votos_n[nombre] = votos_n.get(nombre, 0) + 1

        if not votos:
            return "DESCONOCIDO", float(distancias[0][0]) if distancias.size else 0.0

        ganador = max(votos, key=votos.get)
        score_medio = votos[ganador] / votos_n[ganador]
        return ganador, score_medio


class RegistroPersonas:
    """
    Tracker multi-objeto LIGERO para asociar detecciones de YOLO frame a frame
    y cachear el nombre identificado por persona, evitando re-correr FaceNet
    en cada frame para cada persona.

    Estrategia de costes:
      • Asociación frame-a-frame por IoU sobre bbox de YOLO. Es O(N×M) con
        N detecciones y M personas en memoria, pero N y M son pequeños (<10).
      • Cada track tiene un timestamp de última identificación. Sólo se
        re-identifica si:
            - es un track NUEVO (nunca identificado), o
            - han pasado >= COOLDOWN_REID_FRAMES desde la última identificación, o
            - el track tenía DESCONOCIDO y todavía no ha pasado el cooldown corto
              (damos varias oportunidades antes de fijar como desconocido).
      • Tracks sin update por >MAX_FRAMES_PERDIDOS frames se eliminan.

    Estado expuesto: lista de dicts {bbox_persona, rostro_bbox, nombre, score,
    frames_visto} que el HUD consume para dibujar.
    """
    UMBRAL_IOU            = 0.30   # IoU mínimo para considerar que dos bboxes son la misma persona
    COOLDOWN_REID_FRAMES  = 10     # ~10 frames entre re-identificaciones de un track confirmado
    COOLDOWN_DESCONOCIDO  = 4      # tracks marcados "DESCONOCIDO" reintentan más seguido
    MAX_FRAMES_PERDIDOS   = 8      # frames sin asociación antes de descartar el track
    MIN_LADO_ROSTRO_DETEC = 25     # px: si el bbox de persona es más chico, no intentamos rostro

    def __init__(self):
        self.tracks: dict[int, dict] = {}
        self._next_id = 1
        self._candado = threading.Lock()

    @staticmethod
    def _iou_xywh(a, b) -> float:
        ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
        ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2
        bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
        bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / max(union, 1e-6)

    def asociar(self, detecciones_xywh: list[tuple]) -> list[tuple[int, tuple, dict]]:
        """
        Asocia cada detección de YOLO con un track existente o crea uno nuevo.
        Devuelve: [(track_id, bbox_xywh, track_dict), ...]
        El track_dict expuesto incluye: nombre, score, frames_visto,
        frames_desde_id, necesita_identificacion (flag para que el caller decida).
        """
        with self._candado:
            # Marcar todos los tracks como "no vistos este frame"
            for t in self.tracks.values():
                t["visto_este_frame"] = False

            asignaciones = []
            usados_ids = set()

            for det in detecciones_xywh:
                # Buscar el track existente con mayor IoU
                mejor_id   = -1
                mejor_iou  = 0.0
                for tid, t in self.tracks.items():
                    if tid in usados_ids:
                        continue
                    iou = self._iou_xywh(det, t["bbox"])
                    if iou > mejor_iou:
                        mejor_iou = iou
                        mejor_id  = tid

                if mejor_iou >= self.UMBRAL_IOU and mejor_id >= 0:
                    t = self.tracks[mejor_id]
                    t["bbox"]              = det
                    t["frames_visto"]     += 1
                    t["frames_perdidos"]   = 0
                    t["frames_desde_id"]  += 1
                    t["visto_este_frame"]  = True
                    usados_ids.add(mejor_id)
                    asignaciones.append((mejor_id, det, t))
                else:
                    # Track nuevo
                    nuevo_id = self._next_id
                    self._next_id += 1
                    t = {
                        "bbox":              det,
                        "nombre":            None,       # None = sin identificar todavía
                        "score":             0.0,
                        "frames_visto":      1,
                        "frames_perdidos":   0,
                        "frames_desde_id":   self.COOLDOWN_REID_FRAMES + 1,  # forzar id en próximo turno
                        "rostro_bbox":       None,       # (x1, y1, x2, y2) coords en frame global
                        "visto_este_frame":  True,
                    }
                    self.tracks[nuevo_id] = t
                    asignaciones.append((nuevo_id, det, t))

            # Incrementar frames_perdidos en los no vistos y descartar los muy viejos
            a_eliminar = []
            for tid, t in self.tracks.items():
                if not t["visto_este_frame"]:
                    t["frames_perdidos"] += 1
                    if t["frames_perdidos"] > self.MAX_FRAMES_PERDIDOS:
                        a_eliminar.append(tid)
            for tid in a_eliminar:
                del self.tracks[tid]

            return asignaciones

    def debe_reidentificar(self, track: dict) -> bool:
        """Política de cuándo gastar un ciclo de FaceNet en este track."""
        if track["nombre"] is None:
            return True  # nuevo, identificar ya
        if track["nombre"] == "DESCONOCIDO":
            # Tracks desconocidos reintentan más seguido por si el primer
            # intento falló (cabeza girada, oclusión transitoria, etc.)
            return track["frames_desde_id"] >= self.COOLDOWN_DESCONOCIDO
        # Conocido: refrescar cada COOLDOWN_REID_FRAMES por si cambió de persona
        # (típico cuando dos personas se cruzan y el IoU asocia mal)
        return track["frames_desde_id"] >= self.COOLDOWN_REID_FRAMES

    def actualizar_identificacion(self, track_id: int, nombre: str, score: float,
                                   rostro_bbox_global: tuple | None):
        """Llamar tras una identificación facial exitosa para cachear el resultado."""
        with self._candado:
            if track_id in self.tracks:
                t = self.tracks[track_id]
                t["nombre"]          = nombre
                t["score"]           = score
                t["frames_desde_id"] = 0
                if rostro_bbox_global is not None:
                    t["rostro_bbox"] = rostro_bbox_global

    def snapshot(self) -> list[dict]:
        """Copia de los tracks vistos en el último frame, para consumo del HUD."""
        with self._candado:
            return [
                {
                    "id":          tid,
                    "bbox":        t["bbox"],
                    "nombre":      t["nombre"] or "...",
                    "score":       t["score"],
                    "rostro_bbox": t["rostro_bbox"],
                }
                for tid, t in self.tracks.items()
                if t["visto_este_frame"]
            ]


class RegistroObjetosEspacial:
    def __init__(self, tiempo_olvido_seg=5.0, umbral_distancia_px=100.0):
        self.conteo_historico = Counter()
        self.objetos_en_memoria = []  # Lista de dicts: {centro: (x,y), clase: str, timestamp: float}
        self.tiempo_olvido = tiempo_olvido_seg
        self.umbral_dist = umbral_distancia_px
        self._candado = threading.Lock()

    def actualizar_con_detecciones(self, cajas_xywh, clases_idx, dicc_nombres):
        ahora = time.time()
        
        with self._candado:
            # 1. Limpiar objetos que el dron no ha visto en un rato (Memoria temporal)
            self.objetos_en_memoria = [
                obj for obj in self.objetos_en_memoria 
                if (ahora - obj['timestamp']) < self.tiempo_olvido
            ]

            # 2. Analizar lo que YOLO está viendo en este frame
            for caja, cls_idx in zip(cajas_xywh, clases_idx):
                cx, cy, w, h = caja
                nombre_clase = dicc_nombres[int(cls_idx)].upper()
                
                # Buscar si este objeto ya está en nuestra memoria por cercanía
                ya_registrado = False
                for obj in self.objetos_en_memoria:
                    if obj['clase'] == nombre_clase:
                        # Calcular distancia euclidiana entre el centroide viejo y el nuevo
                        distancia = math.hypot(cx - obj['centro'][0], cy - obj['centro'][1])
                        
                        if distancia < self.umbral_dist:
                            # Es el mismo objeto moviéndose, actualizamos su posición y reloj
                            obj['centro'] = (cx, cy)
                            obj['timestamp'] = ahora
                            ya_registrado = True
                            break
                
                # Si no lo encontramos cerca de los existentes, es un objeto NUEVO
                if not ya_registrado:
                    self.objetos_en_memoria.append({
                        'centro': (cx, cy),
                        'clase': nombre_clase,
                        'timestamp': ahora
                    })
                    self.conteo_historico[nombre_clase] += 1

    def obtener_resumen(self):
        with self._candado:
            return dict(self.conteo_historico)

    def obtener_conteo_frame(self) -> dict:
        """
        Devuelve el conteo de objetos ACTUALMENTE visibles en memoria
        (los que no han expirado según tiempo_olvido).
        FIX error 9: antes el dashboard mostraba conteo_historico (acumulado
        desde el inicio) mientras el CSV registraba conteo_objetos (por frame).
        Ahora ambos usan la misma fuente: los objetos vivos en este instante.
        """
        with self._candado:
            conteo = {}
            for obj in self.objetos_en_memoria:
                conteo[obj['clase']] = conteo.get(obj['clase'], 0) + 1
            return conteo


# ==========================================
# 5c. MEJORA 4: RECONOCIMIENTO DE ACCIONES (SlowFast-style)
# ==========================================
class AnalizadorAcciones:
    """
    Reconocimiento de acciones mediante análisis temporal de keypoints de pose.
    Usa una ventana deslizante de VENTANA frames para inferir el patrón cinemático
    del sujeto sin necesitar un modelo adicional — la física del esqueleto es suficiente.

    Acciones reconocidas (en orden de prioridad):
      CAYENDO           — caída rápida del centro de masa (seguridad crítica)
      ARROJANDO         — muñeca con alta velocidad + brazo extendido
      BRAZO_IZQ_ARRIBA  — muñeca izquierda por encima del hombro izquierdo
      BRAZO_DER_ARRIBA  — muñeca derecha por encima del hombro derecho
      CORRIENDO         — traslación horizontal alta + piernas en movimiento rápido
      CAMINANDO         — traslación horizontal moderada + alternancia de piernas
      SENTADO           — caderas al nivel de rodillas y postura estática
      AGACHADO          — caderas próximas a rodillas con movimiento posible
      DE_PIE            — postura estable y erguida (estado por defecto)

    Índices COCO-17 usados:
      0=nariz  5=h_izq  6=h_der  7=codo_izq  8=codo_der
      9=mun_izq 10=mun_der 11=cad_izq 12=cad_der
      13=rod_izq 14=rod_der 15=tob_izq 16=tob_der
    """
    KP_NARIZ    = 0
    KP_H_IZQ    = 5;  KP_H_DER   = 6
    KP_CODO_IZQ = 7;  KP_CODO_DER = 8
    KP_MUN_IZQ  = 9;  KP_MUN_DER  = 10
    KP_CAD_IZQ  = 11; KP_CAD_DER  = 12
    KP_ROD_IZQ  = 13; KP_ROD_DER  = 14
    KP_TOB_IZQ  = 15; KP_TOB_DER  = 16

    VENTANA    = 18   # frames de historia temporal
    MIN_FRAMES = 5    # mínimo para clasificar con confianza

    # Umbrales cinemáticos (en píxeles por frame)
    U_CAIDA_PX        = 22   # desplazamiento vertical mínimo para CAYENDO
    U_TIRO_VEL        = 28   # velocidad mínima de muñeca para ARROJANDO
    U_CORRER_HORIZ    = 11   # velocidad horizontal mínima para CORRIENDO
    U_CAMINAR_HORIZ   = 4    # velocidad horizontal mínima para CAMINANDO
    U_AGACHADO_RATIO  = 0.23 # ratio (dist_cad_rod / alto_cuerpo) umbral
    U_SENTADO_RATIO   = 0.15 # ratio aún más bajo → caderas casi al nivel de rodillas
    U_SENTADO_VEL     = 2.5  # vel. horizontal máxima para confirmar que está sentado
    U_BRAZO_REL       = 0.05 # muñeca debe superar el hombro en al menos 5% del alto corporal

    COLORES_ACCION = {
        "DE_PIE":           (0,   255, 150),   # verde
        "CAMINANDO":        (0,   220, 255),   # cian
        "CORRIENDO":        (0,   165, 255),   # naranja
        "AGACHADO":         (200, 200,   0),   # amarillo
        "SENTADO":          (255, 100, 200),   # violeta
        "BRAZO_IZQ_ARRIBA": (255, 200,  50),   # azul claro
        "BRAZO_DER_ARRIBA": (255, 140,   0),   # azul intenso
        "ARROJANDO":        (100,  80, 255),   # rojo-lila  ← ALERTA
        "CAYENDO":          (0,     0, 255),   # rojo       ← ALERTA MÁXIMA
        "ANALIZANDO":       (120, 120, 120),   # gris
    }

    def __init__(self):
        self.buffer           : deque = deque(maxlen=self.VENTANA)
        self.accion_suavizada : str   = "DE_PIE"
        self.confianza        : float = 0.0
        self._historial_acc   : deque = deque(maxlen=6)
        self._candado                 = threading.Lock()

    # ── Utilidades de geometría ─────────────────────────────────────────
    def _kp(self, kpts: np.ndarray, idx: int):
        """Retorna (x, y) o None si el punto no es visible (== 0,0)."""
        if idx >= len(kpts):
            return None
        x, y = float(kpts[idx][0]), float(kpts[idx][1])
        return (x, y) if (x != 0 or y != 0) else None

    def _centro_masa_y(self, kpts: np.ndarray):
        # FIX #6: usar operador walrus para llamar _kp una sola vez por punto,
        # igual que ya se hace en _esta_sentado, evitando la doble evaluación.
        ys = [p[1]
              for i in [self.KP_H_IZQ, self.KP_H_DER,
                        self.KP_CAD_IZQ, self.KP_CAD_DER]
              if (p := self._kp(kpts, i)) is not None]
        return float(np.mean(ys)) if ys else None

    def _vel_punto(self, idx: int, frames: list, ventana: int = 5) -> float:
        """Velocidad euclidiana promedio de un keypoint en los últimos N frames."""
        ult = frames[-ventana:]
        vels = []
        for i in range(1, len(ult)):
            p1, p2 = self._kp(ult[i-1], idx), self._kp(ult[i], idx)
            if p1 and p2:
                vels.append(math.hypot(p2[0]-p1[0], p2[1]-p1[1]))
        return float(np.mean(vels)) if vels else 0.0

    def _delta_y_centro(self, frames: list, ventana: int = 7) -> float:
        """Cambio neto Y del centro de masa (positivo = bajando en la imagen)."""
        ult = frames[-ventana:] if len(frames) >= ventana else frames
        ys  = [y for y in (self._centro_masa_y(f) for f in ult) if y is not None]
        return (ys[-1] - ys[0]) if len(ys) >= 2 else 0.0

    def _vel_horiz_cms(self, frames: list, ventana: int = 8) -> float:
        """Velocidad horizontal del centro de masa (media de desplazamientos X)."""
        ult = frames[-ventana:] if len(frames) >= ventana else frames
        xs  = []
        for f in ult:
            pts = [self._kp(f, i) for i in
                   [self.KP_CAD_IZQ, self.KP_CAD_DER,
                    self.KP_H_IZQ,   self.KP_H_DER]]
            valid = [p[0] for p in pts if p]
            if valid:
                xs.append(float(np.mean(valid)))
        if len(xs) < 2:
            return 0.0
        return float(np.mean([abs(xs[i]-xs[i-1]) for i in range(1, len(xs))]))

    def _alto_cuerpo(self, kpts: np.ndarray):
        nariz = self._kp(kpts, self.KP_NARIZ)
        tobs  = [self._kp(kpts, i) for i in [self.KP_TOB_IZQ, self.KP_TOB_DER]]
        tobs  = [p[1] for p in tobs if p]
        if nariz is None or not tobs:
            return None
        return abs(float(np.mean(tobs)) - nariz[1])

    def _ratio_agachado(self, kpts: np.ndarray) -> float:
        """(dist_cad_rod / alto_cuerpo): alto ratio = erguido, bajo ratio = agachado."""
        cads = [self._kp(kpts, i) for i in [self.KP_CAD_IZQ, self.KP_CAD_DER]]
        rods = [self._kp(kpts, i) for i in [self.KP_ROD_IZQ, self.KP_ROD_DER]]
        cads_y = [p[1] for p in cads if p]
        rods_y = [p[1] for p in rods if p]
        alto   = self._alto_cuerpo(kpts)
        if not cads_y or not rods_y or not alto or alto < 5:
            return 0.5  # valor neutro
        return abs(float(np.mean(rods_y)) - float(np.mean(cads_y))) / alto

    def _brazo_levantado(self, kpts: np.ndarray, lado: str) -> tuple[bool, float]:
        """
        Detecta si el brazo (izquierdo o derecho) está levantado por encima del hombro.
        Retorna (levantado: bool, score ∈ [0,1]).
        En coordenadas de imagen: Y menor = más arriba en pantalla.
        """
        if lado == 'izq':
            h_idx, codo_idx, mun_idx = self.KP_H_IZQ, self.KP_CODO_IZQ, self.KP_MUN_IZQ
        else:
            h_idx, codo_idx, mun_idx = self.KP_H_DER, self.KP_CODO_DER, self.KP_MUN_DER

        hombro = self._kp(kpts, h_idx)
        codo   = self._kp(kpts, codo_idx)
        muneca = self._kp(kpts, mun_idx)

        if hombro is None or muneca is None:
            return False, 0.0

        alto = self._alto_cuerpo(kpts) or 100.0
        umbral_px = alto * self.U_BRAZO_REL  # al menos 5% del alto corporal

        # dif > 0 → la muñeca está MÁS ARRIBA que el hombro en la imagen
        dif_mun_hombro = hombro[1] - muneca[1]

        if dif_mun_hombro < umbral_px:
            return False, 0.0

        # El codo también debe estar por encima del hombro para mayor confianza
        bonus_codo = 0.0
        if codo is not None and (hombro[1] - codo[1]) > 0:
            bonus_codo = 0.15

        score = min(1.0, dif_mun_hombro / (alto * 0.35) + bonus_codo)
        return True, score

    def _esta_sentado(self, kpts: np.ndarray, vel_horiz: float) -> tuple[bool, float]:
        """
        Detecta postura sentada:
          · caderas y rodillas casi a la misma altura (ratio bajo)
          · velocidad horizontal muy reducida (persona estática)
        Retorna (sentado: bool, score ∈ [0,1]).
        """
        # FIX #10: guardar el resultado de _kp en variable para no llamarlo
        # dos veces por elemento (una en el `if` y otra en el `[1]`).
        cads_y = [p[1] for i in [self.KP_CAD_IZQ, self.KP_CAD_DER]
                  if (p := self._kp(kpts, i)) is not None]
        rods_y = [p[1] for i in [self.KP_ROD_IZQ, self.KP_ROD_DER]
                  if (p := self._kp(kpts, i)) is not None]
        alto   = self._alto_cuerpo(kpts)

        if not cads_y or not rods_y or not alto or alto < 10:
            return False, 0.0

        dist_cad_rod = abs(float(np.mean(rods_y)) - float(np.mean(cads_y)))
        ratio = dist_cad_rod / alto

        # Condición doble: ratio bajo Y persona prácticamente inmóvil
        if ratio < self.U_SENTADO_RATIO and vel_horiz < self.U_SENTADO_VEL:
            score = max(0.45, 1.0 - ratio / self.U_SENTADO_RATIO)
            return True, score
        return False, 0.0

    # ── API pública ─────────────────────────────────────────────────────
    def agregar_frame(self, keypoints_xy: np.ndarray):
        """Añade un snapshot de keypoints a la ventana temporal."""
        if keypoints_xy is None or len(keypoints_xy) < 13:
            return
        with self._candado:
            self.buffer.append(keypoints_xy.copy())

    def clasificar(self) -> tuple[str, float]:
        """
        Clasifica la acción en la ventana actual.
        Retorna (nombre_accion, confianza ∈ [0,1]).
        """
        with self._candado:
            if len(self.buffer) < self.MIN_FRAMES:
                return self.accion_suavizada, self.confianza
            frames = list(self.buffer)

        kpts_act = frames[-1]

        # ── Señales cinemáticas ─────────────────────────────────────
        delta_caida  = self._delta_y_centro(frames, 7)
        vel_mun      = max(self._vel_punto(self.KP_MUN_IZQ, frames, 4),
                           self._vel_punto(self.KP_MUN_DER, frames, 4))
        vel_horiz    = self._vel_horiz_cms(frames, 8)
        vel_tob      = max(self._vel_punto(self.KP_TOB_IZQ, frames, 6),
                           self._vel_punto(self.KP_TOB_DER, frames, 6))
        ratio_ag     = self._ratio_agachado(kpts_act)

        # Detección de brazos levantados (frame actual)
        brazo_izq_lev, score_brazo_izq = self._brazo_levantado(kpts_act, 'izq')
        brazo_der_lev, score_brazo_der = self._brazo_levantado(kpts_act, 'der')

        # Detección de postura sentada
        esta_sent, score_sent = self._esta_sentado(kpts_act, vel_horiz)

        # Altura actual vs. referencia (percentil 80 de la ventana = "erguido")
        altos = [a for a in (self._alto_cuerpo(f) for f in frames) if a and a > 10]
        alto_ref = float(np.percentile(altos, 80)) if altos else None
        alto_act = self._alto_cuerpo(kpts_act)

        # ── Clasificación en cascada (mayor a menor prioridad) ──────
        accion    = "DE_PIE"
        confianza = 0.50

        # CAYENDO — caída rápida + cuerpo aplanándose
        if delta_caida > self.U_CAIDA_PX:
            score = min(1.0, delta_caida / 55.0)
            if alto_ref and alto_act:
                aplana = 1.0 - min(1.0, alto_act / max(alto_ref, 1.0))
                score  = 0.65 * score + 0.35 * aplana
            accion, confianza = "CAYENDO", max(0.55, score)

        # ARROJANDO — muñeca rápida + brazo extendido
        elif vel_mun > self.U_TIRO_VEL:
            accion    = "ARROJANDO"
            confianza = min(1.0, vel_mun / 60.0)

        # BRAZO IZQUIERDO LEVANTADO — muñeca izq por encima del hombro izq
        elif brazo_izq_lev and not brazo_der_lev:
            accion    = "BRAZO_IZQ_ARRIBA"
            confianza = score_brazo_izq

        # BRAZO DERECHO LEVANTADO — muñeca der por encima del hombro der
        elif brazo_der_lev and not brazo_izq_lev:
            accion    = "BRAZO_DER_ARRIBA"
            confianza = score_brazo_der

        # AMBOS BRAZOS — si los dos están levantados, reportar el de mayor score
        elif brazo_izq_lev and brazo_der_lev:
            if score_brazo_izq >= score_brazo_der:
                accion, confianza = "BRAZO_IZQ_ARRIBA", score_brazo_izq
            else:
                accion, confianza = "BRAZO_DER_ARRIBA", score_brazo_der

        # CORRIENDO — alta velocidad horizontal + piernas activas
        elif vel_horiz > self.U_CORRER_HORIZ:
            run_score = min(1.0, (vel_horiz / 26.0 + vel_tob / 22.0) / 2.0)
            if vel_tob > 7 or vel_horiz > 18:
                accion, confianza = "CORRIENDO", max(0.5, run_score)
            else:
                accion, confianza = "CAMINANDO",  min(1.0, vel_horiz / 16.0)

        # CAMINANDO — velocidad horizontal moderada con alternancia de tobillos
        elif vel_horiz > self.U_CAMINAR_HORIZ:
            accion    = "CAMINANDO"
            confianza = min(1.0, vel_horiz / 12.0)

        # SENTADO — caderas al nivel de rodillas + persona estática
        elif esta_sent:
            accion    = "SENTADO"
            confianza = score_sent

        # AGACHADO — caderas cerca de rodillas (pero sin cumplir criterio de sentado)
        elif ratio_ag < self.U_AGACHADO_RATIO:
            accion    = "AGACHADO"
            confianza = max(0.45, 1.0 - ratio_ag / self.U_AGACHADO_RATIO)

        # ── Suavizado temporal (voto mayoritario sobre los últimos N frames) ─
        self._historial_acc.append(accion)
        accion_final = Counter(self._historial_acc).most_common(1)[0][0]
        self.accion_suavizada = accion_final
        self.confianza        = confianza
        return accion_final, confianza

    def resetear(self):
        with self._candado:
            self.buffer.clear()
            self._historial_acc.clear()
            self.accion_suavizada = "DE_PIE"
            self.confianza        = 0.0


# ==========================================
# 7. MOTOR SCRCPY OVERDRIVE (60 FPS)
# ==========================================
class MotorScrcpyDirecto:
    # Resolución del frame de fallback cuando no hay teléfono conectado
    _FALLBACK_W = 640
    _FALLBACK_H = 360

    def __init__(self, autoconectar: bool = True):
        self.cliente       = None
        self.frame_actual  = None
        self.candado_frame = threading.Lock()
        self.dedo_izq_down = False
        self.dedo_der_down = False
        # True cuando el sistema arrancó sin teléfono (modo simulación / sin dispositivo)
        self.sin_telefono  = False
        # FIX: el parámetro autoconectar permite construir el objeto sin llamar
        # conectar() de inmediato. En __main__ se instancia con autoconectar=True
        # (defecto) pero solo DESPUÉS de calentar_modelos(), garantizando que los
        # modelos estén listos antes de cualquier intento de conexión.
        if autoconectar:
            self.conectar()

    def conectar(self):
        print("🔗 Buscando dispositivo Android vía ADB utils...")
        # Si la cámara local estaba activa, la detenemos antes de intentar conectar
        # FIX error 8: comprobar el Event en lugar del bool eliminado.
        if getattr(self, '_evento_camara_activa', None) and self._evento_camara_activa.is_set():
            self._detener_camara()
        try:
            dispositivos = adb.device_list()
            if not dispositivos:
                print("📵 No se encontró ningún dispositivo. Iniciando en MODO CÁMARA LOCAL...")
                self._activar_modo_sin_telefono()
                return False
            self.cliente = scrcpy.Client(device=dispositivos[0], max_width=640,
                                         bitrate=8000000, max_fps=60)
            self.cliente.add_listener(scrcpy.EVENT_FRAME, self._al_recibir_frame)
            threading.Thread(target=self.cliente.start, daemon=True).start()
            tiene_frame = False
            for _ in range(20):
                # FIX #2: leer frame_actual siempre bajo el lock para evitar
                # race condition con _al_recibir_frame (que sí usa el lock).
                with self.candado_frame:
                    tiene_frame = self.frame_actual is not None
                if tiene_frame:
                    break
                time.sleep(0.1)
            # FIX #3: solo reportar éxito si realmente recibimos un frame;
            # antes se imprimía "ACTIVADO" y se retornaba True incondicionalmente.
            if not tiene_frame:
                print("⚠️ Motor OVERDRIVE: timeout esperando el primer frame.")
                print("📵 Activando MODO CÁMARA LOCAL por timeout de frame...")
                self._activar_modo_sin_telefono()
                return False
            self.sin_telefono = False
            print("✅ Motor OVERDRIVE ACTIVADO (60 FPS).")
            return True
        except Exception as e:
            print(f"⚠️ Error al conectar con scrcpy: {e}")
            print("📵 Activando MODO CÁMARA LOCAL por excepción...")
            self._activar_modo_sin_telefono()
            return False

    def _activar_modo_sin_telefono(self):
        """Abre la cámara local del dispositivo como fuente de video de respaldo."""
        self.sin_telefono   = True
        # FIX error 8: usar threading.Event en lugar de un bool simple para
        # la señal de parada del hilo de cámara. threading.Event es thread-safe
        # por diseño (usa un lock interno), eliminando el data race entre
        # _detener_camara() y _hilo_camara().
        self._evento_camara_activa = threading.Event()
        self._evento_camara_activa.set()  # set = cámara debe correr

        def _hilo_camara():
            cap = None
            # Intentar índices 0, 1, 2 para encontrar la primera cámara disponible
            for idx in range(3):
                prueba = cv2.VideoCapture(idx)
                if prueba.isOpened():
                    cap = prueba
                    print(f"📷 Cámara local abierta (índice {idx}) — MODO FALLBACK ACTIVO.")
                    break
                prueba.release()

            if cap is None:
                print("⚠️ No se encontró ninguna cámara local. Usando pantalla de estado.")
                frame_negro = _pantalla_estado(
                    self._FALLBACK_W, self._FALLBACK_H,
                    "SIN ENLACE",
                    "No se detecta dispositivo · pulsa R para reconectar",
                    color_acento=PAL["warn"])
                with self.candado_frame:
                    self.frame_actual = frame_negro
                return  # sin cámara no hay nada más que hacer

            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._FALLBACK_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._FALLBACK_H)

            while self._evento_camara_activa.is_set() and not evento_apagado.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                # Marcador discreto de modo fallback (esquina inferior izq.),
                # fuera de la zona de branding/telemetría superior.
                h_f = frame.shape[0]
                _dibujar_texto(frame, "FUENTE LOCAL · R PARA RECONECTAR",
                               (10, h_f - 22), 9, PAL["texto_dim"], peso="regular")
                with self.candado_frame:
                    self.frame_actual = frame
                time.sleep(0.016)   # ~60 fps max

            cap.release()
            print("📷 Cámara local liberada.")

        self._hilo_camara = threading.Thread(target=_hilo_camara, daemon=True)
        self._hilo_camara.start()
        print("✅ Modo SIN TELÉFONO activo — usando cámara local como fuente de video.")

    def _detener_camara(self):
        """Detiene el hilo de captura de la cámara local si está corriendo."""
        # FIX error 8: usar clear() sobre el Event (thread-safe) en lugar de
        # asignar False a un bool desde otro hilo.
        if hasattr(self, '_evento_camara_activa'):
            self._evento_camara_activa.clear()
        if hasattr(self, '_hilo_camara') and self._hilo_camara.is_alive():
            self._hilo_camara.join(timeout=1.0)

    def _al_recibir_frame(self, frame):
        if frame is not None:
            # Recortar la UI de la app DJI UNA sola vez aquí, en el punto de
            # entrada, para que TODO el sistema (IA, obstáculos, interfaz, stream
            # web, mouse) vea de forma consistente sólo el video real del dron.
            # En modo cámara local no hay UI de DJI, así que no se recorta.
            if not self.sin_telefono:
                frame = recortar_ui_telefono(frame)
            with self.candado_frame:
                self.frame_actual = frame
                # Contador monótono: permite a los consumidores saber si el
                # frame cambió desde su última lectura, evitando reprocesar el
                # mismo frame de scrcpy (que llega más lento que el bucle).
                self.frame_id = getattr(self, 'frame_id', 0) + 1

    def read(self):
        with self.candado_frame:
            if self.frame_actual is not None: return True, self.frame_actual.copy()
            return False, None

    def read_con_id(self):
        """Como read(), pero devuelve también el id del frame para detectar
        duplicados. Devuelve (success, frame, frame_id)."""
        with self.candado_frame:
            if self.frame_actual is not None:
                return True, self.frame_actual.copy(), getattr(self, 'frame_id', 0)
            return False, None, -1

    def _escalar_coords(self, x, y):
        # FIX #1: leer frame_actual bajo el lock para evitar race condition
        # con _al_recibir_frame que también escribe bajo el mismo lock.
        with self.candado_frame:
            frame_snap = self.frame_actual
        if frame_snap is None: return x, y
        alto_stream, ancho_stream = frame_snap.shape[:2]
        nx = int((x / TEL_ANCHO) * ancho_stream)
        ny = int((y / TEL_ALTO)  * alto_stream)
        return nx, ny

    def enviar_toque(self, x, y):
        if self.sin_telefono: return
        if self.cliente and self.cliente.alive:
            nx, ny = self._escalar_coords(x, y)
            self.cliente.control.touch(nx, ny, scrcpy.ACTION_DOWN)
            time.sleep(0.01)
            self.cliente.control.touch(nx, ny, scrcpy.ACTION_UP)

    def enviar_deslizamiento(self, x1, y1, x2, y2, duracion_ms):
        if self.sin_telefono: return
        if self.cliente and self.cliente.alive:
            nx1, ny1 = self._escalar_coords(x1, y1)
            nx2, ny2 = self._escalar_coords(x2, y2)
            self.cliente.control.swipe(nx1, ny1, nx2, ny2, duracion_ms / 1000.0)

    def enviar_joysticks_continuo(self, dx, dy, dz=0):
        if self.sin_telefono: return
        if self.cliente and self.cliente.alive:
            nx_izq, ny_izq           = self._escalar_coords(JOY_IZQ_X, JOY_IZQ_Y)
            nx_izq_dest, ny_izq_dest = self._escalar_coords(JOY_IZQ_X + dx, JOY_IZQ_Y + dz)
            nx_der, ny_der           = self._escalar_coords(JOY_DER_X, JOY_DER_Y)
            nx_der_dest, ny_der_dest = self._escalar_coords(JOY_DER_X, JOY_DER_Y + dy)

            if abs(dx) > 0 or abs(dz) > 0:
                if not self.dedo_izq_down:
                    self.cliente.control.touch(nx_izq, ny_izq, scrcpy.ACTION_DOWN, 1)
                    self.dedo_izq_down = True
                self.cliente.control.touch(nx_izq_dest, ny_izq_dest, scrcpy.ACTION_MOVE, 1)
            else:
                if self.dedo_izq_down:
                    self.cliente.control.touch(nx_izq, ny_izq, scrcpy.ACTION_UP, 1)
                    self.dedo_izq_down = False

            if abs(dy) > 0:
                if not self.dedo_der_down:
                    self.cliente.control.touch(nx_der, ny_der, scrcpy.ACTION_DOWN, 2)
                    self.dedo_der_down = True
                self.cliente.control.touch(nx_der_dest, ny_der_dest, scrcpy.ACTION_MOVE, 2)
            else:
                if self.dedo_der_down:
                    self.cliente.control.touch(nx_der, ny_der, scrcpy.ACTION_UP, 2)
                    self.dedo_der_down = False

    def liberar_joysticks(self):
        if self.sin_telefono: return
        if self.cliente and self.cliente.alive:
            if self.dedo_izq_down:
                nx_izq, ny_izq = self._escalar_coords(JOY_IZQ_X, JOY_IZQ_Y)
                self.cliente.control.touch(nx_izq, ny_izq, scrcpy.ACTION_UP, 1)
                self.dedo_izq_down = False
            if self.dedo_der_down:
                nx_der, ny_der = self._escalar_coords(JOY_DER_X, JOY_DER_Y)
                self.cliente.control.touch(nx_der, ny_der, scrcpy.ACTION_UP, 2)
                self.dedo_der_down = False

# motor_dron se instancia en __main__ para evitar que conectar() se ejecute
# al importar el módulo (antes de que calentar_modelos() haya terminado).
motor_dron: MotorScrcpyDirecto  # type: ignore[assignment]  # declaración de tipo sin valor


# ==========================================
# 8. CEREBROS (VOZ, BIOMETRÍA, IA, GESTOS)
# ==========================================
def anunciar(mensaje: str, categoria: str = "general", cooldown_segundos: float = 5.0):
    """Filtra el spam y envía el texto al hilo de voz."""
    ahora = time.time()
    if ahora - ultimo_aviso_hablado.get(categoria, 0) > cooldown_segundos:
        cola_habla.put(mensaje)
        ultimo_aviso_hablado[categoria] = ahora

def bucle_habla():
    """Hilo dedicado de síntesis de voz nativo de macOS (Apple Speech)."""
    print("📢 Motor de voz táctico (Apple Speech) en espera.")
    while not evento_apagado.is_set():
        try:
            # Espera a que haya algo en la cola
            mensaje = cola_habla.get(timeout=1)
            # Ejecuta la voz nativa de Mac de forma bloqueante *solo en este hilo*
            # Usa 'Monica', 'Paulina' o 'Jorge' (voces en español de macOS)
            subprocess.run(["say", "-v", "Monica", mensaje])
        except queue.Empty:
            continue
        except Exception as e:
            print(f"⚠️ Error en locución: {e}")


def iniciar_busqueda_360(nombre_galeria: str):
    """
    Arranca la búsqueda por barrido 360° de una persona de la galería.
    Llamada desde al_manejar_mouse al hacer click en una miniatura.

    Activa modo_seguimiento (para que bucle_fisico tome el control) pero marca
    busqueda_estado["activa"]=True, lo que hace que bucle_fisico ejecute el giro
    de yaw en lugar del PID de seguimiento normal hasta encontrar al objetivo.
    """
    global modo_seguimiento
    with candado_datos:
        # Si ya estábamos buscando a la misma persona, no reiniciar
        if busqueda_estado["activa"] and busqueda_estado["objetivo_nombre"] == nombre_galeria:
            return
        busqueda_estado.update({
            "activa":          True,
            "objetivo_nombre": nombre_galeria,
            "yaw_acumulado":   0.0,
            "t_ultimo_tick":   time.time(),
            "t_inicio":        time.time(),
            "confirmaciones":  0,
            "bbox_encontrado": None,
        })
        modo_seguimiento = True
        datos_vuelo["detectado"] = False   # aún no hay objetivo fijado
    print(f"🔍 Búsqueda 360° iniciada para: {nombre_galeria}")
    anunciar(f"Buscando a {nombre_galeria}", "busqueda", 5.0)


def _finalizar_busqueda(encontrado: bool):
    """Cierra la búsqueda. Si NO se encontró → vuelve a modo manual (decisión
    del operador). Si se encontró → deja modo_seguimiento activo y el flujo PID
    normal toma el control sobre el objetivo recién fijado."""
    global modo_seguimiento
    with candado_datos:
        nombre = busqueda_estado["objetivo_nombre"]
        busqueda_estado.update({
            "activa": False, "yaw_acumulado": 0.0,
            "confirmaciones": 0, "bbox_encontrado": None,
        })
        if not encontrado:
            modo_seguimiento = False          # → vuelve a manual
            busqueda_estado["objetivo_nombre"] = None
    motor_dron.liberar_joysticks()
    if encontrado:
        print(f"✅ Objetivo encontrado y fijado: {nombre}")
        anunciar(f"{nombre} localizado, iniciando seguimiento", "busqueda_ok", 5.0)
    else:
        print(f"❌ Barrido completo sin encontrar a {nombre}. Volviendo a manual.")
        anunciar("Objetivo no encontrado, control manual", "busqueda_fail", 5.0)


def detener_dron():
    global modo_seguimiento
    with candado_datos:
        modo_seguimiento = False
        estado_manual["activo"] = False
        datos_vuelo.update({"desp_x": 0, "desp_y": 0, "desp_z": 0})
    # FIX #9: liberar_joysticks() ya envía ACTION_UP en la posición central del
    # joystick; los enviar_toque() adicionales generaban un micro-impulso extra
    # (ACTION_DOWN + ACTION_UP) que podía mover el dron levemente al frenar.
    motor_dron.liberar_joysticks()

def callback_audio(indata, frames, timestamp, status):
    # FIX #5: si status no es None hay un overrun/underrun de buffer;
    # registrarlo y descartar el bloque corrupto para no envenenar Vosk.
    if status:
        print(f"⚠️ callback_audio — error de dispositivo: {status}")
        return
    cola_audio.put(bytes(indata))

def bucle_voz():
    global modo_seguimiento
    while not evento_apagado.is_set():
        try:
            reconocedor = vosk.KaldiRecognizer(vosk.Model(PATH_MODELO_VOZ), 16000)
            with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                                   channels=1, callback=callback_audio):
                print("🎙️ Motor de voz activo.")
                while not evento_apagado.is_set():
                    # FIX 1: timeout de 1 s para que el bucle pueda comprobar
                    # evento_apagado y apagarse limpiamente en lugar de bloquearse
                    # indefinidamente en cola_audio.get() cuando el sistema se detiene.
                    try:
                        chunk = cola_audio.get(timeout=1)
                    except queue.Empty:
                        continue
                    if reconocedor.AcceptWaveform(chunk):
                        cmd = json.loads(reconocedor.Result()).get("text", "").lower()
                        if cmd:
                            print(f"🎙️: '{cmd}'")
                            if any(x in cmd for x in ["frena", "alto", "emergencia"]):
                                anunciar("Parada de emergencia", "cmd_freno", 0)
                                detener_dron()
                            elif any(x in cmd for x in ["sigue", "auto", "piloto"]):
                                anunciar("Piloto automático enganchado", "cmd_auto", 0)
                                with candado_datos: modo_seguimiento = True
                            elif "avanza" in cmd:
                                anunciar("Avanzando", "cmd_mov", 2)
                                motor_dron.enviar_deslizamiento(
                                    JOY_DER_X, JOY_DER_Y, JOY_DER_X, JOY_DER_Y - 250, 800)
                            elif "atrás" in cmd:
                                anunciar("Retrocediendo", "cmd_mov", 2)
                                motor_dron.enviar_deslizamiento(
                                    JOY_DER_X, JOY_DER_Y, JOY_DER_X, JOY_DER_Y + 250, 800)
        except Exception as e:
            print(f"⚠️ Error en bucle_voz: {e}. Reintentando en 3 s...")
            time.sleep(3)

def cargar_base_datos_facial():
    global indice_faiss, nombres_bd
    if not os.path.exists(PATH_CARPETA_ROSTROS): return

    ruta_indice  = os.path.join(PATH_CARPETA_ROSTROS, "indice_faiss_v2.bin")
    ruta_nombres = os.path.join(PATH_CARPETA_ROSTROS, "nombres_bd_v2.json")

    if os.path.exists(ruta_indice) and os.path.exists(ruta_nombres):
        indice_faiss = faiss.read_index(ruta_indice)
        with open(ruta_nombres, 'r') as f: nombres_bd = json.load(f)
        print(f"✅ BD facial v2 cargada: {indice_faiss.ntotal} vectores, "
              f"{len(set(nombres_bd))} personas.")
        return

    print("🔄 Construyendo BD facial mejorada...")
    mtcnn_db = MTCNN(keep_all=False, device=torch.device('cpu'), select_largest=True,
                     post_process=False, margin=20)
    transform_emb = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((160, 160)),
        transforms.ToTensor(), transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    vectores_temp, nombres_temp = [], []
    archivos_img = [f for f in os.listdir(PATH_CARPETA_ROSTROS)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    for archivo in archivos_img:
        img_cv = cv2.imread(os.path.join(PATH_CARPETA_ROSTROS, archivo))
        if img_cv is None: continue
        img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        cajas, probs, landmarks = mtcnn_db.detect(img_rgb, landmarks=True)
        nombre = os.path.splitext(archivo)[0].upper()

        if cajas is not None and probs is not None and len(cajas) > 0 and landmarks is not None:  # FIX: probs también debe chequearse
            mejor = int(np.argmax(probs))
            b, lm = cajas[mejor].astype(int), landmarks[mejor]
            recorte, x1, y1 = recortar_con_margen(
                img_cv,
                cx=(b[0] + b[2]) / 2, cy=(b[1] + b[3]) / 2,
                w=b[2] - b[0],        h=b[3] - b[1],
                margen_rel_x=0.2,     margen_rel_y=0.2
            )
            if recorte.size == 0: continue
            lm_adj = lm - np.array([x1, y1], dtype=np.float32)

            # CRÍTICO: mismo pipeline agresivo que en runtime. Si los embeddings
            # de la BD se construyen con un pipeline distinto al de identificación,
            # FAISS comparará representaciones inconsistentes y FacenNet fallará
            # incluso con rostros idénticos. Mantener simetría es obligatorio.
            h_rec, w_rec = recorte.shape[:2]
            if min(h_rec, w_rec) < UMBRAL_LADO_BAJA_RES:
                factor_pre = TARGET_SR / min(h_rec, w_rec)
                recorte = super_resolucion_agresiva(recorte, target_lado=TARGET_SR)
                lm_adj = lm_adj * factor_pre

            alineado = alinear_rostro(recorte, lm_adj)
            if alineado is None: alineado = cv2.resize(recorte, (160, 160), interpolation=cv2.INTER_AREA)
        else:
            alineado = img_cv  # mantener resolución original

        alineado = preprocesar_rostro(alineado, tamano_salida=160)
        for v in aumentar_imagen(alineado):
            t = transform_emb(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(disp_pytorch)
            with torch.no_grad():
                emb = resnet(t).cpu().numpy()[0].astype('float32')
                emb /= (np.linalg.norm(emb) + 1e-8)
            vectores_temp.append(emb)
            nombres_temp.append(nombre)

    if vectores_temp:
        mat = np.array(vectores_temp, dtype='float32')
        indice_faiss.add(mat)
        nombres_bd.extend(nombres_temp)
        faiss.write_index(indice_faiss, ruta_indice)
        with open(ruta_nombres, 'w') as f: json.dump(nombres_bd, f)
        print(f"✅ BD construida: {len(mat)} vectores.")

def cargar_galeria_miniaturas():
    """
    Carga la lista de nombres únicos de personas de la carpeta de rostros para
    la lista clicable del HUD. El nombre se deriva del archivo (igual que en
    cargar_base_datos_facial: nombre = archivo sin extensión, en MAYÚSCULAS),
    así que coincide exactamente con las etiquetas de nombres_bd.

    (Antes cargaba miniaturas de imagen; ahora sólo mostramos el nombre, así que
    no leemos ni redimensionamos imágenes: menos RAM y arranque más rápido.)
    """
    global galeria_miniaturas
    galeria_miniaturas = []
    if not os.path.exists(PATH_CARPETA_ROSTROS):
        return

    vistos = set()
    archivos = sorted(
        f for f in os.listdir(PATH_CARPETA_ROSTROS)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    )
    for archivo in archivos:
        nombre = os.path.splitext(archivo)[0].upper()
        if nombre in vistos:
            continue
        galeria_miniaturas.append({"nombre": nombre})
        vistos.add(nombre)

    print(f"🖼️  Galería para selección: {len(galeria_miniaturas)} personas.")


def bucle_identificacion():
    global nombre_objetivo
    cargar_base_datos_facial()
    cargar_galeria_miniaturas()
    identificador = IdentificadorRobusto(resnet, indice_faiss, nombres_bd, disp_pytorch)

    while not evento_apagado.is_set():
        with candado_datos:
            detectado   = datos_vuelo["detectado"]
            navegando   = nav_estado["navegando"]
            target_bbox = datos_vuelo["target_bbox"]

        if detectado and not navegando:
            success, frame = motor_dron.read()
            if success and frame is not None:
                tx, ty, tw, th = target_bbox
                if tw > 0 and th > 0:
                    recorte, _, _ = recortar_con_margen(frame, tx, ty, tw, th)
                    if recorte.size > 0:
                        with candado_yolo_rostro:
                            res = model_rostro(recorte, conf=0.5, verbose=False)
                        if res[0].boxes:
                            b  = res[0].boxes[0].xyxy[0].cpu().numpy()
                            mx = int((b[2] - b[0]) * 0.2)
                            my = int((b[3] - b[1]) * 0.2)
                            recorte_rostro = recorte[
                                max(0, int(b[1]) - my): min(recorte.shape[0], int(b[3]) + my),
                                max(0, int(b[0]) - mx): min(recorte.shape[1], int(b[2]) + mx)
                            ]
                            if recorte_rostro.shape[0] > 30 and recorte_rostro.shape[1] > 30:
                                with candado_facenet:
                                    nombre = identificador.identificar(recorte_rostro, ia_luz)
                                with candado_datos: nombre_objetivo = nombre
                            # NUEVO: Anunciar a quién acaba de fijar
                                if nombre not in ["BUSCANDO", "DESCONOCIDO", "VACÍO", "MOVIMIENTO"]:
                                    anunciar(f"Objetivo fijado: {nombre}", f"rostro_{nombre}", 15.0)
                        else:
                            with candado_datos: nombre_objetivo = "BUSCANDO"
        else:
            identificador.resetear()
            with candado_datos:
                nombre_objetivo = "STANDBY" if not nav_estado["navegando"] else "NAVEGANDO..."
        time.sleep(0.7)

def detectar_obstaculo(boxes_xywh: np.ndarray, clases: np.ndarray,
                        caja_objetivo: tuple | None, alto: int, ancho: int) -> bool:
    zona_x_min, zona_x_max = ancho * 0.25, ancho * 0.75
    zona_y_min, zona_y_max = alto  * 0.20, alto  * 0.80
    umbral_area = ancho * alto * 0.15

    for i, (cx, cy, w, h) in enumerate(boxes_xywh):
        if not (zona_x_min < cx < zona_x_max and zona_y_min < cy < zona_y_max): continue
        if caja_objetivo is not None and TrackerIoU._iou(caja_objetivo, (cx, cy, w, h)) > 0.4: continue
        if w * h > umbral_area: return True
    return False

def detectar_gesto(keypoints_xy) -> str:
    if keypoints_xy is None or len(keypoints_xy) < 11: return "NADA"

    nariz_y = keypoints_xy[0][1]
    hombro_cam_izq_x, hombro_cam_izq_y = keypoints_xy[5]   # COCO-17 idx 5 = hombro izquierdo
    hombro_cam_der_x, hombro_cam_der_y = keypoints_xy[6]   # COCO-17 idx 6 = hombro derecho
    muneca_cam_izq_x, muneca_cam_izq_y = keypoints_xy[9]   # COCO-17 idx 9 = muñeca izquierda
    muneca_cam_der_x, muneca_cam_der_y = keypoints_xy[10]  # COCO-17 idx 10 = muñeca derecha

    if nariz_y == 0 or hombro_cam_der_y == 0 or hombro_cam_izq_y == 0:
        return "NADA"

    if (muneca_cam_izq_y != 0 and muneca_cam_der_y != 0 and
        muneca_cam_izq_y < nariz_y and muneca_cam_der_y < nariz_y):
        return "DETENER"

    if muneca_cam_der_y != 0 and muneca_cam_der_y < nariz_y:
        if muneca_cam_izq_y == 0 or muneca_cam_izq_y > hombro_cam_izq_y:
            return "SEGUIMIENTO"

    if muneca_cam_izq_y != 0 and muneca_cam_izq_y < nariz_y:
        if muneca_cam_der_y == 0 or muneca_cam_der_y > hombro_cam_der_y:
            return "ATRAS"

    if muneca_cam_izq_y != 0 and muneca_cam_der_y != 0:
        ancho_hombros = abs(hombro_cam_der_x - hombro_cam_izq_x)
        umbral_extension_relativo = ancho_hombros * 0.35
        margen_y = 45
        if (abs(muneca_cam_izq_y - hombro_cam_izq_y) < margen_y and
            abs(muneca_cam_der_y - hombro_cam_der_y) < margen_y):
            if (abs(muneca_cam_izq_x - hombro_cam_izq_x) > umbral_extension_relativo and
                abs(muneca_cam_der_x - hombro_cam_der_x) > umbral_extension_relativo):
                return "AVANZAR"

    return "NADA"


def ejecutar_maniobra_breve(dx, dy, dz, tiempo):
    paso = 0.05
    transcurrido = 0.0
    motor_dron.enviar_joysticks_continuo(dx, dy, dz)
    while transcurrido < tiempo:
        time.sleep(paso)
        transcurrido += paso
        with candado_datos:
            seg_activo = modo_seguimiento
        if seg_activo:
            print("⚠️ Maniobra cancelada: se activó modo seguimiento.")
            break
    motor_dron.liberar_joysticks()

def bucle_telemetria_csv():
    """
    Hilo asíncrono para exportar datos de vuelo a CSV sin bloquear la IA.
    Guarda la telemetría a 10Hz (10 veces por segundo).
    """
    # 1. Crear el archivo y escribir los encabezados de las columnas
    with open(ARCHIVO_TELEMETRIA, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([
            "Timestamp_Seg", "Modo_Auto", "FPS", "Objetivo_Nombre", "Detectado",
            "PID_X_Yaw", "PID_Y_Dist", "PID_Z_Alt",
            "Target_W", "Target_H", "ReID_Score",
            "Accion_Detectada", "Confianza_Accion", "Peligro_Colision"
        ])

    print(f"📈 Log de telemetría física iniciado: {ARCHIVO_TELEMETRIA}")
    tiempo_inicio = time.time()

    while not evento_apagado.is_set():
        # Captura rápida de los datos protegida por el semáforo
        with candado_datos:
            dv  = datos_vuelo.copy()
            seg = modo_seguimiento
            nom = nombre_objetivo
            fps = fps_suavizado

        # Extraer dimensiones de la caja del objetivo
        _, _, cw, ch = dv.get("target_bbox", (0, 0, 0, 0))
        
        # Calcular el tiempo transcurrido desde que arrancó el sistema
        t_transcurrido = round(time.time() - tiempo_inicio, 2)

        # Preparar la fila de datos
        fila = [
            t_transcurrido,                      # Tiempo en segundos (excelente para el Eje X de las gráficas)
            1 if seg else 0,                     # 1 = Auto, 0 = Manual
            fps,
            nom,
            1 if dv.get("detectado", False) else 0,
            dv.get("desp_x", 0),                 # Reacción PID X
            dv.get("desp_y", 0),                 # Reacción PID Y
            dv.get("desp_z", 0),                 # Reacción PID Z
            round(cw, 1), 
            round(ch, 1),
            round(float(dv.get("reid_score", 0.0)), 3),
            dv.get("accion_actual", "DE_PIE"),
            round(float(dv.get("confianza_accion", 0.0)), 2),
            1 if dv.get("peligro_choque", False) else 0
        ]

        # Escribir en el disco de forma segura
        try:
            with open(ARCHIVO_TELEMETRIA, mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(fila)
        except Exception as e:
            # FIX #7: registrar el error en lugar de descartarlo silenciosamente;
            # un fallo de permisos o disco lleno es imposible de diagnosticar con `pass`.
            print(f"⚠️ bucle_telemetria_csv — error al escribir CSV: {e}")

        # Pausar el hilo 0.1 segundos (10 Hz)
        time.sleep(0.1)

def bucle_ia():
    """
    Bucle principal de visión artificial con Re-ID integrado.

    MEJORA 1 — Re-Identificación Espacial-Temporal:
    · Cuando el tracking es estable, ReIdentificadorVisual construye una firma visual
      del objetivo (histograma HSV del torso + proporción h/w).
    · Cuando el objetivo sale del encuadre (frames_sin_det > UMBRAL_REACQUIRE),
      el sistema compara TODOS los candidatos detectados contra esa firma y elige
      el que más se parece, en lugar de simplemente tomar el más grande.
    · El score de Re-ID se expone en datos_vuelo["reid_score"] para el HUD y el dashboard.
    """
    global cajas_ia, cajas_pose, cajas_pose_todas, modo_seguimiento

    UMBRAL_REACQUIRE = 4   # frames perdidos antes de activar Re-ID
    INIT_FRAMES_REID = 10  # frames confirmados mínimos antes de considerar la firma válida

    pid_x   = ControladorPID(0.6, 0.01, 0.8,  VELOCIDAD_MAXIMA, alpha_deriv=0.6)
    pid_y   = ControladorPID(1.2, 0.02, 0.4,  VELOCIDAD_MAXIMA, alpha_deriv=0.4)
    pid_z   = ControladorPID(1.0, 0.01, 0.45, VELOCIDAD_MAXIMA, alpha_deriv=0.4)
    tracker = TrackerIoU()
    reid    = ReIdentificadorVisual()   # <-- MEJORA 1
    registro_tactico = RegistroObjetosEspacial(tiempo_olvido_seg=4.0, umbral_distancia_px=120.0)
    analizador_acc   = AnalizadorAcciones()   # <-- MEJORA 4: Action Recognition

    # MULTI-PERSONA ID: registro de tracks con caché de nombre + identificador
    # single-shot. La identificación de TODAS las personas en pantalla es cara
    # (FaceNet por rostro), así que se ratea: máximo 1 persona por frame de
    # YOLO, y cada track se refresca cada ~10 frames si ya fue identificado.
    registro_personas = RegistroPersonas()
    identificador_rapido = IdentificadorRapido(resnet, indice_faiss, nombres_bd, disp_pytorch)

    tiempo_ultimo_gesto = 0.0
    cooldown_gestos     = 1.5
    tiempo_ultima_pose  = 0.0   # MEJORA 4: pose corre más seguido que el cooldown de gestos
    cooldown_pose       = 0.12  # MEJORA 4: ~8 fps de análisis de acción
    # Motor de pose MULTI-PERSONA (sólo para dibujar esqueletos discretos de
    # todas las personas en pantalla). Es más costoso que la pose del objetivo
    # (corre N inferencias, una por persona), así que va con un cooldown propio
    # más relajado y un tope de personas por frame para no hundir los FPS.
    tiempo_ultima_pose_todas = 0.0
    cooldown_pose_todas      = 0.20   # ~5 fps de actualización de esqueletos
    MAX_PERSONAS_POSE        = 6      # límite duro de esqueletos por frame

    while not evento_apagado.is_set():
        success, frame = motor_dron.read()
        if not success or frame is None:
            time.sleep(0.005)
            continue

        alto, ancho = frame.shape[:2]
        det, desp_x, desp_y, desp_z, t_bbox = False, 0, 0, 0, (0, 0, 0, 0)
        obstaculo_inminente = False
        reid_score_actual   = 0.0
        conf_deteccion_act  = 0.0

        tracker.tick()
        if tracker.necesita_yolo():
            frame_proc = preprocesar_frame_yolo(frame)

            with candado_yolo_persona:
                try:
                    res        = model_persona.predict(frame_proc, conf=0.45, imgsz=640, verbose=False)
                    lista_yolo = list(res)
                except Exception as e:
                    print(f"⚠️ YOLO persona falló: {e}")
                    time.sleep(0.005)
                    continue

            with candado_datos:
                cajas_ia.clear()
                cajas_ia.extend(lista_yolo)

            if lista_yolo[0].boxes and len(lista_yolo[0].boxes) > 0:
                coords_todas = lista_yolo[0].boxes.xywh.cpu().numpy()
                clases       = lista_yolo[0].boxes.cls.cpu().numpy().astype(int)

                # ==========================================
                # NUEVO: Actualizar la memoria del dron
                # ==========================================
                nombres_yolo = model_persona.names
                registro_tactico.actualizar_con_detecciones(coords_todas, clases, nombres_yolo)

                # FIX #8: fusionar los dos bloques `with candado_datos` consecutivos
                # en uno solo para evitar adquirir y liberar el lock dos veces seguidas.
                with candado_datos:
                    # FIX error 9: usar obtener_conteo_frame() (objetos vivos ahora)
                    # en lugar de obtener_resumen() (acumulado histórico), para que
                    # el dashboard y el CSV muestren siempre la misma fuente de datos.
                    datos_vuelo["conteo_objetos"] = registro_tactico.obtener_conteo_frame()
                    caja_obj_actual = datos_vuelo.get("target_bbox") if datos_vuelo.get("detectado") else None
                # ==========================================
                obstaculo_inminente = detectar_obstaculo(coords_todas, clases, caja_obj_actual, alto, ancho)

                idx_p = [i for i, c in enumerate(clases) if c in CLASE_PERSONA_IDX]

                # ====================================================
                # POSE MULTI-PERSONA (solo visual): esqueleto de TODAS
                # ====================================================
                # Corre YOLO-pose sobre cada persona detectada y guarda su
                # esqueleto en cajas_pose_todas, para que el bucle de interfaz
                # dibuje el esqueleto minimalista de cada una. Es independiente
                # del motor de pose del objetivo (que alimenta gestos/acciones):
                # aquí NO tocamos AnalizadorAcciones ni cajas_pose. Va con su
                # propio cooldown y un tope de personas para proteger los FPS.
                ahora_pose_todas = time.time()
                if idx_p and (ahora_pose_todas - tiempo_ultima_pose_todas > cooldown_pose_todas):
                    tiempo_ultima_pose_todas = ahora_pose_todas
                    # Priorizar las personas más grandes (más cercanas / mejor
                    # resolución) si hay más de las que permite el tope.
                    idx_ordenado = sorted(
                        idx_p,
                        key=lambda i: coords_todas[i][2] * coords_todas[i][3],
                        reverse=True
                    )[:MAX_PERSONAS_POSE]

                    esqueletos_frame = []
                    for i in idx_ordenado:
                        bx, by, bw, bh = (float(v) for v in coords_todas[i])
                        recorte_pp, ox, oy = recortar_con_margen(
                            frame_proc, bx, by, bw, bh,
                            margen_rel_x=0.3, margen_rel_y=0.3
                        )
                        if recorte_pp.size == 0:
                            continue
                        with candado_yolo_pose:
                            try:
                                res_pp = model_pose.predict(recorte_pp, conf=0.5, verbose=False)
                            except Exception as e:
                                print(f"⚠️ YOLO pose multi falló: {e}")
                                res_pp = None
                        if res_pp and res_pp[0].keypoints is not None:
                            kpp = res_pp[0].keypoints.xy.cpu().numpy()
                            if len(kpp) > 0:
                                k = kpp[0].copy()
                                # Pasar de coords del recorte a coords del frame
                                vis = (k[:, 0] > 0) | (k[:, 1] > 0)
                                k[vis, 0] += ox
                                k[vis, 1] += oy
                                esqueletos_frame.append(k)

                    with candado_datos:
                        cajas_pose_todas.clear()
                        cajas_pose_todas.extend(esqueletos_frame)
                elif not idx_p:
                    # No hay personas: limpiar para que no queden esqueletos
                    # "fantasma" del frame anterior dibujados sobre nada.
                    with candado_datos:
                        cajas_pose_todas.clear()

                if idx_p:
                    # ====================================================
                    # ID MULTI-PERSONA: asociar tracks + identificar 1/frame
                    # ====================================================
                    # 1. Asociar todas las detecciones de personas con tracks
                    # persistentes (operación barata, solo IoU).
                    dets_personas = [tuple(float(v) for v in coords_todas[i]) for i in idx_p]
                    asociaciones  = registro_personas.asociar(dets_personas)

                    # 2. Elegir UN track candidato para identificar en este
                    # frame. Prioridad: tracks nuevos (sin nombre) > tracks que
                    # cumplieron su cooldown. Si hay varios, el más grande
                    # (más cerca / mejor resolución del rostro = más probable
                    # éxito de FaceNet).
                    candidatos_reid = [
                        (tid, bbox, t) for tid, bbox, t in asociaciones
                        if registro_personas.debe_reidentificar(t)
                        and bbox[2] >= RegistroPersonas.MIN_LADO_ROSTRO_DETEC
                        and bbox[3] >= RegistroPersonas.MIN_LADO_ROSTRO_DETEC
                    ]
                    if candidatos_reid:
                        # Ordenar: primero los que nunca tuvieron nombre, luego
                        # por área descendente (rostros más grandes primero).
                        candidatos_reid.sort(key=lambda x: (
                            0 if x[2]["nombre"] is None else 1,
                            -(x[1][2] * x[1][3])
                        ))
                        tid_reid, bbox_reid, _track_reid = candidatos_reid[0]

                        # Recortar la región de la persona y delegar a YOLO de
                        # rostro + FaceNet rápido. Si falla cualquier paso, el
                        # track queda como "DESCONOCIDO" pero NO se descarta:
                        # se reintentará tras COOLDOWN_DESCONOCIDO frames.
                        recorte_p, off_x, off_y = recortar_con_margen(
                            frame, bbox_reid[0], bbox_reid[1],
                            bbox_reid[2], bbox_reid[3],
                            margen_rel_x=0.10, margen_rel_y=0.05
                        )
                        rostro_bbox_global = None
                        nombre_id, score_id = "DESCONOCIDO", 0.0

                        if recorte_p.size > 0:
                            # YOLO de rostro localiza la cara dentro del recorte
                            # de la persona; reusa el lock dedicado al modelo
                            # de rostro para no chocar con otros consumidores.
                            try:
                                with candado_yolo_rostro:
                                    res_r = model_rostro(recorte_p, conf=0.5, verbose=False)
                            except Exception:
                                res_r = None

                            if res_r and res_r[0].boxes is not None and len(res_r[0].boxes) > 0:
                                br = res_r[0].boxes[0].xyxy[0].cpu().numpy()
                                mxr = int((br[2] - br[0]) * 0.2)
                                myr = int((br[3] - br[1]) * 0.2)
                                ry1 = max(0, int(br[1]) - myr)
                                ry2 = min(recorte_p.shape[0], int(br[3]) + myr)
                                rx1 = max(0, int(br[0]) - mxr)
                                rx2 = min(recorte_p.shape[1], int(br[2]) + mxr)
                                recorte_rostro_multi = recorte_p[ry1:ry2, rx1:rx2]

                                if (recorte_rostro_multi.shape[0] > 30
                                        and recorte_rostro_multi.shape[1] > 30):
                                    # Lock con candado_facenet para no chocar con
                                    # bucle_identificacion (que también usa FaceNet).
                                    with candado_facenet:
                                        try:
                                            nombre_id, score_id = identificador_rapido.identificar_una_vez(
                                                recorte_rostro_multi
                                            )
                                        except Exception as e:
                                            print(f"⚠️ ID rápido falló: {e}")
                                            nombre_id, score_id = "DESCONOCIDO", 0.0

                                    # Coordenadas del rostro en el frame ORIGINAL
                                    # (suma offset del recorte de persona).
                                    rostro_bbox_global = (
                                        off_x + rx1, off_y + ry1,
                                        off_x + rx2, off_y + ry2,
                                    )

                        registro_personas.actualizar_identificacion(
                            tid_reid, nombre_id, score_id, rostro_bbox_global
                        )

                    # 3. Publicar el snapshot para que el HUD pinte etiquetas
                    # sobre TODAS las personas visibles este frame.
                    snap = registro_personas.snapshot()
                    with candado_datos:
                        personas_identificadas.clear()
                        personas_identificadas.extend(snap)
                    # ====================================================
                    # FIN ID MULTI-PERSONA
                    # ====================================================

                    # ====================================================
                    # BÚSQUEDA 360°: ¿está el objetivo de galería en escena?
                    # ====================================================
                    # Si hay una búsqueda activa, solo nos interesa UNA persona:
                    # la que coincide por nombre con el objetivo seleccionado.
                    # Requiere BUSQUEDA_CONFIRMACIONES_REQ frames seguidos con
                    # match para evitar fijar por un falso positivo de FaceNet.
                    with candado_datos:
                        bus_activa = busqueda_estado["activa"]
                        bus_nombre = busqueda_estado["objetivo_nombre"]

                    if bus_activa and bus_nombre:
                        match_bbox = None
                        for p in snap:
                            if p.get("nombre") and p["nombre"].upper() == bus_nombre:
                                match_bbox = p.get("bbox")
                                break

                        if match_bbox is not None:
                            with candado_datos:
                                busqueda_estado["confirmaciones"] += 1
                                confs = busqueda_estado["confirmaciones"]
                                busqueda_estado["bbox_encontrado"] = match_bbox
                        else:
                            with candado_datos:
                                busqueda_estado["confirmaciones"] = 0
                                confs = 0

                        if confs >= BUSQUEDA_CONFIRMACIONES_REQ and match_bbox is not None:
                            # ¡Confirmado! Fijar este bbox como objetivo. bucle_fisico
                            # detectará det=True y cerrará el barrido (encontrado=True).
                            best_i = None
                            # Buscar el índice YOLO cuyo bbox case con el del match
                            mejor_iou, mejor_j = 0.0, -1
                            for j in idx_p:
                                bb = tuple(float(v) for v in coords_todas[j])
                                iou = RegistroPersonas._iou_xywh(bb, tuple(match_bbox))
                                if iou > mejor_iou:
                                    mejor_iou, mejor_j = iou, j
                            if mejor_j >= 0:
                                best_i = mejor_j
                                tracker.resetear()
                                reid.resetear()
                                raw  = tuple(float(v) for v in coords_todas[best_i])
                                caja = tracker.actualizar_con_deteccion(raw)
                                det  = True
                                try:
                                    conf_deteccion_act = float(lista_yolo[0].boxes.conf[best_i].cpu().item())
                                except Exception:
                                    conf_deteccion_act = 0.0
                                reid.tick_confirmado(frame, raw)
                                with candado_datos:
                                    nombre_objetivo = bus_nombre
                                # Saltar la selección estándar: ya tenemos objetivo
                                _salto_seleccion_busqueda = True
                            else:
                                # No se pudo casar el bbox de FaceNet con ninguna
                                # detección YOLO este frame: seguir girando.
                                det = False
                                caja = None
                                _salto_seleccion_busqueda = True
                        else:
                            # Aún buscando / confirmando: NO fijar a nadie todavía.
                            # Dejamos det=False para que bucle_fisico siga girando.
                            det = False
                            caja = None
                            _salto_seleccion_busqueda = True
                    else:
                        _salto_seleccion_busqueda = False

                    seleccion_forzada = False
                    
                    # Si la búsqueda 360° está activa y AÚN no ha confirmado al
                    # objetivo, saltamos toda la selección estándar: no debemos
                    # fijar a ninguna persona "por defecto" mientras barremos.
                    # (Cuando la búsqueda confirma, _salto_seleccion_busqueda es
                    #  True pero det ya viene en True, así que igual saltamos la
                    #  selección estándar pero el objetivo ya quedó fijado arriba.)
                    if not _salto_seleccion_busqueda:
                        # 1. Revisar si el usuario hizo click
                        with candado_datos:
                            click_req = estado_manual.get("click_seleccion")
                            if click_req:
                                estado_manual["click_seleccion"] = None # Consumir el evento

                        # 2. Si hubo click, buscar qué persona fue tocada
                        if click_req:
                            cx_click, cy_click = click_req
                            for i in idx_p:
                                bx, by, bw, bh = coords_todas[i]
                                # Evaluar si el (x,y) del click está dentro de la caja (YOLO usa centro_x, centro_y)
                                if (bx - bw/2) <= cx_click <= (bx + bw/2) and (by - bh/2) <= cy_click <= (by + bh/2):
                                    best_i = i
                                    seleccion_forzada = True

                                    # CRÍTICO: Formatear las memorias de la IA para anclar el nuevo objetivo
                                    tracker.resetear()
                                    reid.resetear()

                                    print("🎯 ¡NUEVO OBJETIVO DESIGNADO MANUALMENTE!")
                                    # Activar el piloto automático instantáneamente al hacer click
                                    with candado_datos:
                                        modo_seguimiento = True
                                    break

                        # 3. Lógica de selección estándar (si no hubo click o si falló la puntería)
                        if not seleccion_forzada:
                            if (tracker.frames_sin_det >= UMBRAL_REACQUIRE
                                    and reid.activo
                                    and reid.frames_confirmados >= INIT_FRAMES_REID):
                                candidatos = [tuple(float(v) for v in coords_todas[i]) for i in idx_p]
                                mejor_reid_idx, reid_score_actual = reid.seleccionar_mejor(frame, candidatos)

                                if mejor_reid_idx >= 0:
                                    best_i = idx_p[mejor_reid_idx]
                                    print(f"🔄 Re-ID: objetivo recuperado (score={reid_score_actual:.2f})")
                                else:
                                    best_i = idx_p[np.argmax(coords_todas[idx_p, 2] * coords_todas[idx_p, 3])]
                            else:
                                best_i = idx_p[np.argmax(coords_todas[idx_p, 2] * coords_todas[idx_p, 3])]

                        # Continuar flujo normal
                        raw  = tuple(float(v) for v in coords_todas[best_i])
                        caja = tracker.actualizar_con_deteccion(raw)
                        det  = True
                        # Capturar confianza del bbox seleccionado
                        try:
                            conf_deteccion_act = float(lista_yolo[0].boxes.conf[best_i].cpu().item())
                        except Exception:
                            conf_deteccion_act = 0.0

                        # Actualizar firma Re-ID cuando el tracking es estable
                        if tracker.frames_sin_det == 0:
                            reid.tick_confirmado(frame, raw)
                    # --------------------------------------------------

                    # El motor de poses sólo corre si hay un objetivo fijado
                    # (det=True y raw definido). Durante el barrido sin confirmar,
                    # det=False, así que el bloque de pose se salta solo.
                    if det and caja is not None:
                        _ejecutar_motor_poses = True
                    else:
                        _ejecutar_motor_poses = False

                    # --- MOTOR DE POSES: GESTOS + ACTION RECOGNITION ---
                    # La pose corre cada ~cooldown_pose seg (más frecuente que el cooldown de gestos)
                    # para alimentar el AnalizadorAcciones con suficientes frames temporales.
                    ahora_pose = time.time()
                    if _ejecutar_motor_poses and ahora_pose - tiempo_ultima_pose > cooldown_pose:
                        tiempo_ultima_pose = ahora_pose
                        px, py, pw, ph = raw
                        recorte_persona, x1, y1 = recortar_con_margen(
                            frame_proc, px, py, pw, ph,
                            margen_rel_x=0.3, margen_rel_y=0.3
                        )

                        if recorte_persona.size > 0:
                            with candado_yolo_pose:
                                try:
                                    res_pose = model_pose.predict(recorte_persona, conf=0.5, verbose=False)
                                except Exception as e:
                                    print(f"⚠️ YOLO pose falló: {e}")
                                    res_pose = None

                            if res_pose and res_pose[0].keypoints is not None:
                                kpts = res_pose[0].keypoints.xy.cpu().numpy()
                                if len(kpts) > 0:
                                    kpts_offset = kpts.copy()
                                    for idx_kpt in range(len(kpts_offset[0])):
                                        if kpts_offset[0][idx_kpt][0] > 0:
                                            kpts_offset[0][idx_kpt][0] += x1
                                            kpts_offset[0][idx_kpt][1] += y1

                                    with candado_datos:
                                        cajas_pose.clear()
                                        cajas_pose.append(kpts_offset[0])
                                        # Contar keypoints visibles (no cero)
                                        datos_vuelo["kpts_count"] = int(np.sum(
                                            (kpts_offset[0][:, 0] != 0) | (kpts_offset[0][:, 1] != 0)
                                        ))

                                    # ── MEJORA 4: Alimentar el analizador de acciones ──────
                                    # FIX #1: usar kpts_offset[0] (coords globales del frame)
                                    # en lugar de kpts[0] (coords locales del recorte).
                                    # Sin esto, la detección de CAYENDO falla porque el Δy
                                    # del centro de masa parece ~0 entre frames recentrados.
                                    analizador_acc.agregar_frame(kpts_offset[0])
                                    accion, conf_acc = analizador_acc.clasificar()
                                    with candado_datos:
                                        datos_vuelo["accion_actual"]   = accion
                                        datos_vuelo["confianza_accion"] = round(conf_acc, 2)
                                    if accion in ("CAYENDO", "ARROJANDO"):
                                        print(f"🚨 [ACCIÓN: {accion}] conf={conf_acc:.2f}")
                                        # NUEVO: Alerta por voz alta prioridad
                                        if conf_acc > 0.65:
                                            anunciar(f"Alerta táctica: {accion}", "accion_critica", 5.0)
                                    # ──────────────────────────────────────────────────────

                                    # ── Detección de gestos (cooldown más largo) ───────────
                                    if ahora_pose - tiempo_ultimo_gesto > cooldown_gestos:
                                        # FIX #5: usar kpts_offset[0] (coordenadas globales del frame)
                                        # en lugar de kpts[0] (coordenadas locales del recorte).
                                        # Con kpts[0] las comparaciones de Y fallan si el recorte
                                        # no empieza en (0,0), lo que provoca gestos no detectados.
                                        gesto = detectar_gesto(kpts_offset[0])
                                        if gesto != "NADA":
                                            print(f"👁️ Gesto detectado: {gesto}")
                                            anunciar(f"Comando visual: {gesto}", "gesto", 3.0)  
                                            tiempo_ultimo_gesto = ahora_pose
                                            with candado_datos:
                                                datos_vuelo["ultimo_gesto"] = gesto
                                                datos_vuelo["tiempo_gesto"] = time.time()

                                            if gesto == "DETENER":
                                                detener_dron()

                                            elif gesto == "SEGUIMIENTO":
                                                pid_x.resetear()
                                                pid_y.resetear()
                                                pid_z.resetear()
                                                with candado_datos: modo_seguimiento = True

                                            else:
                                                with candado_datos:
                                                    seg_snapshot = modo_seguimiento

                                                if gesto == "AVANZAR" and not seg_snapshot:
                                                    threading.Thread(
                                                        target=ejecutar_maniobra_breve,
                                                        args=(0, -200, 0, 0.8),
                                                        daemon=True
                                                    ).start()
                                                elif gesto == "ATRAS" and not seg_snapshot:
                                                    threading.Thread(
                                                        target=ejecutar_maniobra_breve,
                                                        args=(0, 200, 0, 0.8),
                                                        daemon=True
                                                    ).start()
                                    # ──────────────────────────────────────────────────────
                else:
                    # Sin personas detectadas en este frame: dejar que el
                    # RegistroPersonas decaiga sus tracks naturalmente (los
                    # eliminará tras MAX_FRAMES_PERDIDOS frames sin update).
                    # Publicamos el snapshot vacío para que el HUD no muestre
                    # bboxes fantasmas sobre frames donde ya no hay nadie.
                    registro_personas.asociar([])
                    with candado_datos:
                        personas_identificadas.clear()
                    caja = tracker.predecir()
                    if caja is None: tracker.resetear()
                    det = caja is not None
            else:
                caja = tracker.predecir()
                if caja is None: tracker.resetear()
                det = caja is not None
        else:
            caja = tracker.predecir()
            det  = caja is not None
            # Sin detecciones: limpiar los esqueletos multi-persona para que no
            # queden dibujados sobre una escena vacía.
            with candado_datos:
                cajas_pose_todas.clear()
        if det and caja is not None:
            pos_x, pos_y, raw_w, pos_h = caja

            err_x = pos_x - (ancho / 2)
            if abs(err_x) > ZONA_MUERTA_X:
                factor_x = (abs(err_x) / (ancho / 2)) ** 0.7
                entrada_x = math.copysign(factor_x, err_x) * VELOCIDAD_MAXIMA
                desp_x = pid_x.calcular(entrada_x)
            else:
                pid_x.resetear()
                desp_x = 0

            target_h = alto * TARGET_H_RATIO
            err_h    = target_h - pos_h
            if abs(err_h) > ZONA_MUERTA_Z:
                desp_y = -pid_y.calcular((err_h / target_h) * VELOCIDAD_MAXIMA)
                if desp_y > 0: desp_y = min(desp_y, 200)
            else:
                pid_y.resetear()
                desp_y = 0

            tope_caja_y     = pos_y - (pos_h / 2)
            centro_rostro_y = tope_caja_y + (pos_h * 0.12)
            target_rostro   = alto * TARGET_ROSTRO_RATIO
            err_y  = centro_rostro_y - target_rostro
            if abs(err_y) > ZONA_MUERTA_Y:
                desp_z = pid_z.calcular((err_y / target_rostro) * VELOCIDAD_MAXIMA)
            else:
                pid_z.resetear()
                desp_z = 0

            t_bbox = (pos_x, pos_y, raw_w, pos_h)

            # ==========================================
            # NUEVO: ELIMINAR ESQUELETO FANTASMA
            # Si el tracker está prediciendo "a ciegas" por más de 2 frames,
            # limpiamos los puntos amarillos inmediatamente.
            # ==========================================
            if tracker.frames_sin_det > 2:
                with candado_datos:
                    cajas_pose.clear()
                    
        else:
            with candado_datos:
                cajas_pose.clear()
            analizador_acc.resetear()   # MEJORA 4: limpiar buffer temporal al perder objetivo

        # Estimar distancia al objetivo por tamaño del bbox (persona ~1.7m real)
        # Heurística: dist_m ≈ (1.7 * focal_px) / bbox_height_px  (focal ~0.75*alto)
        _dist_m = 0.0
        _vel_tx, _vel_ty = 0.0, 0.0
        _frames_perd = tracker.frames_sin_det
        if det and t_bbox[3] > 5:
            focal_approx = alto * 0.75
            _dist_m = round((1.7 * focal_approx) / max(1.0, float(t_bbox[3])), 1)
            # Velocidad del objetivo como magnitud del vector de corrección PID
            _vel_tx = round(abs(desp_x) / max(1, VELOCIDAD_MAXIMA) * 100, 1)
            _vel_ty = round(abs(desp_z) / max(1, VELOCIDAD_MAXIMA) * 100, 1)

        with candado_datos:
            # Si se detecta por primera vez, marcar inicio del tracking
            if det and not datos_vuelo.get("detectado", False):
                datos_vuelo["tiempo_tracking_inicio"] = time.time()

            datos_vuelo.update({
                "detectado": det, "desp_x": desp_x, "desp_y": desp_y, "desp_z": desp_z,
                "target_bbox": t_bbox, "peligro_choque": obstaculo_inminente,
                "reid_score": reid_score_actual,
                "reid_activo": reid.activo,
                "conf_deteccion": round(conf_deteccion_act, 2),
                "dist_estimada_m": _dist_m,
                "vel_target_x": _vel_tx,
                "vel_target_y": _vel_ty,
                "frames_perdidos": _frames_perd,
            })


# ==========================================
# 9. MOTORES FÍSICOS
# ==========================================
def bucle_fisico():
    while not evento_apagado.is_set():
        with candado_datos:
            a_seg  = modo_seguimiento
            det    = datos_vuelo["detectado"]
            dx, dy, dz = datos_vuelo["desp_x"], datos_vuelo["desp_y"], datos_vuelo.get("desp_z", 0)
            nav    = nav_estado["navegando"]
            a_man  = estado_manual["activo"]
            cx, cy = estado_manual["centro_x"], estado_manual["centro_y"]
            d_x, d_y = estado_manual["destino_x"], estado_manual["destino_y"]
            peligro = datos_vuelo.get("peligro_choque", False)
            buscando = busqueda_estado["activa"]

        if nav:
            time.sleep(0.1)
        elif buscando:
            # ── MODO BÚSQUEDA 360° ────────────────────────────────────────
            # Prioridad sobre el seguimiento normal. El dron gira sobre su eje
            # (yaw) integrando los grados girados por tiempo transcurrido.
            with candado_datos:
                t_ini_bus = busqueda_estado["t_inicio"]
            if time.time() - t_ini_bus > BUSQUEDA_TIMEOUT_SEG:
                # Salvaguarda: la búsqueda lleva demasiado tiempo (p. ej. frenada
                # por un obstáculo persistente). Abortar a manual por seguridad.
                _finalizar_busqueda(encontrado=False)
            elif det:
                # bucle_ia ya confirmó al objetivo de galería → fijarlo y salir
                # del barrido. El flujo PID normal (rama 'a_seg and det') tomará
                # el control en las siguientes iteraciones.
                _finalizar_busqueda(encontrado=True)
            elif peligro:
                # Seguridad: si aparece obstáculo durante el giro, frenamos el
                # barrido para no rotar contra algo. Esperamos a que se despeje.
                motor_dron.liberar_joysticks()
                time.sleep(0.1)
            else:
                ahora = time.time()
                with candado_datos:
                    dt = ahora - busqueda_estado["t_ultimo_tick"]
                    busqueda_estado["t_ultimo_tick"] = ahora
                    busqueda_estado["yaw_acumulado"] += BUSQUEDA_VEL_YAW_GRADOS_SEG * dt
                    completado = busqueda_estado["yaw_acumulado"] >= BUSQUEDA_GRADOS_TOTAL
                if completado:
                    _finalizar_busqueda(encontrado=False)   # → vuelve a manual
                else:
                    # Giro continuo: dx = yaw (joystick izq horizontal).
                    motor_dron.enviar_joysticks_continuo(BUSQUEDA_POTENCIA_YAW, 0, 0)
                    time.sleep(0.05)
        elif a_seg and peligro:
            # FIX 3: se eliminaron los enviar_toque() adicionales que seguían a
            # liberar_joysticks(). Cada enviar_toque envía ACTION_DOWN+ACTION_UP
            # sobre el joystick, generando un micro-impulso físico justo cuando
            # el sistema intenta frenar. Solo liberar es suficiente.
            motor_dron.liberar_joysticks()
            time.sleep(0.1)
        elif a_seg and det:
            if dx != 0 or dy != 0 or dz != 0: motor_dron.enviar_joysticks_continuo(dx, dy, dz)
            else: motor_dron.liberar_joysticks()
            time.sleep(0.05)
        elif a_seg and not det:
            motor_dron.liberar_joysticks()
            time.sleep(0.05)
        elif not a_seg and a_man:
            motor_dron.enviar_deslizamiento(cx, cy, d_x, d_y, TIEMPO_SWIPE_MS)
            time.sleep((TIEMPO_SWIPE_MS / 1000) + 0.005)
        else:
            time.sleep(0.01)

def perro_guardian():
    global modo_seguimiento
    while not evento_apagado.is_set():
        # Si estamos en modo sin teléfono, intentamos reconectar periódicamente
        # para detectar cuando se conecta un dispositivo
        if motor_dron.sin_telefono:
            print("🔍 Perro guardián: buscando dispositivo Android...")
            exito = motor_dron.conectar()
            if exito:
                print("✅ Dispositivo detectado — saliendo del modo SIN TELÉFONO.")
        elif motor_dron.cliente is None or not motor_dron.cliente.alive:
            print("⚠️ Conexión perdida. Reconectando...")
            with candado_datos:
                estado_manual["activo"] = False
                modo_seguimiento        = False
            motor_dron.conectar()
        time.sleep(2)


# ==========================================
# 10. INTERFAZ GRÁFICA OPENCV  ── DISEÑO HUD TÁCTICO v3
#     Estética: terminal de comando aeroespacial — negro profundo,
#     verde fosfórico como color primario, ámbar para alertas,
#     rojo de emergencia. Geometría rectilínea con cortes en diagonal
#     en esquinas clave (estilo "chamfered"). Panel inferior con
#     tarjetas de datos separadas por líneas de un píxel de alto
#     contraste. El video lleva viñeta fuerte + escanlines finas
#     para sensación de monitor CRT.
# ==========================================

# ── Paleta global (BGR) ─────────────────────────────────────────────────────
# ── Paleta global del HUD militar retro (BGR) ───────────────────────────────
# Trasplantada desde la versión "táctico militar retro": azul profundo de
# fondo, cyan/ámbar de acento, verde de confirmación, rojo de alerta. (Esta
# paleta es independiente de PAL[], que sigue usándose en las pantallas de
# estado PIL como _pantalla_estado.)
_C = {
    "fondo"      : (6,  10,  16),
    "fondo2"     : (11, 18,  28),
    "borde"      : (22, 42,  68),
    "borde_act"  : (40, 100, 180),
    "acento"     : (200, 188, 56),   # amarillo ámbar
    "acento2"    : (56,  188, 200),  # cyan
    "verde"      : (60,  230, 120),
    "rojo"       : (40,  40,  230),
    "naranja"    : (40,  160, 255),
    "morado"     : (200, 80,  240),
    "texto"      : (210, 225, 240),
    "muted"      : (80,  110, 145),
    "negro"      : (0,   0,   0),
}
_F  = cv2.FONT_HERSHEY_SIMPLEX
_FM = cv2.FONT_HERSHEY_COMPLEX_SMALL  # más nítida para valores numéricos
_FS = cv2.FONT_HERSHEY_DUPLEX


# ═══════════════════════════════════════════════════════════════════════════
# TIPOGRAFÍA PROFESIONAL CON PIL
# ───────────────────────────────────────────────────────────────────────────
# OpenCV usa fuentes Hershey vectoriales (estilo años 90 sin antialiasing
# real). Para una interfaz profesional rendereamos TrueType (DejaVu Sans /
# Liberation Sans, similares a Helvetica) vía PIL en la región donde va el
# texto y la pegamos de vuelta al frame BGR. Es ~3x más lento que cv2.putText
# pero el impacto visual justifica el coste porque solo se hace en chips
# pequeños, no en cada píxel.
# ═══════════════════════════════════════════════════════════════════════════

# Rutas candidatas a fuentes; la primera que exista se usa. Sistema-agnóstico.
_RUTAS_FUENTES_REG = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/Library/Fonts/Arial.ttf",                       # macOS
    "/System/Library/Fonts/Helvetica.ttc",            # macOS
    "C:/Windows/Fonts/segoeui.ttf",                   # Windows
    "C:/Windows/Fonts/arial.ttf",                     # Windows
]
_RUTAS_FUENTES_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def _resolver_ruta_fuente(rutas: list[str]) -> str | None:
    for ruta in rutas:
        if os.path.exists(ruta):
            return ruta
    return None


_RUTA_REG  = _resolver_ruta_fuente(_RUTAS_FUENTES_REG)
_RUTA_BOLD = _resolver_ruta_fuente(_RUTAS_FUENTES_BOLD) or _RUTA_REG

# Caché LRU manual: (tamaño_px, peso) → ImageFont. Crear ImageFont es caro
# (~5ms en Linux); cachearlo reduce el coste por chip a microsegundos.
_cache_fuentes: dict[tuple[int, str], "ImageFont.FreeTypeFont"] = {}


def _obtener_fuente(tamano_px: int, peso: str = "regular") -> "ImageFont.FreeTypeFont | None":
    """Devuelve ImageFont cacheado. Si PIL/fuente no disponibles, None → fallback a cv2."""
    if _RUTA_REG is None:
        return None
    clave = (tamano_px, peso)
    if clave in _cache_fuentes:
        return _cache_fuentes[clave]
    try:
        ruta = _RUTA_BOLD if peso == "bold" else _RUTA_REG
        f = ImageFont.truetype(ruta, tamano_px)
        _cache_fuentes[clave] = f
        return f
    except Exception:
        return None


def _medir_texto_pil(texto: str, tamano_px: int, peso: str = "regular") -> tuple[int, int]:
    """
    Devuelve (ancho, alto) en píxeles, INCLUYENDO el margen de seguridad
    que añade _dibujar_texto. Crucial mantener simetría con _dibujar_texto
    para que los chips de fondo tengan el ancho correcto y el texto no
    quede recortado al final.

    Nota PIL: bbox[1] suele ser >0 (espacio arriba del texto = ascent reservado).
    El alto que devolvemos incluye ese ascent + descenders + un pequeño margen,
    para que el alto del parche sea siempre suficiente para mostrar la fuente
    completa, no solo el bounding box estricto del texto dibujado.
    """
    f = _obtener_fuente(tamano_px, peso)
    if f is None:
        escala = tamano_px / 24.0
        (w, h), _ = cv2.getTextSize(texto, _FM, escala, 1)
        return w, h
    try:
        bbox = f.getbbox(texto)
        # Ancho: bbox + 4 px de margen lateral
        w = (bbox[2] - bbox[0]) + 4
        # Alto: bbox[3] (final del texto) + bbox[1] (ascent superior) + 2
        # margen. Así garantizamos espacio para descenders en cualquier carácter,
        # incluso si la palabra actual no los tiene (cache amistoso).
        h = bbox[3] + bbox[1] + 2
        # Nunca devolver dimensión nula (texto vacío o métrica degenerada):
        # Image.new con lado 0 y algunos renders de FreeType fallan con ello.
        return max(1, w), max(1, h)
    except Exception:
        return max(1, len(texto) * tamano_px // 2), max(1, tamano_px)


def _dibujar_texto(img_bgr: np.ndarray, texto: str, pos: tuple[int, int],
                    tamano_px: int, color_bgr: tuple[int, int, int],
                    peso: str = "regular", alpha: float = 1.0) -> tuple[int, int]:
    """
    Dibuja texto con PIL (antialiasing real) sobre img_bgr en posición (x, y)
    donde y es el TOP del texto. Devuelve (ancho, alto) usado.

    Crítico: el parche se crea EN EL MISMO TAMAÑO que retorna _medir_texto_pil
    para que los chips de fondo encajen exactamente, y el texto se dibuja en
    (1, 0) — un solo pixel a la derecha para que el primer pixel del bbox no
    se corte por el slicing posterior, pero sin desplazar verticalmente.
    """
    f = _obtener_fuente(tamano_px, peso)
    if f is None:
        escala = tamano_px / 24.0
        (tw, th), _ = cv2.getTextSize(texto, _FM, escala, 1)
        cv2.putText(img_bgr, texto, (pos[0], pos[1] + th),
                    _FM, escala, color_bgr, 1, cv2.LINE_AA)
        return tw, th

    x, y = pos
    ancho_img, alto_img = img_bgr.shape[1], img_bgr.shape[0]
    tw, th = _medir_texto_pil(texto, tamano_px, peso)

    # Guarda: si la medición devolvió una dimensión nula, no hay nada que
    # dibujar (texto vacío o tamaño degenerado). Evita Image.new con lado 0.
    if tw <= 0 or th <= 0:
        return 0, 0
    if x >= ancho_img or y >= alto_img: return 0, 0
    x0 = max(0, x); y0 = max(0, y)
    x1 = min(ancho_img, x + tw); y1 = min(alto_img, y + th)
    if x1 <= x0 or y1 <= y0: return 0, 0

    # Parche RGBA del tamaño EXACTO retornado por _medir_texto_pil
    rgb = (color_bgr[2], color_bgr[1], color_bgr[0], int(255 * alpha))
    try:
        parche = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        draw = ImageDraw.Draw(parche)
        # Dibujamos en (0, 0): PIL reserva su propio ascent interno con bbox[1],
        # así que el texto aparece en su posición natural. El alto del parche
        # (h = bbox[3] + bbox[1] + 2) garantiza que cabe TODO incluyendo descenders.
        draw.text((0, 0), texto, font=f, fill=rgb)
    except Exception:
        # Algunas combinaciones fuente/tamaño disparan errores internos de
        # FreeType (p. ej. 'division by zero' a tamaños diminutos). En ese caso
        # caemos a cv2.putText para no tumbar todo el render del HUD.
        escala = max(0.3, tamano_px / 24.0)
        (cw, ch), _ = cv2.getTextSize(texto, _FM, escala, 1)
        cv2.putText(img_bgr, texto, (x, y + ch), _FM, escala,
                    color_bgr, 1, cv2.LINE_AA)
        return cw, ch

    parche_visible = np.asarray(parche)[(y0 - y):(y0 - y) + (y1 - y0),
                                          (x0 - x):(x0 - x) + (x1 - x0)]
    if parche_visible.size == 0: return tw, th
    a = parche_visible[:, :, 3:4].astype(np.float32) / 255.0
    rgb_parche = parche_visible[:, :, :3][:, :, ::-1]
    region = img_bgr[y0:y1, x0:x1].astype(np.float32)
    img_bgr[y0:y1, x0:x1] = (region * (1 - a) + rgb_parche.astype(np.float32) * a).astype(np.uint8)
    return tw, th


# ═══════════════════════════════════════════════════════════════════════════
# PALETA PROFESIONAL — negro puro con acentos cian/blanco (estilo Apple/Tesla)
# ═══════════════════════════════════════════════════════════════════════════
# Formato BGR. Los nombres son semánticos, no descriptivos: facilita cambiar
# la paleta global sin tocar las funciones de dibujo.
PAL = {
    "fondo":         (0, 0, 0),            # negro puro para chips
    "texto":         (255, 255, 255),      # blanco puro (texto primario)
    "texto_sec":     (180, 180, 180),      # gris claro (texto secundario)
    "texto_dim":     (120, 120, 120),      # gris medio (labels, metadatos)
    "acento":        (255, 200, 100),      # cian claro (el azul de Tesla/Apple)
    "acento_sec":    (220, 170, 80),       # cian más oscuro para detalles
    "ok":            (140, 220, 140),      # verde suave (confirmación)
    "warn":          (100, 200, 255),      # ámbar suave (atención)
    "alerta":        (80, 80, 240),        # rojo (peligro)
    "linea_dim":     (60, 60, 60),         # gris oscuro (líneas guía)
}

# ── SISTEMA DE DISEÑO TÁCTICO/AERONÁUTICO ───────────────────────────────────
# Un HUD profesional se siente coherente porque TODO se alinea a la misma
# rejilla y comparte alturas, paddings y márgenes. Estas constantes son la
# única fuente de verdad: cambiar UI["chip_h"] reajusta toda la interfaz.
#
# Filosofía mono-acento: el cian (PAL["acento"]) se RESERVA para lo activo /
# seleccionado / en foco. El estado normal vive en blanco+grises. Así el ojo
# sabe instantáneamente "dónde está la acción". Verde = confirmado/bloqueado,
# rojo = peligro. Nada más usa color.
UI = {
    "u":            4,     # unidad base del grid (todo es múltiplo de esto)
    "margen":       16,    # margen exterior contra los bordes del video (4u)
    "gap":          8,     # separación entre chips contiguos (2u)
    "chip_h":       28,    # ALTURA CANÓNICA de chip/fila (7u) — todo se alinea a esto
    "chip_pad_x":   10,    # padding horizontal interno de chip
    "radio_tick":   3,     # radio del punto indicador de actividad
    "linea":        1,     # grosor de líneas finas (rejilla, separadores)
    "label_px":     9,     # tamaño de labels/metadatos (texto_dim)
    "valor_px":     14,    # tamaño de valores numéricos destacados
    "texto_px":     12,    # tamaño de texto estándar
    "alpha_panel":  0.72,  # opacidad de fondos de panel (consistente en todos)
}


# ── Primitivas profesionales ───────────────────────────────────────────────

def _panel_tactico(img, x1, y1, x2, y2, alpha=None, borde=False,
                   color_borde=None, acento_izq=None):
    """
    Fondo de panel táctico unificado: negro semitransparente con opacidad
    consistente, opcional borde fino de rejilla y opcional barra de acento a
    la izquierda (estilo Material/aeronáutico). Centraliza el look de TODOS
    los paneles para que ninguno desentone.
    """
    if alpha is None:
        alpha = UI["alpha_panel"]
    _blend_region(img, x1, y1, x2, y2, PAL["fondo"], alpha=alpha)
    if borde:
        c = color_borde if color_borde is not None else PAL["linea_dim"]
        cv2.rectangle(img, (x1, y1), (x2, y2), c, UI["linea"], cv2.LINE_AA)
    if acento_izq is not None:
        cv2.line(img, (x1, y1 + 3), (x1, y2 - 3), acento_izq, 2, cv2.LINE_AA)


def _label_valor(img, x, y, label, valor, color_valor=None,
                 label_px=None, valor_px=None):
    """
    Dibuja un par 'LABEL  valor' alineado a una baseline común, con el label
    pequeño y atenuado y el valor destacado. Patrón repetido en toda la barra
    de estado. Devuelve el ancho total consumido (para encadenar).
    """
    if color_valor is None:
        color_valor = PAL["texto"]
    label_px = label_px or UI["label_px"]
    valor_px = valor_px or UI["valor_px"]
    tw_l, th_l = _medir_texto_pil(label, label_px, "regular")
    # Label arriba-alineado para que ambos compartan la línea base inferior
    _dibujar_texto(img, label, (x, y + (valor_px - label_px)),
                   label_px, PAL["texto_dim"], peso="regular")
    vx = x + tw_l + 6
    tw_v, _ = _medir_texto_pil(valor, valor_px, "bold")
    _dibujar_texto(img, valor, (vx, y - 2), valor_px, color_valor, peso="bold")
    return (vx + tw_v) - x


def _pantalla_estado(W, H, titulo, subtitulo="", color_acento=None,
                     spinner_fase=None, marca=True):
    """
    Pantalla de estado a página completa (sin enlace, reconectando, iniciando…).
    Diseñada para que un fallo durante la demo se vea INTENCIONAL y controlado
    en vez de roto: fondo negro, marca de producto, mensaje centrado y un
    indicador de actividad opcional. Devuelve el frame BGR listo para mostrar.

    spinner_fase: si se pasa (float creciente), dibuja un arco giratorio que
    comunica "el sistema sigue vivo y trabajando".
    """
    if color_acento is None:
        color_acento = PAL["acento"]
    img = np.zeros((H, W, 3), dtype=np.uint8)
    cx, cy = W // 2, H // 2

    # Retícula tenue de fondo (textura técnica, no vacío plano)
    paso = 64
    for gx in range(0, W, paso):
        cv2.line(img, (gx, 0), (gx, H), (14, 14, 14), 1, cv2.LINE_AA)
    for gy in range(0, H, paso):
        cv2.line(img, (0, gy), (W, gy), (14, 14, 14), 1, cv2.LINE_AA)

    # Glifo de retícula central (anillo + cruz) con spinner opcional
    r = 34
    cv2.circle(img, (cx, cy - 36), r, PAL["linea_dim"], 1, cv2.LINE_AA)
    cv2.line(img, (cx - 12, cy - 36), (cx + 12, cy - 36), color_acento, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 48), (cx, cy - 24), color_acento, 1, cv2.LINE_AA)
    if spinner_fase is not None:
        import math
        ang0 = (spinner_fase * 180) % 360
        cv2.ellipse(img, (cx, cy - 36), (r, r), 0, ang0, ang0 + 90,
                    color_acento, 2, cv2.LINE_AA)

    # Título y subtítulo centrados
    tw_t, _ = _medir_texto_pil(titulo, 22, "bold")
    _dibujar_texto(img, titulo, (cx - tw_t // 2, cy + 14), 22,
                   PAL["texto"], peso="bold")
    if subtitulo:
        tw_s, _ = _medir_texto_pil(subtitulo, 12, "regular")
        _dibujar_texto(img, subtitulo, (cx - tw_s // 2, cy + 46), 12,
                       PAL["texto_dim"], peso="regular")

    # Marca de producto abajo-centro
    if marca:
        marca_txt = f"{PRODUCTO_NOMBRE}  ·  {PRODUCTO_TAGLINE}"
        tw_m, _ = _medir_texto_pil(marca_txt, 10, "bold")
        _dibujar_texto(img, marca_txt, (cx - tw_m // 2, H - 40), 10,
                       PAL["texto_dim"], peso="bold")
    return img

def _corner_brackets(img, x1: int, y1: int, x2: int, y2: int,
                     color: tuple, grosor: int = 2, largo: int = 18) -> None:
    """
    Dibuja sólo las 4 esquinas en L del rectángulo, estilo cinemático/cámara
    profesional. Más elegante que un rectángulo completo y no oculta detalle
    del rostro/objeto dentro. 'largo' es la longitud de cada brazo de la L.
    """
    l = max(6, min(largo, (x2 - x1) // 3, (y2 - y1) // 3))
    # Esquina superior izquierda
    cv2.line(img, (x1, y1), (x1 + l, y1), color, grosor, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + l), color, grosor, cv2.LINE_AA)
    # Esquina superior derecha
    cv2.line(img, (x2, y1), (x2 - l, y1), color, grosor, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + l), color, grosor, cv2.LINE_AA)
    # Esquina inferior izquierda
    cv2.line(img, (x1, y2), (x1 + l, y2), color, grosor, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - l), color, grosor, cv2.LINE_AA)
    # Esquina inferior derecha
    cv2.line(img, (x2, y2), (x2 - l, y2), color, grosor, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - l), color, grosor, cv2.LINE_AA)


def _barra_confianza(img, x: int, y: int, ancho: int, score: float,
                     color_lleno: tuple, color_fondo: tuple = None,
                     alto: int = 2) -> None:
    """
    Barra horizontal fina mostrando confianza [0..1]. Comunica incertidumbre
    de forma más rica que solo color: una barra al 55% es claramente distinta
    de una al 95% aunque ambas sean 'verde'. Estilo Apple Health/Tesla UI.
    """
    score = max(0.0, min(1.0, score))
    if color_fondo is None:
        color_fondo = PAL["linea_dim"]
    # Fondo de la barra (siempre se ve, indica el rango total)
    cv2.rectangle(img, (x, y), (x + ancho, y + alto), color_fondo, -1, cv2.LINE_AA)
    # Relleno proporcional
    w_lleno = int(ancho * score)
    if w_lleno > 0:
        cv2.rectangle(img, (x, y), (x + w_lleno, y + alto), color_lleno, -1, cv2.LINE_AA)


def _chip_pro(img, x: int, y: int, texto: str, tamano: int = 13,
              color_txt: tuple = None, peso: str = "regular",
              padding_x: int = 8, padding_y: int = 5,
              alpha_fondo: float = 0.65) -> tuple[int, int, int, int]:
    """
    Chip de texto profesional: fondo negro semi-transparente con padding
    consistente. Devuelve el bbox (x1, y1, x2, y2) para encadenar chips.
    """
    if color_txt is None:
        color_txt = PAL["texto"]
    tw, th = _medir_texto_pil(texto, tamano, peso)
    x2 = x + tw + padding_x * 2
    y2 = y + th + padding_y * 2
    _blend_region(img, x, y, x2, y2, PAL["fondo"], alpha=alpha_fondo)
    _dibujar_texto(img, texto, (x + padding_x, y + padding_y),
                   tamano, color_txt, peso=peso)
    return x, y, x2, y2


# ═══════════════════════════════════════════════════════════════════════════
# SUAVIZADO TEMPORAL DEL HUD
# ───────────────────────────────────────────────────────────────────────────
# Sin esto, las etiquetas aparecen/desaparecen "popeando" cuando una persona
# entra/sale del frame por un instante o cuando la identificación cambia
# entre frames. Mantenemos un estado de UI separado del estado de detección,
# con un alpha que sube/baja por frame.
# ═══════════════════════════════════════════════════════════════════════════

class SuavizadoUI:
    """Mantiene un 'alpha' por track_id para fade in/out suave del HUD."""
    VELOCIDAD_FADE_IN  = 0.25   # frames hasta alpha=1 ≈ 4 frames (rápido)
    VELOCIDAD_FADE_OUT = 0.12   # frames hasta alpha=0 ≈ 8 frames (más suave)

    def __init__(self):
        self.alpha_persona: dict[int, float] = {}     # track_id → alpha [0,1]
        self.bbox_suave: dict[int, tuple] = {}        # track_id → bbox interpolado
        self.alpha_objetivo: float = 0.0
        self.alpha_gesto: float = 0.0
        self.alpha_alerta: float = 0.0

    @staticmethod
    def _lerp(a: float, b: float, t: float) -> float:
        return a + (b - a) * t

    def actualizar_personas(self, personas_actuales: list[dict]) -> list[dict]:
        """
        Recibe el snapshot actual de RegistroPersonas, devuelve una lista
        enriquecida con 'alpha' y bbox suavizado. También incluye personas
        que están en fade-out (ya no detectadas pero con alpha>0).
        """
        ids_actuales = {p["id"] for p in personas_actuales}
        resultado = []

        # Fade-in / update de las visibles
        for p in personas_actuales:
            tid = p["id"]
            a_prev = self.alpha_persona.get(tid, 0.0)
            a_new  = min(1.0, a_prev + self.VELOCIDAD_FADE_IN)
            self.alpha_persona[tid] = a_new

            # Suavizar bbox para evitar saltos (efecto "tracking smooth")
            bbox_prev = self.bbox_suave.get(tid)
            bbox_cur  = tuple(p["bbox"])
            if bbox_prev is None:
                self.bbox_suave[tid] = bbox_cur
                bbox_smooth = bbox_cur
            else:
                # Lerp con factor 0.35: ~70% del bbox nuevo en 3 frames
                bbox_smooth = tuple(self._lerp(a, b, 0.35)
                                    for a, b in zip(bbox_prev, bbox_cur))
                self.bbox_suave[tid] = bbox_smooth

            p2 = dict(p)
            p2["alpha"] = a_new
            p2["bbox"]  = bbox_smooth
            resultado.append(p2)

        # Fade-out de los que ya no están
        a_eliminar = []
        for tid, a in list(self.alpha_persona.items()):
            if tid not in ids_actuales:
                a_new = a - self.VELOCIDAD_FADE_OUT
                if a_new <= 0.01:
                    a_eliminar.append(tid)
                else:
                    self.alpha_persona[tid] = a_new
                    # Mantener el último bbox conocido para que el fade-out se
                    # vea en su posición real, no salte
                    bbox_ult = self.bbox_suave.get(tid)
                    if bbox_ult is not None:
                        resultado.append({
                            "id": tid, "bbox": bbox_ult,
                            "nombre": "...", "score": 0.0,
                            "rostro_bbox": None, "alpha": a_new,
                        })
        for tid in a_eliminar:
            del self.alpha_persona[tid]
            self.bbox_suave.pop(tid, None)

        return resultado

    def actualizar_flag(self, nombre_flag: str, presente: bool) -> float:
        """Fade in/out genérico para alertas/gestos/objetivo."""
        atr = f"alpha_{nombre_flag}"
        actual = getattr(self, atr, 0.0)
        if presente:
            nuevo = min(1.0, actual + self.VELOCIDAD_FADE_IN)
        else:
            nuevo = max(0.0, actual - self.VELOCIDAD_FADE_OUT)
        setattr(self, atr, nuevo)
        return nuevo


# Instancia global del suavizador. Una sola, vive entre frames.
_ui_smooth = SuavizadoUI()



# ── Primitivas de dibujo ────────────────────────────────────────────────────

def _rect_redondeado(img, pt1, pt2, color, grosor, radio=6):
    """Rectángulo con esquinas 'redondeadas' usando arcos de círculo."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radio, (x2 - x1) // 2, (y2 - y1) // 2)
    if grosor < 0:  # relleno
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in [(x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)]:
            cv2.circle(img, (cx, cy), r, color, -1)
    else:
        cv2.line(img, (x1+r, y1), (x2-r, y1), color, grosor)
        cv2.line(img, (x1+r, y2), (x2-r, y2), color, grosor)
        cv2.line(img, (x1, y1+r), (x1, y2-r), color, grosor)
        cv2.line(img, (x2, y1+r), (x2, y2-r), color, grosor)
        for ang, cx, cy in [(180, x1+r, y1+r), (270, x2-r, y1+r),
                             (90,  x1+r, y2-r), (0,   x2-r, y2-r)]:
            cv2.ellipse(img, (cx, cy), (r, r), 0, ang, ang+90, color, grosor)


def _blend_region(canvas, x1, y1, x2, y2, color, alpha=0.5):
    """Rellena una región con transparencia alfa."""
    region = canvas[y1:y2, x1:x2]
    if region.size == 0: return
    overlay = np.full_like(region, color)
    cv2.addWeighted(overlay, alpha, region, 1.0 - alpha, 0, region)


def _linea_con_tick(canvas, x1, y, x2, color, tick_h=3):
    """Línea horizontal con pequeñas marcas verticales en los extremos."""
    cv2.line(canvas, (x1, y), (x2, y), color, 1, cv2.LINE_AA)
    cv2.line(canvas, (x1, y-tick_h), (x1, y+tick_h), color, 1)
    cv2.line(canvas, (x2, y-tick_h), (x2, y+tick_h), color, 1)


def _barra_glow(canvas, x, y, ancho, alto, val_0_1, color, etiqueta="", glow=True):
    """Barra de progreso con efecto 'glow' sutil y esquinas redondeadas."""
    _rect_redondeado(canvas, (x, y), (x+ancho, y+alto), _C["fondo2"], -1, 3)
    _rect_redondeado(canvas, (x, y), (x+ancho, y+alto), _C["borde"],   1, 3)
    fill = max(0, int(np.clip(val_0_1, 0.0, 1.0) * ancho))
    if fill > 2:
        _rect_redondeado(canvas, (x, y), (x+fill, y+alto), color, -1, 3)
        if glow and fill > 4:
            # destello en el borde derecho del fill
            bx = x + fill
            gw = min(6, fill)
            alpha_strip = canvas[y:y+alto, max(x, bx-gw):bx].astype(np.float32)
            white = np.array(color, dtype=np.float32)
            blend = np.clip(alpha_strip * 0.5 + white * 0.5, 0, 255).astype(np.uint8)
            canvas[y:y+alto, max(x, bx-gw):bx] = blend
    if etiqueta:
        cv2.putText(canvas, etiqueta, (x+ancho+5, y+alto-1),
                    _F, 0.30, _C["muted"], 1, cv2.LINE_AA)


def _titulo_seccion(canvas, x, y, texto, color=None):
    """Título de sección con subrayado decorativo."""
    if color is None: color = _C["acento2"]
    cv2.putText(canvas, texto, (x, y), _FS, 0.38, color, 1, cv2.LINE_AA)
    tw, _ = cv2.getTextSize(texto, _FS, 0.38, 1)[0]
    cv2.line(canvas, (x, y+2), (x+tw, y+2), color, 1)


def _led_pill(canvas, x, y, label, activo, c_on, ancho=52, alto=14):
    """Pastilla LED con fondo redondeado."""
    c_bg  = tuple(int(v * 0.25) for v in c_on) if activo else _C["fondo2"]
    c_txt = c_on if activo else _C["muted"]
    _rect_redondeado(canvas, (x, y-alto+2), (x+ancho, y+2), c_bg, -1, 4)
    _rect_redondeado(canvas, (x, y-alto+2), (x+ancho, y+2),
                     c_on if activo else _C["borde"], 1, 4)
    r = 4
    cv2.circle(canvas, (x+r+3, y-alto//2+2), r, c_on if activo else _C["borde"], -1)
    cv2.putText(canvas, label, (x+r*2+8, y-2), _F, 0.30, c_txt, 1, cv2.LINE_AA)


def dibujar_mini_grafica(canvas, x_ini, y_ini, ancho, alto, hist_x, hist_y, hist_z,
                         titulo="PID", max_val=None):
    """Osciloscopio de tres series — estilo dark con grid fino."""
    if max_val is None:
        max_val = float(VELOCIDAD_MAXIMA)
    _rect_redondeado(canvas, (x_ini, y_ini), (x_ini+ancho, y_ini+alto), _C["fondo2"], -1, 4)
    _rect_redondeado(canvas, (x_ini, y_ini), (x_ini+ancho, y_ini+alto), _C["borde"],   1, 4)
    cv2.putText(canvas, titulo, (x_ini+5, y_ini+9), _F, 0.27, _C["muted"], 1, cv2.LINE_AA)

    centro_y = y_ini + alto // 2
    # Grid de cuadrantes
    for frac in [0.25, 0.5, 0.75]:
        gy = y_ini + int(alto * frac)
        col_g = _C["borde_act"] if frac == 0.5 else _C["borde"]
        cv2.line(canvas, (x_ini+1, gy), (x_ini+ancho-1, gy), col_g, 1)
    for frac in [0.25, 0.5, 0.75]:
        gx = x_ini + int(ancho * frac)
        cv2.line(canvas, (gx, y_ini+1), (gx, y_ini+alto-1), _C["borde"], 1)

    def _serie(serie, color, grosor=1):
        if len(serie) < 2: return
        pts = []
        paso_x = (ancho - 2) / len(serie)
        for i, val in enumerate(serie):
            px = x_ini + 1 + int(i * paso_x)
            py = centro_y - int((val / max_val) * ((alto - 4) // 2))
            py = max(y_ini+2, min(y_ini+alto-2, py))
            pts.append((px, py))
        cv2.polylines(canvas, [np.array(pts, np.int32)], False, color, grosor, cv2.LINE_AA)

    _serie(hist_x, (80,  80,  255))   # azul  : Yaw X
    _serie(hist_y, (60,  220,  80))   # verde : Dist Y
    _serie(hist_z, (40,  160, 255))   # naranja: Alt Z


def dibujar_barra_horizontal(canvas, x, y, ancho, alto, valor_0_1, color, etiqueta=""):
    """Wrapper público — redirige al nuevo _barra_glow."""
    _barra_glow(canvas, x, y, ancho, alto, valor_0_1, color, etiqueta)


def dibujar_sparkline(canvas, x_ini, y_ini, ancho, alto, hist, color, max_val=100.0):
    """Sparkline de una serie con fondo sutil y área rellena."""
    _rect_redondeado(canvas, (x_ini, y_ini), (x_ini+ancho, y_ini+alto), _C["fondo2"], -1, 3)
    if len(hist) < 2: return
    pts = []
    paso_x = (ancho - 2) / len(hist)
    for i, val in enumerate(hist):
        px = x_ini + 1 + int(i * paso_x)
        py = (y_ini + alto - 1) - int(np.clip(val / max(max_val, 1.0), 0.0, 1.0) * (alto - 2))
        py = max(y_ini+1, min(y_ini+alto-1, py))
        pts.append((px, py))
    # Área de relleno semitransparente
    if len(pts) >= 2:
        poly_pts = [(pts[0][0], y_ini+alto-1)] + pts + [(pts[-1][0], y_ini+alto-1)]
        region = canvas[y_ini:y_ini+alto, x_ini:x_ini+ancho]
        overlay_sp = region.copy()
        cv2.fillPoly(overlay_sp, [np.array(
            [(px - x_ini, py - y_ini) for px, py in poly_pts], np.int32)],
                     tuple(int(v * 0.30) for v in color))
        cv2.addWeighted(overlay_sp, 0.55, region, 0.45, 0, region)
    cv2.polylines(canvas, [np.array(pts, np.int32)], False, color, 1, cv2.LINE_AA)


# ── Helpers de overlay de video ─────────────────────────────────────────────
def _scanlines(overlay, alto, ancho, alpha=0.04):
    """
    Escanlines horizontales sutiles (estilo CRT/táctico). Oscurece una de cada
    dos filas de píxeles por un factor 'alpha', en una sola operación
    vectorizada (mucho más rápido que un cv2.line por fila) y respetando la
    intensidad indicada en vez de pintar líneas negras opacas.
    """
    if alpha <= 0:
        return
    factor = max(0.0, 1.0 - float(alpha))
    overlay[0:alto:2] = (overlay[0:alto:2].astype(np.float32) * factor).astype(np.uint8)


def _crosshair(overlay, cx, cy, radio=28, color=(55, 75, 100)):
    """Mira central minimalista con círculo y líneas en cruz."""
    gap = 6
    cv2.circle(overlay, (cx, cy), radio, color, 1, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), 3,     color, -1)
    # Cruz con hueco central
    cv2.line(overlay, (cx - radio - 8, cy), (cx - gap, cy), color, 1)
    cv2.line(overlay, (cx + gap, cy),       (cx + radio + 8, cy), color, 1)
    cv2.line(overlay, (cx, cy - radio - 8), (cx, cy - gap), color, 1)
    cv2.line(overlay, (cx, cy + gap),       (cx, cy + radio + 8), color, 1)
    # Marcas de ángulo en las 4 diagonales
    for ang in [45, 135, 225, 315]:
        rad = math.radians(ang)
        ix = int(cx + (radio - 4) * math.cos(rad))
        iy = int(cy + (radio - 4) * math.sin(rad))
        ox = int(cx + (radio + 4) * math.cos(rad))
        oy = int(cy + (radio + 4) * math.sin(rad))
        cv2.line(overlay, (ix, iy), (ox, oy), color, 1, cv2.LINE_AA)


def _bbox_tactico(overlay, x1, y1, x2, y2, color, bloqueado=False, grosor=2):
    """Bounding box estilo táctico: esquinas en L con diagonales."""
    l = 22
    for px, py, sdx, sdy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(overlay, (px, py), (px + sdx*l, py), color, grosor, cv2.LINE_AA)
        cv2.line(overlay, (px, py), (px, py + sdy*l), color, grosor, cv2.LINE_AA)
        if bloqueado:
            cv2.line(overlay, (px, py), (px + sdx*8, py + sdy*8), color, 1, cv2.LINE_AA)
    if bloqueado:
        cv2.rectangle(overlay, (x1+6, y1+6), (x2-6, y2-6), color, 1)


# Conexiones del esqueleto en orden COCO-17 (el que entrega YOLO-pose). Cada
# par son los índices de keypoint que forman un "hueso". El orden de keypoints
# es: 0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 muñecas,
# 11-12 caderas, 13-14 rodillas, 15-16 tobillos.
_ESQUELETO_COCO = [
    (5, 6),            # hombros
    (5, 7), (7, 9),    # brazo izquierdo
    (6, 8), (8, 10),   # brazo derecho
    (11, 12),          # caderas
    (5, 11), (6, 12),  # tronco
    (11, 13), (13, 15),# pierna izquierda
    (12, 14), (14, 16),# pierna derecha
]

def _dibujar_esqueleto(frame, kpts, color_punto=(0, 220, 255),
                       color_hueso=(0, 170, 200)):
    """
    Dibuja el esqueleto de una persona de forma MINIMALISTA y discreta:
    líneas finas semitransparentes para los huesos + puntos amarillos pequeños
    en las articulaciones. Sólo une dos articulaciones si ambas son válidas
    (coordenada distinta de cero), evitando líneas que cruzan toda la imagen
    cuando un keypoint no se detectó.

    'kpts' es un array (17, 2) en orden COCO. Los colores van en BGR: el punto
    es amarillo-ámbar y el hueso un tono más apagado para no recargar la escena.
    """
    if kpts is None or len(kpts) < 17:
        return

    def _valido(p):
        return p[0] > 0 and p[1] > 0

    # 1) Huesos: se dibujan sobre una capa aparte y se funden con baja opacidad
    #    para que se vean tenues (discretos) en vez de líneas sólidas brillantes.
    capa = frame.copy()
    huesos_dibujados = False
    for a, b in _ESQUELETO_COCO:
        pa, pb = kpts[a], kpts[b]
        if _valido(pa) and _valido(pb):
            cv2.line(capa, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                     color_hueso, 1, cv2.LINE_AA)
            huesos_dibujados = True
    if huesos_dibujados:
        cv2.addWeighted(capa, 0.55, frame, 0.45, 0, frame)

    # 2) Articulaciones: puntos pequeños y nítidos en amarillo (radio 2).
    for p in kpts:
        if _valido(p):
            cv2.circle(frame, (int(p[0]), int(p[1])), 2, color_punto, -1, cv2.LINE_AA)


def _dibujar_branding(img, x, y, h):
    """
    Marca de producto compacta: un glifo de retícula (anillo + cruz, evoca
    'targeting/seguimiento') seguido del nombre y la versión. Discreto pero
    presente en cada captura. Devuelve el ancho total consumido.
    """
    cy = y + h // 2
    r = 7
    # Glifo: anillo con cruz interior y dos ticks (retícula de seguimiento)
    cv2.circle(img, (x + r + 2, cy), r, PAL["acento"], 1, cv2.LINE_AA)
    cv2.line(img, (x + r + 2 - 3, cy), (x + r + 2 + 3, cy), PAL["acento"], 1, cv2.LINE_AA)
    cv2.line(img, (x + r + 2, cy - 3), (x + r + 2, cy + 3), PAL["acento"], 1, cv2.LINE_AA)
    tx = x + r * 2 + 8
    # Nombre del producto en blanco bold, versión atenuada al lado
    tw_n, _ = _medir_texto_pil(PRODUCTO_NOMBRE, 15, "bold")
    _dibujar_texto(img, PRODUCTO_NOMBRE, (tx, cy - 9), 15, PAL["texto"], peso="bold")
    tw_v, _ = _medir_texto_pil(PRODUCTO_VERSION, 9, "regular")
    _dibujar_texto(img, PRODUCTO_VERSION, (tx + tw_n + 6, cy - 4),
                   9, PAL["texto_dim"], peso="regular")
    return (tx + tw_n + 6 + tw_v) - x


def _fmt_duracion(seg: float) -> str:
    """Segundos → 'M:SS' para el cronómetro de seguimiento."""
    seg = max(0, int(seg))
    return f"{seg // 60}:{seg % 60:02d}"


def dibujar_dashboard_mision(img, x1, y1, x2, y2, datos):
    """
    DASHBOARD DE MISIÓN (negro inferior, alineado a la derecha).

    Resume el estado operativo en lenguaje de PRODUCTO de seguridad, que es lo
    que un evaluador/inversionista lee de un vistazo para entender qué hace el
    sistema: a quién sigue, en qué modo, desde hace cuánto y a qué distancia.
    No expone internals del modelo. Layout en dos filas dentro de un panel con
    borde de rejilla y una franja de título.
    """
    _panel_tactico(img, x1, y1, x2, y2, alpha=0.78, borde=True)

    # ── Estado de misión (la línea que más comunica) ──────────────────────
    with candado_datos:
        seg_on   = modo_seguimiento
        bus_on   = busqueda_estado["activa"]
        bus_nom  = busqueda_estado["objetivo_nombre"]
    detectado  = bool(datos.get("detectado", False))
    nombre_obj = datos.get("_hud_nombre", "") or ""
    dist       = float(datos.get("dist_estimada_m", 0.0))
    t_ini      = float(datos.get("tiempo_tracking_inicio", 0.0))
    perdidos   = int(datos.get("frames_perdidos", 0))

    # Determinar estado y color (mono-acento: cian = activo/foco)
    if bus_on:
        estado_txt, estado_c = "BÚSQUEDA ACTIVA", PAL["acento"]
        objetivo_txt = bus_nom or "—"
    elif seg_on and detectado:
        estado_txt, estado_c = "EN SEGUIMIENTO", PAL["ok"]
        objetivo_txt = (nombre_obj or "OBJETIVO").upper()
    elif seg_on and not detectado:
        estado_txt, estado_c = "OBJETIVO PERDIDO", PAL["warn"]
        objetivo_txt = (nombre_obj or "OBJETIVO").upper()
    else:
        estado_txt, estado_c = "EN ESPERA", PAL["texto_sec"]
        objetivo_txt = "—"

    PADX = UI["chip_pad_x"]
    cx = x1 + PADX
    # Franja de título
    _dibujar_texto(img, "MISIÓN", (cx, y1 + 6), UI["label_px"],
                   PAL["texto_dim"], peso="bold")
    # Punto de estado + texto de estado, alineado a la derecha del título
    tw_est, _ = _medir_texto_pil(estado_txt, 11, "bold")
    ex = x2 - PADX - tw_est
    cv2.circle(img, (ex - 10, y1 + 11), 3, estado_c, -1, cv2.LINE_AA)
    _dibujar_texto(img, estado_txt, (ex, y1 + 6), 11, estado_c, peso="bold")
    # Separador
    cv2.line(img, (x1 + PADX, y1 + 24), (x2 - PADX, y1 + 24),
             PAL["linea_dim"], UI["linea"], cv2.LINE_AA)

    # ── Fila de datos: OBJETIVO · DISTANCIA · TIEMPO ──────────────────────
    fy = y1 + 30
    # OBJETIVO (lo más importante, ocupa más ancho)
    _dibujar_texto(img, "OBJETIVO", (cx, fy), UI["label_px"],
                   PAL["texto_dim"], peso="regular")
    _dibujar_texto(img, objetivo_txt, (cx, fy + 11), UI["texto_px"],
                   estado_c if (seg_on or bus_on) else PAL["texto"], peso="bold")

    # DISTANCIA (sólo si hay tracking y dato válido)
    col2 = x1 + (x2 - x1) // 2 + 10
    _dibujar_texto(img, "DISTANCIA", (col2, fy), UI["label_px"],
                   PAL["texto_dim"], peso="regular")
    dist_txt = f"{dist:.1f} m" if (detectado and dist > 0) else "—"
    _dibujar_texto(img, dist_txt, (col2, fy + 11), UI["texto_px"],
                   PAL["texto"], peso="bold")

    # TIEMPO de seguimiento (cronómetro)
    col3 = x2 - PADX - 56
    _dibujar_texto(img, "TIEMPO", (col3, fy), UI["label_px"],
                   PAL["texto_dim"], peso="regular")
    if seg_on and t_ini > 0:
        t_txt = _fmt_duracion(time.time() - t_ini)
    else:
        t_txt = "0:00"
    _dibujar_texto(img, t_txt, (col3, fy + 11), UI["texto_px"],
                   PAL["texto"], peso="bold")


def _barra_bidireccional(img, x, y, ancho, valor, vmax, color, alto=4):
    """
    Barra de control centrada en cero: el relleno crece a la derecha si el
    comando es positivo y a la izquierda si es negativo, desde el centro.
    Comunica de un vistazo la DIRECCIÓN y MAGNITUD de un comando de vuelo
    (ej. yaw izquierda/derecha). Ideal para mostrar control PID en vivo.
    """
    cx = x + ancho // 2
    # Riel de fondo
    cv2.rectangle(img, (x, y), (x + ancho, y + alto), PAL["linea_dim"], -1, cv2.LINE_AA)
    # Marca de centro
    cv2.line(img, (cx, y - 1), (cx, y + alto + 1), PAL["texto_dim"], 1, cv2.LINE_AA)
    # Relleno proporcional desde el centro
    frac = max(-1.0, min(1.0, valor / vmax)) if vmax else 0.0
    w = int((ancho // 2) * abs(frac))
    if w > 0:
        if frac >= 0:
            cv2.rectangle(img, (cx, y), (cx + w, y + alto), color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (cx - w, y), (cx, y + alto), color, -1, cv2.LINE_AA)


def dibujar_telemetria(img, x1, y1, x2, y2, datos):
    """
    PANEL DE TELEMETRÍA (franja negra inferior, ancho completo).

    Muestra SÓLO datos reales del sistema de control y tracking (no hardware
    del dron, que va por scrcpy y no expone batería/GPS). Comunica que el
    sistema toma decisiones de vuelo autónomas en tiempo real:

      CONTROL   yaw / altitud / avance  (comandos PID, barras bidireccionales)
      SUJETO    acción detectada (de pie / caminando / corriendo…)
      TRACKING  salud del track: re-ID, frames perdidos, velocidad del objetivo
      COLISIÓN  estado del sensor de obstáculos
      VUELO     cronómetro de sesión
    """
    _panel_tactico(img, x1, y1, x2, y2, alpha=0.78, borde=True)
    PADX = UI["chip_pad_x"]
    h = y2 - y1
    midy = y1 + h // 2

    # Lectura atómica de datos reales
    with candado_datos:
        dv = datos_vuelo.copy()
        seg = modo_seguimiento
    pid_yaw  = float(dv.get("desp_x", 0.0))   # giro horizontal
    pid_alt  = float(dv.get("desp_z", 0.0))   # altitud
    pid_avc  = float(dv.get("desp_y", 0.0))   # avance/distancia
    accion   = str(dv.get("accion_actual", "—")).replace("_", " ")
    reid     = float(dv.get("reid_score", 0.0))
    perdidos = int(dv.get("frames_perdidos", 0))
    vel_x    = float(dv.get("vel_target_x", 0.0))
    vel_y    = float(dv.get("vel_target_y", 0.0))
    vel_mag  = (vel_x ** 2 + vel_y ** 2) ** 0.5
    colision = bool(dv.get("peligro_choque", False))

    # Layout: secciones de ancho proporcional separadas por divisores.
    secciones = [0.28, 0.18, 0.30, 0.13, 0.11]   # CONTROL, SUJETO, TRACKING, COLISIÓN, VUELO
    ancho_util = (x2 - x1) - PADX * 2
    xs = [x1 + PADX]
    for f in secciones:
        xs.append(xs[-1] + int(ancho_util * f))

    def _divisor(xx):
        cv2.line(img, (xx, y1 + 8), (xx, y2 - 8), PAL["linea_dim"], UI["linea"], cv2.LINE_AA)

    def _titulo(xx, txt):
        _dibujar_texto(img, txt, (xx, y1 + 7), UI["label_px"], PAL["texto_dim"], peso="bold")

    # ── 1) CONTROL: tres barras bidireccionales ───────────────────────────
    sx = xs[0]
    _titulo(sx, "CONTROL")
    fila_y = y1 + 24
    bar_w = (xs[1] - sx) - PADX - 40
    for etq, val, vmax, col in (("YAW", pid_yaw, 100.0, PAL["acento"]),
                                ("ALT", pid_alt, 100.0, PAL["acento"]),
                                ("AVC", pid_avc, 100.0, PAL["acento"])):
        _dibujar_texto(img, etq, (sx, fila_y - 4), UI["label_px"],
                       PAL["texto_sec"], peso="regular")
        _barra_bidireccional(img, sx + 32, fila_y, bar_w, val, vmax,
                             col if seg else PAL["texto_dim"])
        fila_y += 13

    # ── 2) SUJETO: acción detectada ───────────────────────────────────────
    _divisor(xs[1] - PADX // 2)
    sx = xs[1] + PADX // 2
    _titulo(sx, "SUJETO")
    _dibujar_texto(img, accion.upper(), (sx, midy - 2), UI["texto_px"],
                   PAL["texto"] if seg else PAL["texto_sec"], peso="bold")

    # ── 3) TRACKING: salud del track ──────────────────────────────────────
    _divisor(xs[2] - PADX // 2)
    sx = xs[2] + PADX // 2
    _titulo(sx, "TRACKING")
    ty = y1 + 24
    # re-ID con barra de confianza
    _dibujar_texto(img, "RE-ID", (sx, ty - 4), UI["label_px"],
                   PAL["texto_dim"], peso="regular")
    _barra_confianza(img, sx + 40, ty + 2, 60, reid,
                     color_lleno=PAL["ok"] if reid > 0.6 else PAL["warn"], alto=3)
    _dibujar_texto(img, f"{int(reid*100)}%", (sx + 106, ty - 4),
                   UI["label_px"], PAL["texto_sec"], peso="regular")
    # frames perdidos + velocidad del objetivo
    ty += 14
    c_perd = PAL["ok"] if perdidos == 0 else (PAL["warn"] if perdidos < 10 else PAL["alerta"])
    _dibujar_texto(img, "PERDIDOS", (sx, ty - 4), UI["label_px"],
                   PAL["texto_dim"], peso="regular")
    _dibujar_texto(img, str(perdidos), (sx + 56, ty - 5),
                   UI["texto_px"], c_perd, peso="bold")
    _dibujar_texto(img, "VEL", (sx + 92, ty - 4), UI["label_px"],
                   PAL["texto_dim"], peso="regular")
    _dibujar_texto(img, f"{vel_mag:.0f}", (sx + 116, ty - 5),
                   UI["texto_px"], PAL["texto_sec"], peso="bold")

    # ── 4) COLISIÓN: estado del sensor ────────────────────────────────────
    _divisor(xs[3] - PADX // 2)
    sx = xs[3] + PADX // 2
    _titulo(sx, "COLISIÓN")
    if colision:
        col_txt, col_c = "OBSTÁCULO", PAL["alerta"]
    else:
        col_txt, col_c = "DESPEJADO", PAL["ok"]
    cv2.circle(img, (sx + 4, midy + 1), 4, col_c, -1, cv2.LINE_AA)
    _dibujar_texto(img, col_txt, (sx + 14, midy - 5), 11, col_c, peso="bold")

    # ── 5) VUELO: cronómetro de sesión ────────────────────────────────────
    _divisor(xs[4] - PADX // 2)
    sx = xs[4] + PADX // 2
    _titulo(sx, "VUELO")
    up = int(time.time() - tiempo_arranque)
    _dibujar_texto(img, _fmt_duracion(up), (sx, midy - 5),
                   UI["texto_px"], PAL["texto"], peso="bold")


def dibujar_overlays_pantalla(img, off_x, off_y, escala, canvas_w, canvas_h, datos):
    """
    OPCIÓN A — dibuja sobre la imagen FINAL (con letterbox), aprovechando las
    franjas negras: la fila de NOMBRES de galería (clicable) y el panel ESCENA.

    Parámetros:
        img       — imagen final que se mostrará (incluye el negro del letterbox)
        off_x/off_y, escala — del letterbox: el video ocupa
                    [off_x : off_x + canvas_w*escala] × [off_y : off_y + canvas_h*escala]
        canvas_w/h — dimensiones del canvas nativo (antes del letterbox)
        datos      — dict de telemetría (para conteo_objetos)

    Registra las zonas clicables de los nombres en _zonas_galeria_pantalla,
    en coordenadas de PANTALLA (las que recibe el mouse antes de convertir).

    Si no hay negro suficiente (modo ventana sin letterbox), cae a dibujar
    dentro del área de video como respaldo.
    """
    global _zonas_galeria_pantalla
    _zonas_galeria_pantalla = []

    H, W = img.shape[:2]
    # Geometría del video dentro de la imagen final (área "intocable": el feed)
    vid_x1 = off_x
    vid_y1 = off_y
    vid_x2 = off_x + int(canvas_w * escala)
    vid_y2 = off_y + int(canvas_h * escala)
    vid_w  = vid_x2 - vid_x1

    negro_sup = vid_y1                 # alto del negro superior
    negro_inf = H - vid_y2             # alto del negro inferior

    M       = UI["margen"]
    GAP     = UI["gap"]
    CHIP_H  = UI["chip_h"]
    PADX    = UI["chip_pad_x"]

    # ── BANDAS DE HUD CEÑIDAS AL VIDEO ───────────────────────────────────
    # Cuando el frame del dron es más "cuadrado" que la pantalla, sobran
    # franjas negras grandes arriba/abajo. Centrar el HUD en TODA esa franja lo
    # dejaría flotando lejos del video. En su lugar, anclamos cada banda contra
    # el borde del video con un margen fijo: el HUD se agrupa junto al feed y el
    # negro sobrante queda en los extremos, lo que se ve intencional y natural.
    MARGEN_BANDA = 10   # separación entre la banda de HUD y el borde del video

    # ─────────────────────────────────────────────────────────────────────
    # BANDA SUPERIOR — una sola fila de telemetría alineada a la rejilla.
    # Izquierda: estado de vuelo (MODO · FPS · PERSONAS) en un panel continuo.
    # Centro:    eventos efímeros (GESTO / BÚSQUEDA).
    # Derecha:   panel ESCENA (conteo de objetos).
    # Todo comparte la MISMA altura (CHIP_H) y la MISMA línea base vertical.
    # ─────────────────────────────────────────────────────────────────────
    if negro_sup >= CHIP_H + MARGEN_BANDA + 4:
        # Pegada al borde superior del video (no centrada en todo el negro)
        banda_y = vid_y1 - MARGEN_BANDA - CHIP_H
        en_negro_sup = True
    else:
        banda_y = vid_y1 + M                        # respaldo: dentro del video
        en_negro_sup = False

    # ── ESTADO DE VUELO (panel izquierdo continuo) ───────────────────────
    modo     = bool(datos.get("_hud_modo", False))
    fps_act  = int(datos.get("_hud_fps", 0))
    n_person = int(datos.get("_hud_n_personas", 0))

    modo_txt = "AUTO" if modo else "MANUAL"
    c_modo   = PAL["ok"] if modo else PAL["texto_sec"]
    if fps_act >= 25:   c_fps = PAL["texto"]
    elif fps_act >= 15: c_fps = PAL["warn"]
    else:               c_fps = PAL["alerta"]

    # Medir segmentos para construir un único panel de ancho exacto
    tw_modo, _ = _medir_texto_pil(modo_txt, UI["texto_px"], "bold")
    seg_modo_w = (UI["radio_tick"] * 2 + 6 if modo else 0) + tw_modo

    tw_fps_l, _ = _medir_texto_pil("FPS", UI["label_px"], "regular")
    tw_fps_v, _ = _medir_texto_pil(str(fps_act), UI["valor_px"], "bold")
    seg_fps_w = tw_fps_l + 6 + tw_fps_v

    seg_per_w = 0
    if n_person > 0:
        tw_per_l, _ = _medir_texto_pil("DET", UI["label_px"], "regular")
        tw_per_v, _ = _medir_texto_pil(str(n_person), UI["valor_px"], "bold")
        seg_per_w = tw_per_l + 6 + tw_per_v

    SEP = 14   # separación a cada lado de los divisores verticales
    panel_w = PADX + seg_modo_w + SEP + UI["linea"] + SEP + seg_fps_w
    if seg_per_w:
        panel_w += SEP + UI["linea"] + SEP + seg_per_w
    panel_w += PADX

    # ── BRANDING (logo + nombre + versión) en el extremo izquierdo ───────
    brand_x = max(M, vid_x1)
    brand_w = _dibujar_branding(img, brand_x, banda_y, CHIP_H)

    est_x1 = brand_x + brand_w + GAP * 2
    est_y1 = banda_y
    est_x2 = est_x1 + panel_w
    est_y2 = est_y1 + CHIP_H
    # Acento cian a la izquierda SOLO cuando AUTO (foco = modo activo)
    _panel_tactico(img, est_x1, est_y1, est_x2, est_y2,
                   acento_izq=PAL["acento"] if modo else None)

    cx = est_x1 + PADX
    base_y = est_y1 + (CHIP_H - UI["valor_px"]) // 2   # baseline de valores

    # MODO (con tick de actividad si AUTO)
    if modo:
        cv2.circle(img, (cx + UI["radio_tick"], est_y1 + CHIP_H // 2),
                   UI["radio_tick"], c_modo, -1, cv2.LINE_AA)
        cx += UI["radio_tick"] * 2 + 6
    _dibujar_texto(img, modo_txt, (cx, base_y), UI["texto_px"],
                   PAL["texto"] if modo else PAL["texto_sec"], peso="bold")
    cx += tw_modo + SEP

    # divisor
    cv2.line(img, (cx, est_y1 + 6), (cx, est_y2 - 6), PAL["linea_dim"],
             UI["linea"], cv2.LINE_AA)
    cx += UI["linea"] + SEP

    # FPS
    cx += _label_valor(img, cx, base_y, "FPS", str(fps_act), color_valor=c_fps)

    # PERSONAS (DET)
    if seg_per_w:
        cx += SEP
        cv2.line(img, (cx, est_y1 + 6), (cx, est_y2 - 6), PAL["linea_dim"],
                 UI["linea"], cv2.LINE_AA)
        cx += UI["linea"] + SEP
        _label_valor(img, cx, base_y, "DET", str(n_person),
                     color_valor=PAL["acento"])

    # ── PANEL ESCENA (conteo de objetos, derecha) ────────────────────────
    conteo = datos.get("conteo_objetos", {})
    if conteo:
        items = sorted(conteo.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
        anchos_nom = [_medir_texto_pil(n.upper(), 11, "regular")[0] for n, _ in items]
        anchos_val = [_medir_texto_pil(f"{c}", 11, "bold")[0] for _, c in items]
        w_blq = max(max(anchos_nom) + max(anchos_val) + 34, 132)
        th_lin = 17
        h_head = 24
        h_blq = th_lin * len(items) + h_head + 8
        esc_x2 = vid_x2 - M
        esc_x1 = esc_x2 - w_blq
        if negro_sup >= h_blq + MARGEN_BANDA + 4:
            # Pegado al borde superior del video (su base casi toca el video)
            esc_y1 = vid_y1 - MARGEN_BANDA - h_blq
        else:
            esc_y1 = vid_y1 + M
        esc_y2 = esc_y1 + h_blq

        _panel_tactico(img, esc_x1, esc_y1, esc_x2, esc_y2, borde=True)
        _dibujar_texto(img, "ESCENA", (esc_x1 + 10, esc_y1 + 7),
                       UI["label_px"], PAL["texto_dim"], peso="bold")
        cv2.line(img, (esc_x1 + 10, esc_y1 + h_head - 3),
                 (esc_x2 - 10, esc_y1 + h_head - 3),
                 PAL["linea_dim"], UI["linea"], cv2.LINE_AA)
        for i, (nom, n) in enumerate(items):
            y_lin = esc_y1 + h_head + i * th_lin
            _dibujar_texto(img, nom.upper(), (esc_x1 + 10, y_lin),
                           11, PAL["texto_sec"], peso="regular")
            vt = f"{n}"
            tw_v, _ = _medir_texto_pil(vt, 11, "bold")
            _dibujar_texto(img, vt, (esc_x2 - tw_v - 12, y_lin),
                           11, PAL["texto"], peso="bold")

    # ── EVENTOS EFÍMEROS (centro de la banda): GESTO y BÚSQUEDA ───────────
    # Ocupan la franja central, entre el panel de estado y el de escena, para
    # no competir con ninguno de los dos. Se apilan: gesto arriba, búsqueda
    # debajo (si la banda lo permite); si no, búsqueda cae al borde del video.
    centro_x = vid_x1 + vid_w // 2

    ultimo_gesto = datos.get("ultimo_gesto", "")
    t_gesto      = datos.get("tiempo_gesto", 0.0)
    if ultimo_gesto and (time.time() - t_gesto) < 2.0:
        gtxt = ultimo_gesto.upper()
        tw_lbl, _ = _medir_texto_pil("GESTO", UI["label_px"], "regular")
        tw_g, _   = _medir_texto_pil(gtxt, UI["texto_px"], "bold")
        chip_w = PADX + tw_lbl + 8 + tw_g + PADX
        gx1 = centro_x - chip_w // 2
        gx2 = gx1 + chip_w
        gy1 = banda_y
        gy2 = gy1 + CHIP_H
        _panel_tactico(img, gx1, gy1, gx2, gy2, acento_izq=PAL["acento"])
        gby = gy1 + (CHIP_H - UI["texto_px"]) // 2
        _dibujar_texto(img, "GESTO", (gx1 + PADX, gby + 1),
                       UI["label_px"], PAL["texto_dim"], peso="regular")
        _dibujar_texto(img, gtxt, (gx1 + PADX + tw_lbl + 8, gby - 1),
                       UI["texto_px"], PAL["texto"], peso="bold")

    # ── BÚSQUEDA 360° (barra de progreso táctica, centro-inferior de banda) ─
    with candado_datos:
        bus_activa = busqueda_estado["activa"]
        bus_nombre = busqueda_estado["objetivo_nombre"]
        bus_yaw    = busqueda_estado["yaw_acumulado"]
    if bus_activa and bus_nombre:
        pct = min(100, int(bus_yaw / BUSQUEDA_GRADOS_TOTAL * 100))
        btxt = f"BUSCANDO  {bus_nombre}"
        tw_b, _ = _medir_texto_pil(btxt, UI["texto_px"], "bold")
        tw_p, _ = _medir_texto_pil(f"{pct}%", UI["label_px"], "regular")
        chip_w = PADX + tw_b + 10 + tw_p + PADX
        bx1 = centro_x - chip_w // 2
        bx2 = bx1 + chip_w
        # Debajo del gesto si la banda está en el negro; si no, dentro del video
        if en_negro_sup:
            by1 = banda_y + CHIP_H + GAP
            if by1 + CHIP_H > vid_y1:          # no cabe otra fila en el negro
                by1 = vid_y1 + M
        else:
            by1 = vid_y1 + M + CHIP_H + GAP
        by2 = by1 + CHIP_H
        _panel_tactico(img, bx1, by1, bx2, by2, acento_izq=PAL["acento"])
        bby = by1 + (CHIP_H - UI["texto_px"]) // 2
        _dibujar_texto(img, btxt, (bx1 + PADX, bby - 1),
                       UI["texto_px"], PAL["acento"], peso="bold")
        _dibujar_texto(img, f"{pct}%", (bx1 + PADX + tw_b + 10, bby + 1),
                       UI["label_px"], PAL["texto_dim"], peso="regular")
        # Barra de progreso fina pegada al borde inferior del chip
        _barra_confianza(img, bx1 + PADX, by2 - 4, chip_w - PADX * 2,
                         pct / 100.0, color_lleno=PAL["acento"], alto=2)

    # ─────────────────────────────────────────────────────────────────────
    # BANDA INFERIOR — DOS FILAS apiladas en el negro inferior:
    #   Fila A (arriba): TELEMETRÍA de control y tracking, ancho completo.
    #   Fila B (abajo):  DASHBOARD DE MISIÓN (derecha) + GALERÍA (izquierda).
    # Se reparte el negro inferior entre ambas; si no cabe, la telemetría se
    # omite (la fila B siempre tiene prioridad por ser interactiva).
    # ─────────────────────────────────────────────────────────────────────
    TELE_H = 50
    DASH_H = 52
    DASH_W = 360
    GAP_V  = 6

    # ¿Cabe la fila de telemetría además de la fila B en el negro inferior?
    hay_telemetria = negro_inf >= (TELE_H + DASH_H + GAP_V + 12)

    if hay_telemetria:
        # Bloque de dos filas anclado al borde INFERIOR del video (no centrado
        # en todo el negro): la telemetría queda justo debajo del feed y la
        # fila B debajo de ella; el negro sobrante cae al fondo de la pantalla.
        tele_y1  = vid_y2 + MARGEN_BANDA
        tele_y2  = tele_y1 + TELE_H
        filaB_y1 = tele_y2 + GAP_V
        # Telemetría a ancho completo del video
        dibujar_telemetria(img, max(M, vid_x1), tele_y1, vid_x2 - M, tele_y2, datos)
    else:
        # Sin sitio para telemetría: la fila B se ancla al borde del video
        filaB_y1 = None  # se calcula abajo

    # ── DASHBOARD DE MISIÓN (derecha de la fila B) ───────────────────────
    dash_x2 = vid_x2 - M
    dash_x1 = dash_x2 - DASH_W
    if filaB_y1 is not None:
        dash_y1 = filaB_y1
    elif negro_inf >= DASH_H + MARGEN_BANDA + 4:
        dash_y1 = vid_y2 + MARGEN_BANDA       # pegado al borde inferior del video
    else:
        dash_y1 = vid_y2 - DASH_H - M
    dash_y2 = dash_y1 + DASH_H
    dibujar_dashboard_mision(img, dash_x1, dash_y1, dash_x2, dash_y2, datos)

    if galeria_miniaturas:
        if filaB_y1 is not None:
            gal_y1 = filaB_y1 + (DASH_H - CHIP_H) // 2   # centrada respecto al dashboard
            en_negro_inf = True
        elif negro_inf >= CHIP_H + MARGEN_BANDA + 4:
            gal_y1 = vid_y2 + MARGEN_BANDA               # pegada al borde del video
            en_negro_inf = True
        else:
            gal_y1 = vid_y2 - CHIP_H - M
            en_negro_inf = False
        gal_y2 = gal_y1 + CHIP_H
        gby    = gal_y1 + (CHIP_H - UI["texto_px"]) // 2

        with candado_datos:
            buscando_nombre = busqueda_estado["objetivo_nombre"] if busqueda_estado["activa"] else None

        x = max(M, vid_x1)
        # Rótulo "GALERÍA" atenuado a la izquierda
        tw_rot, _ = _medir_texto_pil("GALERÍA", UI["label_px"], "bold")
        _dibujar_texto(img, "GALERÍA", (x, gby + 1),
                       UI["label_px"], PAL["texto_dim"], peso="bold")
        x += tw_rot + GAP + 4

        x_limite = dash_x1 - GAP * 2     # no invadir el dashboard de misión
        for item in galeria_miniaturas:
            nombre = item["nombre"]
            etiqueta = nombre if len(nombre) <= 16 else nombre[:15] + "…"
            tw_n, _ = _medir_texto_pil(etiqueta, UI["texto_px"], "bold")
            btn_w = PADX + tw_n + PADX
            if x + btn_w > x_limite:
                break
            bx1, bx2 = x, x + btn_w
            es_obj = (buscando_nombre is not None and nombre == buscando_nombre)

            # Panel unificado: seleccionado = acento + borde cian; normal = panel
            if es_obj:
                _panel_tactico(img, bx1, gal_y1, bx2, gal_y2,
                               alpha=0.85, borde=True, color_borde=PAL["acento"],
                               acento_izq=PAL["acento"])
                c_txt = PAL["acento"]
            else:
                _panel_tactico(img, bx1, gal_y1, bx2, gal_y2,
                               alpha=0.6, borde=True, color_borde=PAL["linea_dim"])
                c_txt = PAL["texto_sec"]
            _dibujar_texto(img, etiqueta, (bx1 + PADX, gby - 1),
                           UI["texto_px"], c_txt, peso="bold")

            _zonas_galeria_pantalla.append(
                {"nombre": nombre, "x1": bx1, "y1": gal_y1, "x2": bx2, "y2": gal_y2})
            x += btn_w + GAP


def dibujar_hud_inferior(canvas, alto_video, modo, datos, fps_actual, nombre_obj: str):
    alto_total, ancho = canvas.shape[:2]
    y_panel = alto_video

    C_MODO   = _C["verde"]  if modo else _C["naranja"]
    C_ALERTA = _C["rojo"]
    C_FONDO  = _C["fondo"]

    # =========================================================
    # PARTE A — VIDEO: overlays, retícula táctica, alertas
    # =========================================================
    capa_video = canvas[0:alto_video, 0:ancho]
    overlay    = capa_video.copy()

    # Escanlines sutiles
    _scanlines(overlay, alto_video, ancho, alpha=0.03)

    # Viñeta de borde (esquinas oscuras)
    mascara_vin = np.zeros((alto_video, ancho), dtype=np.uint8)
    cv2.ellipse(mascara_vin, (ancho//2, alto_video//2),
                (int(ancho*0.70), int(alto_video*0.70)), 0, 0, 360, 255, -1)
    mascara_vin = cv2.GaussianBlur(mascara_vin, (101, 101), 0)
    vignette = np.zeros_like(overlay)
    for c in range(3):
        vignette[:,:,c] = (255 - mascara_vin)
    overlay = cv2.subtract(overlay, (vignette * 0.35).astype(np.uint8))

    # BBox + retícula del objetivo
    bloqueado = False
    if datos.get("detectado", False):
        tx, ty, tw, th = datos["target_bbox"]
        x1b, y1b = int(tx - tw/2), int(ty - th/2)
        x2b, y2b = int(tx + tw/2), int(ty + th/2)
        bloqueado = modo and abs(datos.get('desp_x',0)) < 20 and abs(datos.get('desp_y',0)) < 20
        c_lock = _C["verde"] if bloqueado else C_MODO
        _bbox_tactico(overlay, x1b, y1b, x2b, y2b, c_lock, bloqueado)

        # Distancia encima del bbox
        dist_m = datos.get("dist_estimada_m", 0.0)
        if dist_m > 0:
            lbl_dist = f"{dist_m:.1f} m"
            (tw_d, th_d), _ = cv2.getTextSize(lbl_dist, _FS, 0.42, 1)
            cv2.rectangle(overlay, (x1b-2, max(4, y1b-th_d-10)),
                          (x1b+tw_d+4, max(4, y1b-6)), (8,8,12), -1)
            cv2.putText(overlay, lbl_dist, (x1b, max(14, y1b-8)),
                        _FS, 0.42, c_lock, 1, cv2.LINE_AA)

        # Confianza + nombre bajo el bbox
        conf = datos.get("conf_deteccion", 0.0)
        tag  = f"{nombre_obj}  {int(conf*100)}%"
        cv2.putText(overlay, tag, (x1b, min(alto_video-4, y2b+14)),
                    _F, 0.36, c_lock, 1, cv2.LINE_AA)

    # Etiqueta de acción sobre el objetivo
    accion_actual = datos.get("accion_actual", "DE_PIE")
    conf_accion   = datos.get("confianza_accion", 0.0)
    if datos.get("detectado", False) and accion_actual not in ("DE_PIE", "ANALIZANDO"):
        color_acc = AnalizadorAcciones.COLORES_ACCION.get(accion_actual, (200, 200, 200))
        tx, ty, tw, th = datos["target_bbox"]
        ex = max(0, int(tx - tw/2))
        ey = max(20, int(ty - th/2) - 26)
        texto_acc = f"> {accion_actual}  {conf_accion*100:.0f}%"
        (tw_t, th_t), _ = cv2.getTextSize(texto_acc, _FS, 0.50, 1)
        _rect_redondeado(overlay, (ex-4, ey-th_t-4), (ex+tw_t+6, ey+4),
                         (10,10,15), -1, 4)
        cv2.putText(overlay, texto_acc, (ex, ey), _FS, 0.50, color_acc, 1, cv2.LINE_AA)

    # Gesto activo flotante (centro superior)
    gesto_actual = datos.get("ultimo_gesto", "NADA")
    tiempo_gesto = datos.get("tiempo_gesto", 0.0)
    if time.time() - tiempo_gesto < GESTO_DISPLAY_SEG and gesto_actual != "NADA":
        gtxt = f"  {gesto_actual}  "
        (gw, gh), _ = cv2.getTextSize(gtxt, _FS, 0.70, 2)
        gx = ancho//2 - gw//2
        _rect_redondeado(overlay, (gx-8, 60), (gx+gw+8, 90), (30,10,60), -1, 6)
        _rect_redondeado(overlay, (gx-8, 60), (gx+gw+8, 90), _C["morado"], 1, 6)
        cv2.putText(overlay, gtxt, (gx, 84), _FS, 0.70, _C["morado"], 2, cv2.LINE_AA)

    # Mira central
    _crosshair(overlay, ancho//2, alto_video//2)

    # Alerta de colisión: borde pulsante
    if datos.get("peligro_choque", False):
        cv2.rectangle(overlay, (0,0), (ancho, alto_video), C_ALERTA, 8)
        atxt = "!! PROXIMIDAD CRITICA !!"
        (aw, _), _ = cv2.getTextSize(atxt, _FS, 0.80, 2)
        ax = ancho//2 - aw//2
        _rect_redondeado(overlay, (ax-12, 108), (ax+aw+12, 140), (0,0,40), -1, 6)
        cv2.putText(overlay, atxt, (ax, 134), _FS, 0.80, C_ALERTA, 2, cv2.LINE_AA)

    # Texto de modo en esquina superior izquierda
    modo_tag = "[*] AUTO" if modo else "[ ] MANUAL"
    _rect_redondeado(overlay, (8, 8), (120, 26), _C["fondo2"], -1, 4)
    cv2.putText(overlay, modo_tag, (14, 22), _FS, 0.42, C_MODO, 1, cv2.LINE_AA)

    # FPS esquina superior derecha
    fps_tag = f"{fps_actual} FPS"
    c_fps = _C["verde"] if fps_actual > 40 else (_C["acento"] if fps_actual > 20 else _C["rojo"])
    (fw, _), _ = cv2.getTextSize(fps_tag, _FS, 0.40, 1)
    cv2.putText(overlay, fps_tag, (ancho - fw - 14, 22), _FS, 0.40, c_fps, 1, cv2.LINE_AA)

    # Timestamp esquina inferior derecha
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    cv2.putText(overlay, ts, (ancho - 72, alto_video - 8),
                _F, 0.38, _C["muted"], 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.82, capa_video, 0.18, 0, capa_video)

    # =========================================================
    # PARTE B — PANEL INFERIOR  (5 columnas)
    # =========================================================
    # Fondo degradado simulado: dos rectángulos superpuestos
    cv2.rectangle(canvas, (0, y_panel), (ancho, alto_total), _C["fondo"],  -1)
    cv2.rectangle(canvas, (0, y_panel), (ancho, y_panel+4),  _C["borde_act"], -1)

    col_w = ancho // 5
    cols  = [col_w * i + 14 for i in range(5)]
    py0   = y_panel + 10

    # Separadores verticales con gradiente de opacidad
    for i in range(1, 5):
        sx = col_w * i
        cv2.line(canvas, (sx, y_panel+8), (sx, alto_total-8), _C["borde"], 1)

    # ── COL 0 ─ SISTEMA ─────────────────────────────────────────────────
    x0 = cols[0]
    _titulo_seccion(canvas, x0, py0+12, "SISTEMA", C_MODO)

    uptime = int(time.time() - tiempo_arranque)
    h_, m_, s_ = uptime//3600, (uptime%3600)//60, uptime%60
    cv2.putText(canvas, f"UP  {h_:02d}:{m_:02d}:{s_:02d}", (x0, py0+32),
                _F, 0.40, _C["muted"], 1, cv2.LINE_AA)

    # FPS con sparkline
    c_fps = _C["verde"] if fps_actual > 40 else (_C["acento"] if fps_actual > 20 else _C["rojo"])
    cv2.putText(canvas, f"FPS  {fps_actual}", (x0, py0+52), _FS, 0.42, c_fps, 1, cv2.LINE_AA)
    dibujar_sparkline(canvas, x0, py0+56, col_w-28, 16, historial_pid['fps'],
                      c_fps, max_val=65.0)

    # Target
    cv2.putText(canvas, f"TGT  {nombre_obj[:14]}", (x0, py0+84), _F, 0.38, _C["texto"], 1, cv2.LINE_AA)

    # Confianza de detección
    conf = datos.get("conf_deteccion", 0.0)
    c_conf = _C["verde"] if conf > 0.70 else (_C["acento"] if conf > 0.45 else _C["rojo"])
    cv2.putText(canvas, "CONF DET", (x0, py0+102), _F, 0.33, _C["muted"], 1, cv2.LINE_AA)
    _barra_glow(canvas, x0, py0+106, col_w-28, 7, conf, c_conf, f"{int(conf*100)}%")

    # Frames perdidos
    fp = datos.get("frames_perdidos", 0)
    c_fp = _C["verde"] if fp == 0 else (_C["acento"] if fp < 5 else _C["rojo"])
    cv2.putText(canvas, f"LOST  {fp} f", (x0, py0+126), _F, 0.36, c_fp, 1, cv2.LINE_AA)

    # Guía gestos — pastillas de texto
    for gi, gtxt in enumerate(["[^^] Parar", "[^_] Deteccion", "[_^] Atras", "[--] Adelante"]):
        cv2.putText(canvas, gtxt, (x0, py0+146+gi*16), _F, 0.30, _C["muted"], 1, cv2.LINE_AA)

    # ── COL 1 ─ VECTORES PID ────────────────────────────────────────────
    x1 = cols[1]
    _titulo_seccion(canvas, x1, py0+12, "VECTORES PID")

    pid_items = [
        ("YAW  X", datos.get('desp_x', 0), (100, 80, 255)),
        ("DIST Y", datos.get('desp_y', 0), (60, 220, 80)),
        ("ALT  Z", datos.get('desp_z', 0), (40, 160, 255)),
    ]
    for i, (lbl, val, col) in enumerate(pid_items):
        oy = py0 + 32 + i * 30
        sign = "+" if val > 0 else ("-" if val < 0 else "=")
        cv2.putText(canvas, f"{lbl}  {sign}{abs(val):3d}", (x1, oy),
                    _FS, 0.40, col, 1, cv2.LINE_AA)
        mag = abs(val) / max(1, VELOCIDAD_MAXIMA)
        _barra_glow(canvas, x1, oy+4, col_w-28, 5, mag, col)

    # Distancia estimada
    dist_m = datos.get("dist_estimada_m", 0.0)
    c_dist = _C["verde"] if dist_m > 2.5 else _C["naranja"]
    cv2.putText(canvas, f"DIST EST  {dist_m:.1f} m", (x1, py0+122), _F, 0.40, c_dist, 1, cv2.LINE_AA)

    # Velocidades angulares
    vx = datos.get("vel_target_x", 0.0)
    vy = datos.get("vel_target_y", 0.0)
    cv2.putText(canvas, f"VEL  x:{vx:.0f}%  y:{vy:.0f}%",
                (x1, py0+140), _F, 0.36, _C["muted"], 1, cv2.LINE_AA)

    # Re-ID
    if datos.get("reid_activo", False):
        rs = datos.get("reid_score", 0.0)
        c_r = _C["morado"] if rs > 0.52 else _C["acento"]
        cv2.putText(canvas, f"Re-ID  {rs*100:.0f}%", (x1, py0+162), _FS, 0.40, c_r, 1, cv2.LINE_AA)
        _barra_glow(canvas, x1, py0+166, col_w-28, 7, rs, c_r)
    else:
        cv2.putText(canvas, "Re-ID  --", (x1, py0+162), _F, 0.36, _C["muted"], 1, cv2.LINE_AA)

    # ── COL 2 ─ INTEL TÁCTICA ───────────────────────────────────────────
    x2 = cols[2]
    _titulo_seccion(canvas, x2, py0+12, "TELEMETRIA")

    acc_hud  = datos.get("accion_actual", "DE_PIE")
    conf_acc = datos.get("confianza_accion", 0.0)
    c_acc    = AnalizadorAcciones.COLORES_ACCION.get(acc_hud, (200, 200, 200))
    cv2.putText(canvas, acc_hud, (x2, py0+36), _FS, 0.50, c_acc, 1, cv2.LINE_AA)
    _barra_glow(canvas, x2, py0+40, col_w-28, 6, conf_acc, c_acc, f"{int(conf_acc*100)}%")

    kpts_n = datos.get("kpts_count", 0)
    c_k = _C["verde"] if kpts_n >= 13 else (_C["acento"] if kpts_n > 5 else _C["muted"])
    cv2.putText(canvas, f"KPTS  {kpts_n}/17", (x2, py0+62), _F, 0.37, c_k, 1, cv2.LINE_AA)

    # Conteo objetos
    conteo = datos.get("conteo_objetos", {})
    cv2.putText(canvas, "OBJETOS", (x2, py0+80), _F, 0.32, _C["muted"], 1, cv2.LINE_AA)
    if conteo:
        oy = py0 + 96
        for clase, cnt in list(conteo.items())[:5]:
            c_o = _C["acento2"] if clase.upper() in ["PERSON","PERSONA"] else _C["texto"]
            cv2.putText(canvas, f" {clase[:11]}  {cnt}", (x2, oy), _F, 0.34, c_o, 1, cv2.LINE_AA)
            oy += 16
    else:
        cv2.putText(canvas, " --", (x2, py0+96), _F, 0.34, _C["muted"], 1, cv2.LINE_AA)

    # Nivel de amenaza con pastilla de color
    amenaza = 0
    if datos.get("peligro_choque", False): amenaza = 3
    elif acc_hud in ("CAYENDO", "ARROJANDO"): amenaza = 2
    elif acc_hud in ("CORRIENDO", "BRAZO_IZQ_ARRIBA", "BRAZO_DER_ARRIBA"): amenaza = 1
    amenaza_lbl = ["BAJO", "MEDIO", "ALTO", "CRITICO"][amenaza]
    amenaza_col = [_C["verde"], _C["acento"], _C["naranja"], _C["rojo"]][amenaza]
    _rect_redondeado(canvas, (x2, py0+178), (x2+col_w-28, py0+196),
                     tuple(int(v*0.20) for v in amenaza_col), -1, 4)
    _rect_redondeado(canvas, (x2, py0+178), (x2+col_w-28, py0+196), amenaza_col, 1, 4)
    cv2.putText(canvas, f"AMENAZA  {amenaza_lbl}", (x2+6, py0+192),
                _FS, 0.40, amenaza_col, 1, cv2.LINE_AA)

    # ── COL 3 ─ OSCILOSCOPIO ────────────────────────────────────────────
    x3 = cols[3]
    _titulo_seccion(canvas, x3, py0+12, "OSCILOSCOPIO")
    dibujar_mini_grafica(canvas, x3, py0+16, col_w-20, 78,
                         historial_pid['x'], historial_pid['y'], historial_pid['z'],
                         titulo="X=YAW  Y=DIST  Z=ALT")

    # Leyenda con pastillas
    for i, (lbl, col) in enumerate([("YAW", (100,80,255)), ("DIST", (60,220,80)), ("ALT", (40,160,255))]):
        lx = x3 + i * (col_w // 3)
        cv2.circle(canvas, (lx+5, py0+106), 3, col, -1)
        cv2.putText(canvas, lbl, (lx+12, py0+109), _F, 0.28, col, 1, cv2.LINE_AA)

    # Re-ID sparkline
    cv2.putText(canvas, "Re-ID", (x3, py0+124), _F, 0.32, _C["morado"], 1, cv2.LINE_AA)
    dibujar_sparkline(canvas, x3, py0+128, col_w-20, 20,
                      historial_pid['reid'], _C["morado"], 100.0)

    # Conf sparkline
    cv2.putText(canvas, "Conf", (x3, py0+158), _F, 0.32, _C["acento2"], 1, cv2.LINE_AA)
    dibujar_sparkline(canvas, x3, py0+162, col_w-20, 20,
                      historial_pid['conf'], _C["acento2"], 100.0)

    # ── COL 4 ─ STATUS PANEL ────────────────────────────────────────────
    x4 = cols[4]
    _titulo_seccion(canvas, x4, py0+12, "STATUS")

    # FPS sparkline grande
    dibujar_sparkline(canvas, x4, py0+18, col_w-20, 32,
                      historial_pid['fps'], c_fps, 65.0)
    cv2.putText(canvas, f"FPS {fps_actual}", (x4, py0+62), _F, 0.36, c_fps, 1, cv2.LINE_AA)

    # Dist sparkline
    cv2.putText(canvas, "DIST", (x4, py0+80), _F, 0.30, _C["acento2"], 1, cv2.LINE_AA)
    dibujar_sparkline(canvas, x4, py0+84, col_w-20, 26,
                      historial_pid['dist'], _C["acento2"], 8.0)

    # LEDs en pastilla 2×2
    bloqueado_led = modo and abs(datos.get('desp_x',0))<20 and abs(datos.get('desp_y',0))<20
    leds = [
        ("DET",  datos.get("detectado", False),      _C["verde"]),
        ("LOCK", bloqueado_led,                       _C["acento2"]),
        ("OBS",  datos.get("peligro_choque", False),  _C["rojo"]),
        ("AUTO", modo,                                _C["acento"]),
    ]
    for i, (lbl, estado, c_on) in enumerate(leds):
        lx = x4 + (i % 2) * (col_w // 2)
        ly = py0 + 122 + (i // 2) * 22
        _led_pill(canvas, lx, ly, lbl, estado, c_on, ancho=col_w//2-6, alto=14)



    # ── (La fila de nombres de galería se dibuja en dibujar_overlays_pantalla,
    #     sobre el negro del letterbox — opción A) ──────────────────────────

    # ── Banner de estado de BÚSQUEDA 360° — MOVIDO a dibujar_overlays_pantalla
    #    (se pinta sobre el negro superior, con tipografía PIL en vez del
    #     cv2.putText Hershey que ensuciaba el centro del video). ────────────


# ==========================================
# DETECCIÓN DE PANTALLA Y LETTERBOX
# ==========================================
def _obtener_resolucion_pantalla() -> tuple[int, int]:
    """
    Detecta la resolución real del monitor en píxeles físicos.

    PROBLEMA RETINA (macOS): tkinter devuelve resolución en puntos lógicos
    (p.ej. 1440×900 en un MacBook Pro 2880×1800). OpenCV recibe la ventana
    en píxeles físicos, así que letterbox calculaba el centrado con la mitad
    del tamaño real → imagen en esquina superior izquierda.

    SOLUCIÓN: en macOS se usa primero AppKit (pyobjc) que devuelve el tamaño
    en puntos lógicos Y el backingScaleFactor (factor Retina), y se multiplica.
    Como segundo método se parsea system_profiler buscando "Retina" o la línea
    "UI Looks like" que da la resolución escalada vs la nativa, y se elige la
    nativa. tkinter queda como último recurso sólo en Linux/Windows donde no
    hay pantallas Retina con este problema.
    """
    import platform
    sistema = platform.system()

    # ── Método 1 (macOS): AppKit → píxeles físicos con factor Retina ─────
    if sistema == "Darwin":
        try:
            from AppKit import NSScreen  # pip install pyobjc-framework-Cocoa
            pantalla = NSScreen.mainScreen()
            frame    = pantalla.frame()
            escala   = pantalla.backingScaleFactor()   # 2.0 en Retina, 1.0 en no-Retina
            ancho = int(frame.size.width  * escala)
            alto  = int(frame.size.height * escala)
            if ancho > 0 and alto > 0:
                print(f"🖥️  Pantalla detectada vía AppKit: {ancho}×{alto} "
                      f"(factor Retina ×{escala:.0f})")
                return ancho, alto
        except Exception:
            pass

        # ── Método 2 (macOS): system_profiler — resolución nativa ─────────
        try:
            import subprocess as _sp, re as _re
            salida = _sp.check_output(
                ["system_profiler", "SPDisplaysDataType"], timeout=4, text=True)
            # Buscar "Resolution: ANCHO x ALTO Retina" (píxeles físicos)
            # o simplemente la primera línea "Resolution:" si no hay Retina
            match_ret = _re.search(
                r"Resolution:\s*(\d+)\s*x\s*(\d+)\s*Retina", salida)
            match_std = _re.search(
                r"Resolution:\s*(\d+)\s*x\s*(\d+)", salida)
            match = match_ret or match_std
            if match:
                ancho, alto = int(match.group(1)), int(match.group(2))
                # system_profiler reporta puntos lógicos en pantallas Retina;
                # si la resolución es pequeña (≤1920) y hay "Retina" en la
                # salida, aplicar factor ×2 para obtener píxeles físicos.
                if match_ret and ancho <= 1920:
                    ancho *= 2
                    alto  *= 2
                print(f"🖥️  Pantalla detectada vía system_profiler: {ancho}×{alto}")
                return ancho, alto
        except Exception:
            pass

        # ── Método 3 (macOS): tkinter + factor de escala explícito ────────
        try:
            import tkinter as tk, subprocess as _sp
            root = tk.Tk()
            root.withdraw()
            ancho_logico = root.winfo_screenwidth()
            alto_logico  = root.winfo_screenheight()
            # Leer factor Retina desde defaults
            try:
                out = _sp.check_output(
                    ["defaults", "read", "-g", "AppleFontSmoothing"],
                    timeout=2, text=True, stderr=_sp.DEVNULL)
            except Exception:
                out = ""
            # Heurística: si la resolución lógica es ≤1920 y hay pantalla HiDPI,
            # multiplicar por 2. En caso de duda el factor se puede forzar manualmente.
            try:
                out2 = _sp.check_output(
                    ["system_profiler", "SPDisplaysDataType"], timeout=3, text=True)
                factor = 2 if "Retina" in out2 and ancho_logico <= 1920 else 1
            except Exception:
                factor = 1
            root.destroy()
            ancho = ancho_logico * factor
            alto  = alto_logico  * factor
            if ancho > 0 and alto > 0:
                print(f"🖥️  Pantalla detectada vía tkinter×{factor}: {ancho}×{alto}")
                return ancho, alto
        except Exception:
            pass

    # ── Método 4: tkinter genérico (Linux / Windows sin Retina) ──────────
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        ancho = root.winfo_screenwidth()
        alto  = root.winfo_screenheight()
        root.destroy()
        if ancho > 0 and alto > 0:
            print(f"🖥️  Pantalla detectada vía tkinter: {ancho}×{alto}")
            return ancho, alto
    except Exception:
        pass

    # ── Método 5: xrandr (Linux) ──────────────────────────────────────────
    try:
        import subprocess as _sp, re as _re
        salida = _sp.check_output(["xrandr"], timeout=3, text=True)
        match = _re.search(r"current\s+(\d+)\s*x\s*(\d+)", salida)
        if match:
            ancho, alto = int(match.group(1)), int(match.group(2))
            print(f"🖥️  Pantalla detectada vía xrandr: {ancho}×{alto}")
            return ancho, alto
    except Exception:
        pass

    print("⚠️  No se pudo detectar resolución — usando 1920×1080 por defecto.")
    return 1920, 1080


def _letterbox(imagen: np.ndarray, ancho_obj: int, alto_obj: int) -> tuple[np.ndarray, int, int, float]:
    """
    Escala 'imagen' para que quepa en (ancho_obj × alto_obj) manteniendo
    el aspect ratio. Rellena con negro donde haga falta.

    Devuelve:
        salida    — imagen final con las dimensiones objetivo
        offset_x  — píxeles de barra negra a la izquierda
        offset_y  — píxeles de barra negra arriba
        escala    — factor de escala aplicado (para transformar coords del mouse)
    """
    h_src, w_src = imagen.shape[:2]
    escala = min(ancho_obj / w_src, alto_obj / h_src)
    w_new  = int(w_src * escala)
    h_new  = int(h_src * escala)
    redimensionado = cv2.resize(imagen, (w_new, h_new), interpolation=cv2.INTER_LINEAR)
    salida   = np.zeros((alto_obj, ancho_obj, 3), dtype=np.uint8)
    offset_x = (ancho_obj - w_new) // 2
    offset_y = (alto_obj  - h_new) // 2
    salida[offset_y:offset_y + h_new, offset_x:offset_x + w_new] = redimensionado
    return salida, offset_x, offset_y, escala


# Variables globales para la transformación inversa del mouse en modo pantalla completa
_pantalla_ancho:  int   = 1920
_pantalla_alto:   int   = 1080
_lb_offset_x:     int   = 0
_lb_offset_y:     int   = 0
_lb_escala:       float = 1.0
_lb_canvas_ancho: int   = 640
_lb_canvas_alto:  int   = 570
_modo_fullscreen: bool  = True   # refleja si estamos en pantalla completa ahora mismo


def al_manejar_mouse(event, x, y, flags, param):
    global origen_drag, estado_manual, dim_actual_frame

    # Coordenadas CRUDAS de pantalla (antes de la conversión letterbox). Las
    # necesitamos para detectar clicks sobre los paneles dibujados en el negro
    # (opción A), cuyas zonas se registran en espacio de pantalla.
    x_pantalla, y_pantalla = x, y

    # === SELECCIÓN DE NOMBRE EN EL NEGRO (zonas en espacio de PANTALLA) ===
    # Estos botones se dibujan sobre la imagen final (con letterbox), así que su
    # zona clicable vive en coordenadas de pantalla. Hay que comprobarlas ANTES
    # de la conversión a canvas, porque el clamp de abajo aplastaría el click del
    # negro contra el borde del video.
    if event == cv2.EVENT_LBUTTONDOWN:
        for z in _zonas_galeria_pantalla:
            if z["x1"] <= x_pantalla <= z["x2"] and z["y1"] <= y_pantalla <= z["y2"]:
                iniciar_busqueda_360(z["nombre"])
                return

    # ── Transformación inversa letterbox ────────────────────────────────
    # En pantalla completa las coords del mouse vienen en el espacio de la
    # imagen letterboxed (pantalla física). Hay que mapearlas al canvas nativo.
    if _modo_fullscreen and _lb_escala > 0:
        # Quitar el offset de las barras negras
        x_canvas = (x - _lb_offset_x) / _lb_escala
        y_canvas = (y - _lb_offset_y) / _lb_escala
        # Clamp dentro del canvas nativo
        x = int(max(0, min(_lb_canvas_ancho - 1, x_canvas)))
        y = int(max(0, min(_lb_canvas_alto  - 1, y_canvas)))
    # ────────────────────────────────────────────────────────────────────

    # === SELECCIÓN DE OBJETIVO DESDE LA GALERÍA (fallback canvas) ===
    # Compatibilidad: si por alguna razón el panel se dibuja dentro del canvas
    # (modo ventana sin letterbox), seguimos soportando zonas en espacio canvas.
    if event == cv2.EVENT_LBUTTONDOWN:
        for z in _zonas_galeria_click:
            if z["x1"] <= x <= z["x2"] and z["y1"] <= y <= z["y2"]:
                iniciar_busqueda_360(z["nombre"])
                return

    # === FIJAR OBJETIVO (CLICK DERECHO) ===
    if event == cv2.EVENT_RBUTTONDOWN:
        ancho_frame, alto_frame = dim_actual_frame
        if y < alto_frame:
            with candado_datos:
                estado_manual["click_seleccion"] = (x, y)
        return

    with candado_datos:
        seg = modo_seguimiento
        nav = nav_estado["navegando"]
    if seg or nav: return

    ancho_frame, alto_frame = dim_actual_frame
    if ancho_frame == 0: return

    mx, my = int((x / ancho_frame) * TEL_ANCHO), int((y / alto_frame) * TEL_ALTO)

    if event == cv2.EVENT_LBUTTONDOWN:
        origen_drag = (mx, my)
        cx = JOY_IZQ_X if mx < TEL_ANCHO / 2 else JOY_DER_X
        cy = JOY_IZQ_Y if mx < TEL_ANCHO / 2 else JOY_DER_Y
        with candado_datos:
            estado_manual.update({"es_tap": True, "centro_x": cx, "centro_y": cy})

    elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
        dx, dy = mx - origen_drag[0], my - origen_drag[1]
        if abs(dx) > 20 or abs(dy) > 20:
            with candado_datos:
                estado_manual.update({"es_tap": False, "activo": True,
                                      "destino_x": estado_manual["centro_x"] + dx,
                                      "destino_y": estado_manual["centro_y"] + dy})

    elif event == cv2.EVENT_LBUTTONUP:
        with candado_datos:
            estado_manual["activo"] = False
            es_tap = estado_manual.get("es_tap", False)
        if es_tap:
            motor_dron.enviar_toque(mx, my)

def bucle_interfaz_opencv():
    global tiempo_anterior_fps, fps_suavizado, dim_actual_frame, modo_seguimiento
    global ultimo_frame_jpg
    global _pantalla_ancho, _pantalla_alto
    global _lb_offset_x, _lb_offset_y, _lb_escala
    global _lb_canvas_ancho, _lb_canvas_alto, _modo_fullscreen

    # ── Detectar resolución de pantalla ──────────────────────────────────
    _pantalla_ancho, _pantalla_alto = _obtener_resolucion_pantalla()

    nombre_ventana = "Estacion Control Dron"
    cv2.namedWindow(nombre_ventana, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(nombre_ventana, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    _modo_fullscreen = True
    pantalla_completa = True
    cv2.setMouseCallback(nombre_ventana, al_manejar_mouse)

    print("🚀 SISTEMA OPENCV NATIVO INICIADO")
    print("   Teclas: [Q] Salir  [T] Auto/Manual  [F] Pantalla completa  [R] Reconectar  [Espacio] Stop")
    if motor_dron.sin_telefono:
        print("📷 Arrancado en MODO CÁMARA LOCAL — presiona 'R' para reconectar.")

    # HUD militar retro: panel inferior sólido de 210px con las 5 columnas
    # (SISTEMA, VECTORES PID, TELEMETRIA, OSCILOSCOPIO, STATUS). El video va
    # arriba y el panel debajo, todo dentro del mismo canvas nativo.
    ALTO_PANEL_DATOS = 210

    _ultimo_frame_id_visto = -1   # para saltar reprocesado de frames repetidos

    def _procesar_tecla(tecla, pantalla_completa):
        """Maneja teclado. Devuelve el nuevo valor de pantalla_completa.
        Se llama desde ambos caminos (frame nuevo y frame repetido) para que
        todas las teclas respondan aunque scrcpy no haya entregado frame nuevo."""
        global modo_seguimiento, _modo_fullscreen
        if tecla == ord('q'):
            evento_apagado.set()
        elif tecla == ord('t'):
            with candado_datos: modo_seguimiento = not modo_seguimiento
        elif tecla == ord('f') or tecla == ord('F'):
            if pantalla_completa:
                cv2.setWindowProperty(nombre_ventana, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                pantalla_completa = False
                _modo_fullscreen  = False
                print("🖥️  Modo ventana normal")
            else:
                cv2.setWindowProperty(nombre_ventana, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                pantalla_completa = True
                _modo_fullscreen  = True
                print("🖥️  Pantalla completa")
        elif tecla == ord('r') or tecla == ord('R'):
            print("🔄 Reconexión manual solicitada por el usuario...")
            motor_dron.conectar()
        elif tecla == ord('d') or tecla == ord('D'):
            global MODO_PRESENTACION
            MODO_PRESENTACION = not MODO_PRESENTACION
            print(f"🎬 Modo presentación: {'ON' if MODO_PRESENTACION else 'OFF (debug)'}")
        elif tecla == ord(' '):
            detener_dron()
        return pantalla_completa

    while not evento_apagado.is_set():
        success, frame, fid = motor_dron.read_con_id()

        # OPT #1: si scrcpy aún no ha entregado un frame NUEVO, no reprocesamos
        # nada (ni HUD, ni imshow, ni JPEG). El bucle de scrcpy entrega frames
        # más lento que la velocidad a la que este bucle podría girar, así que
        # sin esto recodificábamos el mismo frame muchas veces, quemando un core
        # entero y contando "FPS" fantasma. Sólo procesamos cuando fid cambia.
        if not success or frame is None or fid == _ultimo_frame_id_visto:
            tecla = cv2.waitKey(5) & 0xFF
            pantalla_completa = _procesar_tecla(tecla, pantalla_completa)
            continue

        _ultimo_frame_id_visto = fid

        # FPS real: ahora mide frames NUEVOS por segundo (no giros del bucle).
        # El +1e-3 evita división por cero sin inflar el número artificialmente.
        t_act = time.time()
        dt = t_act - tiempo_anterior_fps
        if dt > 1e-3:
            fps_instant = 1.0 / dt
            fps_suavizado = int(FPS_ALPHA * fps_suavizado + (1.0 - FPS_ALPHA) * fps_instant)
        tiempo_anterior_fps = t_act

        if True:
            # dim_actual_frame siempre refleja el tamaño del VIDEO (para el mouse)
            dim_actual_frame = (frame.shape[1], frame.shape[0])

            with candado_datos:
                seg         = modo_seguimiento
                datos_copia = datos_vuelo.copy()
                cajas_local = list(cajas_ia)
                kpts_local  = list(cajas_pose)
                kpts_todas  = [k.copy() for k in cajas_pose_todas]
                nombre_hud  = nombre_objetivo
                # Snapshot de identificaciones multi-persona para que el HUD
                # dibuje un recuadro+nombre sobre el rostro de cada uno. Se
                # adjunta a datos_copia para no cambiar la firma de dibujar_hud_inferior.
                datos_copia["personas_identificadas"] = [dict(p) for p in personas_identificadas]
                # Telemetría de estado para la barra superior en la FRANJA NEGRA
                # (dibujar_overlays_pantalla). Se adjunta aquí para no cambiar la
                # firma de la función. _hud_n_personas lo rellena dibujar_hud_inferior.
                datos_copia["_hud_modo"]   = seg
                datos_copia["_hud_fps"]    = fps_suavizado
                datos_copia["_hud_nombre"] = nombre_hud
                # FIX race condition: historial_pid se escribe bajo el mismo lock
                # que lo protege en telemetria_sse, evitando RuntimeError por
                # mutación concurrente de las deque desde dos hilos distintos.
                historial_pid['x'].append(datos_copia.get('desp_x', 0))
                historial_pid['y'].append(datos_copia.get('desp_y', 0))
                historial_pid['z'].append(datos_copia.get('desp_z', 0))
                historial_pid['fps'].append(fps_suavizado)
                historial_pid['reid'].append(round(float(datos_copia.get('reid_score', 0.0)) * 100, 1))
                historial_pid['conf'].append(round(float(datos_copia.get('conf_deteccion', 0.0)) * 100, 1))
                historial_pid['dist'].append(float(datos_copia.get('dist_estimada_m', 0.0)))

            # Overlays YOLO y pose sobre el frame (estilo retro: cuadro azul
            # con etiqueta de clase + confianza, keypoints en amarillo). La
            # tecla 'D' alterna mostrarlos u ocultarlos para una vista limpia.
            if not MODO_PRESENTACION:
                if cajas_local and cajas_local[0].boxes:
                    nc = cajas_local[0].names
                    for box in cajas_local[0].boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 1)
                        cv2.putText(frame,
                                    f"{nc[int(box.cls[0])].upper()} {int(box.conf[0]*100)}%",
                                    (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, (0, 255, 0), 1)

                # Esqueleto minimalista de TODAS las personas en pantalla.
                # kpts_todas viene del motor de pose multi-persona; kpts_local
                # es el del objetivo (puede coincidir con uno de ellos, pero
                # dibujarlo dos veces no se nota porque son los mismos puntos).
                for esqueleto in kpts_todas:
                    _dibujar_esqueleto(frame, esqueleto)
                # Fallback: si por timing el motor multi-persona aún no llenó la
                # lista pero sí hay pose del objetivo, dibujarla igual.
                if not kpts_todas and kpts_local and len(kpts_local) > 0:
                    _dibujar_esqueleto(frame, kpts_local[0])

            # ── Canvas nativo: video arriba + panel HUD retro abajo ───────
            alto_v, ancho_v = frame.shape[:2]
            if ALTO_PANEL_DATOS > 0:
                canvas = np.zeros((alto_v + ALTO_PANEL_DATOS, ancho_v, 3), dtype=np.uint8)
                canvas[0:alto_v, 0:ancho_v] = frame
            else:
                canvas = frame
            dibujar_hud_inferior(canvas, alto_v, seg, datos_copia, fps_suavizado, nombre_hud)

            # Actualizar dimensiones nativas del canvas para el callback del mouse
            _lb_canvas_ancho = ancho_v
            _lb_canvas_alto  = alto_v + ALTO_PANEL_DATOS

            # ── Letterbox: escalar a pantalla manteniendo aspect ratio ────
            if pantalla_completa:
                mostrar, _lb_offset_x, _lb_offset_y, _lb_escala = _letterbox(
                    canvas, _pantalla_ancho, _pantalla_alto)
            else:
                mostrar = canvas
                _lb_offset_x, _lb_offset_y, _lb_escala = 0, 0, 1.0

            cv2.imshow(nombre_ventana, mostrar)

            # Stream web (OPT #5): sólo codificamos JPEG si hay alguien mirando
            # el dashboard. Sin clientes, nos ahorramos un imencode por frame.
            with candado_clientes_web:
                hay_clientes = clientes_web > 0
            if hay_clientes:
                try:
                    ok, buf = cv2.imencode('.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, 55])
                    if ok:
                        with candado_frame_web:
                            ultimo_frame_jpg = buf.tobytes()
                        evento_nuevo_frame.set()
                except Exception as e:
                    print(f"⚠️ Error codificando frame: {e}")

        tecla = cv2.waitKey(1) & 0xFF
        pantalla_completa = _procesar_tecla(tecla, pantalla_completa)

    cv2.destroyAllWindows()


# ==========================================
# 11. DASHBOARD WEB DE TELEMETRÍA
# ==========================================
_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Centro Control Dron — Telemetría</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg:      #06090e;
  --bg2:     #0b1018;
  --bg3:     #0f1825;
  --border:  #1a2e48;
  --accent:  #38bdf8;
  --green:   #4ade80;
  --yellow:  #facc15;
  --red:     #f87171;
  --orange:  #fb923c;
  --purple:  #a78bfa;
  --text:    #d0e4f4;
  --muted:   #5a7a9a;
}
body {
  background: var(--bg);
  color: var(--text);
  font-family: 'Courier New', monospace;
  padding: 10px 14px;
  min-height: 100vh;
  font-size: 13px;
}

/* ── HEADER ── */
.header {
  display: flex; justify-content: space-between; align-items: center;
  border-bottom: 1px solid var(--border);
  padding-bottom: 8px; margin-bottom: 12px;
}
.header h1 { color: var(--accent); font-size: 1rem; letter-spacing: 3px; text-transform: uppercase; }
.header-right { display: flex; gap: 16px; align-items: center; }
#uptime-display { color: var(--muted); font-size: 0.75rem; }
#conn-led { width: 8px; height: 8px; border-radius: 50%; background: #333; }
#conn-led.ok  { background: var(--green);  box-shadow: 0 0 6px var(--green); }
#conn-led.err { background: var(--red);    box-shadow: 0 0 6px var(--red); }

/* ── LAYOUT PRINCIPAL ── */
.main-grid {
  display: grid;
  grid-template-columns: 1fr 260px;
  grid-template-rows: auto auto auto;
  gap: 10px;
}
.video-panel  { grid-column: 1; grid-row: 1; }
.telemetry-panel { grid-column: 2; grid-row: 1 / 3; }
.charts-row   { grid-column: 1; grid-row: 2; }
.bottom-row   { grid-column: 1 / -1; grid-row: 3; }

@media (max-width: 1000px) {
  .main-grid { grid-template-columns: 1fr; }
  .telemetry-panel { grid-column: 1; grid-row: auto; }
  .charts-row, .bottom-row { grid-column: 1; }
}

/* ── PANEL BASE ── */
.panel {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
}
.panel-title {
  color: var(--accent);
  font-size: 0.72rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  margin-bottom: 8px;
  padding-bottom: 5px;
  border-bottom: 1px solid var(--border);
}

/* ── VIDEO ── */
#video { width: 100%; border-radius: 6px; display: block; }

/* ── STATUS BAR ── */
.status-bar {
  display: flex; gap: 8px; flex-wrap: wrap; margin-top: 6px;
}
.status-chip {
  display: flex; align-items: center; gap: 5px;
  background: var(--bg3); border: 1px solid var(--border);
  border-radius: 20px; padding: 3px 10px;
  font-size: 0.72rem;
}
.dot { width: 7px; height: 7px; border-radius: 50%; }
.dot-green  { background: var(--green); }
.dot-yellow { background: var(--yellow); }
.dot-red    { background: var(--red); }
.dot-off    { background: #2a3a4a; }
.dot-purple { background: var(--purple); }

/* ── TELEMETRY METRICS ── */
.metric {
  display: flex; justify-content: space-between; align-items: center;
  padding: 5px 2px; border-bottom: 1px solid #111c28;
  font-size: 0.78rem; gap: 6px;
}
.metric:last-child { border-bottom: none; }
.label { color: var(--muted); white-space: nowrap; }
.val   { font-weight: bold; color: var(--text); text-align: right; }
.val-ok     { color: var(--green); }
.val-warn   { color: var(--yellow); }
.val-alert  { color: var(--red); }
.val-purple { color: var(--purple); }
.val-orange { color: var(--orange); }

/* ── BARRAS ── */
.bar-wrap { width: 100%; background: #0d1824; border-radius: 3px; height: 5px; margin-top: 3px; overflow: hidden; }
.bar-fill  { height: 100%; border-radius: 3px; transition: width 0.3s; width: 0%; }
.bar-green  { background: var(--green); }
.bar-yellow { background: var(--yellow); }
.bar-red    { background: var(--red); }
.bar-purple { background: var(--purple); }
.bar-blue   { background: var(--accent); }

/* ── CHARTS GRID ── */
.charts-3col {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
}
.charts-2col {
  display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px;
}

/* ── ALERTAS Y BANNERS ── */
#alert-banner {
  display: none;
  background: #3b0000; border: 1px solid var(--red);
  color: var(--red); border-radius: 6px; padding: 7px 12px;
  text-align: center; font-weight: bold; margin-top: 7px;
  animation: blink 0.5s step-end infinite;
  font-size: 0.82rem;
}
@keyframes blink { 50% { opacity: 0.25; } }
#modo-banner {
  margin-top: 7px; padding: 7px 10px; border-radius: 6px;
  text-align: center; font-size: 0.82rem; font-weight: bold;
  letter-spacing: 1px; transition: all 0.3s;
}
.modo-auto   { background: #042010; border: 1px solid var(--green);  color: var(--green); }
.modo-manual { background: #1a1100; border: 1px solid var(--yellow); color: var(--yellow); }

/* ── THREAT LEVEL ── */
.threat-container { margin-top: 7px; }
.threat-label { color: var(--muted); font-size: 0.7rem; margin-bottom: 4px; }
.threat-bars { display: flex; gap: 3px; }
.threat-seg {
  flex: 1; height: 10px; border-radius: 2px;
  background: #0d1824; transition: background 0.3s;
}
.t-active-0 { background: var(--green); }
.t-active-1 { background: var(--yellow); }
.t-active-2 { background: var(--orange); }
.t-active-3 { background: var(--red); box-shadow: 0 0 8px var(--red); }

/* ── ACCION ── */
.val-accion-cayendo   { color: var(--red);    animation: blink 0.5s step-end infinite; }
.val-accion-arrojando { color: var(--orange); font-weight: bold; }
.val-accion-corriendo { color: var(--yellow); }
.val-accion-caminando { color: var(--accent); }
.val-accion-agachado  { color: #a3e635; }
.val-accion-de-pie    { color: var(--muted); }
.val-accion-sentado   { color: #f0abfc; }
.val-accion-brazo-izq-arriba { color: #93c5fd; font-weight: bold; }
.val-accion-brazo-der-arriba { color: #60a5fa; font-weight: bold; }

/* ── CONTEO ── */
.conteo-item { display:flex; justify-content:space-between; padding: 3px 0; border-bottom: 1px solid #0d1824; font-size: 0.74rem; }
.conteo-clase { color: var(--accent); }
.conteo-valor { color: var(--green); }

/* ── GAUGE MINI ── */
.gauge-row { display: flex; gap: 8px; margin-top: 6px; }
.gauge-box {
  flex: 1; background: var(--bg3); border: 1px solid var(--border);
  border-radius: 6px; padding: 6px 8px; text-align: center;
}
.gauge-val { font-size: 1.2rem; font-weight: bold; line-height: 1; }
.gauge-lbl { font-size: 0.62rem; color: var(--muted); margin-top: 2px; }

footer { margin-top: 10px; text-align: right; font-size: 0.65rem; color: #2a3a50; }
</style>
</head>
<body>

<!-- HEADER -->
<div class="header">
  <h1>🚁 Centro de Control · Dron AI</h1>
  <div class="header-right">
    <span id="uptime-display">UP: 00:00:00</span>
    <span id="conn-led" title="Conexión SSE"></span>
  </div>
</div>

<div class="main-grid">

  <!-- ── VIDEO PRINCIPAL ── -->
  <div class="panel video-panel">
    <div class="panel-title">📡 Stream de Video en Vivo</div>
    <img id="video" src="/video_feed" alt="Stream">
    <!-- Status chips debajo del video -->
    <div class="status-bar">
      <div class="status-chip"><div class="dot" id="chip-det"></div><span id="chip-det-txt">SIN OBJETIVO</span></div>
      <div class="status-chip"><div class="dot" id="chip-modo-dot"></div><span id="chip-modo-txt">MANUAL</span></div>
      <div class="status-chip"><div class="dot" id="chip-obs-dot"></div><span id="chip-obs-txt">ZONA LIBRE</span></div>
      <div class="status-chip"><div class="dot" id="chip-reid-dot"></div><span id="chip-reid-txt">Re-ID OFF</span></div>
    </div>
  </div>

  <!-- ── PANEL TELEMETRÍA DERECHO ── -->
  <div class="panel telemetry-panel" style="display:flex; flex-direction:column; gap:0;">

    <div class="panel-title">📊 Telemetría en Vivo</div>

    <!-- Gauges rápidos -->
    <div class="gauge-row">
      <div class="gauge-box">
        <div class="gauge-val" id="g-fps" style="color:var(--green)">—</div>
        <div class="gauge-lbl">FPS</div>
      </div>
      <div class="gauge-box">
        <div class="gauge-val" id="g-conf" style="color:var(--accent)">—</div>
        <div class="gauge-lbl">CONF%</div>
      </div>
      <div class="gauge-box">
        <div class="gauge-val" id="g-dist" style="color:var(--yellow)">—</div>
        <div class="gauge-lbl">DIST(m)</div>
      </div>
    </div>

    <!-- Métricas -->
    <div style="margin-top:8px;">
      <div class="metric"><span class="label">Objetivo</span><span id="target" class="val">—</span></div>
      <div class="metric"><span class="label">Detectado</span><span id="detectado" class="val">—</span></div>

      <div class="metric" style="flex-direction:column; align-items:stretch;">
        <div style="display:flex; justify-content:space-between;">
          <span class="label">Confianza Det.</span><span id="conf-pct" class="val">—</span>
        </div>
        <div class="bar-wrap"><div class="bar-fill bar-blue" id="conf-bar"></div></div>
      </div>

      <div class="metric"><span class="label">Dist. estimada</span><span id="dist-val" class="val val-warn">—</span></div>
      <div class="metric"><span class="label">Frames perdidos</span><span id="fp-val" class="val">—</span></div>
      <div class="metric"><span class="label">Keypoints pose</span><span id="kpts-val" class="val">—</span></div>

      <div class="metric"><span class="label">ΔX (yaw)</span><span id="desp_x" class="val">—</span></div>
      <div class="metric"><span class="label">ΔY (dist)</span><span id="desp_y" class="val">—</span></div>
      <div class="metric"><span class="label">ΔZ (altura)</span><span id="desp_z" class="val">—</span></div>
      <div class="metric"><span class="label">Vel. objetivo X</span><span id="vel-x" class="val">—</span></div>
      <div class="metric"><span class="label">Vel. objetivo Y</span><span id="vel-y" class="val">—</span></div>

      <div class="metric"><span class="label">Acción</span><span id="accion" class="val">—</span></div>
      <div class="metric"><span class="label">Último gesto</span><span id="gesto" class="val">—</span></div>

      <div class="metric" style="flex-direction:column; align-items:stretch;">
        <div style="display:flex; justify-content:space-between;">
          <span class="label">Re-ID score</span><span id="reid_pct" class="val val-purple">—</span>
        </div>
        <div class="bar-wrap"><div class="bar-fill bar-purple" id="reid_bar"></div></div>
      </div>

      <!-- Registro táctico -->
      <div style="margin-top:8px;">
        <div class="panel-title" style="margin-bottom:5px;">🛰️ Registro Táctico</div>
        <div id="lista-conteo"><span class="label" style="font-size:0.72rem;">Esperando datos...</span></div>
      </div>
    </div>

    <!-- Nivel de Amenaza -->
    <div class="threat-container">
      <div class="threat-label">NIVEL DE AMENAZA</div>
      <div class="threat-bars">
        <div class="threat-seg" id="t0"></div>
        <div class="threat-seg" id="t1"></div>
        <div class="threat-seg" id="t2"></div>
        <div class="threat-seg" id="t3"></div>
      </div>
      <div style="text-align:right; font-size:0.68rem; margin-top:3px;" id="threat-txt">BAJO</div>
    </div>

    <div id="alert-banner">⚠️ OBSTÁCULO INMINENTE</div>
    <div id="modo-banner" class="modo-manual">MODO: MANUAL ✋</div>
  </div>

  <!-- ── FILA DE GRÁFICAS ── -->
  <div class="charts-row">
    <div class="charts-3col">
      <!-- Chart 1: Osciloscopio PID -->
      <div class="panel">
        <div class="panel-title">📈 Vectores PID</div>
        <canvas id="pidChart" height="80"></canvas>
      </div>
      <!-- Chart 2: FPS history -->
      <div class="panel">
        <div class="panel-title">⚡ Historia FPS</div>
        <canvas id="fpsChart" height="80"></canvas>
      </div>
      <!-- Chart 3: Re-ID score history -->
      <div class="panel">
        <div class="panel-title">🔍 Re-ID Score (%)</div>
        <canvas id="reidChart" height="80"></canvas>
      </div>
    </div>

    <div class="charts-2col">
      <!-- Chart 4: Confianza detección -->
      <div class="panel">
        <div class="panel-title">🎯 Confianza Detección (%)</div>
        <canvas id="confChart" height="70"></canvas>
      </div>
      <!-- Chart 5: Distancia estimada -->
      <div class="panel">
        <div class="panel-title">📏 Distancia Estimada (m)</div>
        <canvas id="distChart" height="70"></canvas>
      </div>
    </div>
  </div>

</div><!-- /main-grid -->

<footer>Centro de Control Dron · actualización 5 Hz · todos los datos en tiempo real</footer>

<script>
const $ = id => document.getElementById(id);
const FRAMES = 80;
const CHART_DEFAULTS = {
  responsive: true,
  animation: false,
  interaction: { intersect: false },
  plugins: { legend: { labels: { color: '#5a7a9a', font: { size: 10 } } } },
  scales: {
    x: { display: false },
    y: { grid: { color: '#0d1824' }, ticks: { color: '#5a7a9a', font: { size: 9 } } }
  }
};

function mkChart(id, datasets, yMin, yMax) {
  return new Chart($(id).getContext('2d'), {
    type: 'line',
    data: { labels: Array(FRAMES).fill(''), datasets },
    options: { ...CHART_DEFAULTS,
      scales: { ...CHART_DEFAULTS.scales,
        y: { ...CHART_DEFAULTS.scales.y, min: yMin, max: yMax }
      }
    }
  });
}

// Gráfica PID
const pidChart = mkChart('pidChart', [
  { label:'Yaw(X)', borderColor:'#3b82f6', data:Array(FRAMES).fill(0), borderWidth:1.5, pointRadius:0, tension:0.2, fill:false },
  { label:'Dist(Y)', borderColor:'#4ade80', data:Array(FRAMES).fill(0), borderWidth:1.5, pointRadius:0, tension:0.2, fill:false },
  { label:'Alt(Z)',  borderColor:'#fb923c', data:Array(FRAMES).fill(0), borderWidth:1.5, pointRadius:0, tension:0.2, fill:false },
], -360, 360);

// Gráfica FPS
const fpsChart = mkChart('fpsChart', [
  { label:'FPS', borderColor:'#4ade80', backgroundColor:'rgba(74,222,128,0.07)',
    data:Array(FRAMES).fill(0), borderWidth:1.5, pointRadius:0, tension:0.3, fill:true },
], 0, 65);

// Gráfica Re-ID
const reidChart = mkChart('reidChart', [
  { label:'Re-ID%', borderColor:'#a78bfa', backgroundColor:'rgba(167,139,250,0.08)',
    data:Array(FRAMES).fill(0), borderWidth:1.5, pointRadius:0, tension:0.3, fill:true },
], 0, 100);

// Gráfica Confianza
const confChart = mkChart('confChart', [
  { label:'Conf%', borderColor:'#38bdf8', backgroundColor:'rgba(56,189,248,0.08)',
    data:Array(FRAMES).fill(0), borderWidth:1.5, pointRadius:0, tension:0.3, fill:true },
], 0, 100);

// Gráfica Distancia
const distChart = mkChart('distChart', [
  { label:'Dist(m)', borderColor:'#facc15', backgroundColor:'rgba(250,204,21,0.07)',
    data:Array(FRAMES).fill(0), borderWidth:1.5, pointRadius:0, tension:0.3, fill:true },
], 0, 8);

// Helper: push + shift en todas las series de un chart
function pushChart(chart, ...values) {
  values.forEach((v, i) => {
    chart.data.datasets[i].data.shift();
    chart.data.datasets[i].data.push(v);
  });
  chart.update();
}

// Reemplazar toda la data de un chart con el historial recibido
function syncHistory(chart, ...arrs) {
  arrs.forEach((arr, i) => {
    if (!arr || arr.length === 0) return;
    chart.data.datasets[i].data = arr.slice(-FRAMES);
  });
  chart.update();
}

// Uptime formateado
function fmtUptime(s) {
  const h = Math.floor(s/3600), m = Math.floor((s%3600)/60), ss = s%60;
  return `UP: ${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}:${String(ss).padStart(2,'0')}`;
}

// Nivel de amenaza
function updateThreat(d) {
  let lvl = 0;
  if (d.peligro) lvl = 3;
  else if (d.accion_actual === 'CAYENDO' || d.accion_actual === 'ARROJANDO') lvl = 2;
  else if (['CORRIENDO','BRAZO_IZQ_ARRIBA','BRAZO_DER_ARRIBA'].includes(d.accion_actual)) lvl = 1;
  const lbls = ['BAJO','MEDIO','ALTO','CRÍTICO'];
  const cols = ['#042010','#1a1100','#1a0a00','#3b0000'];
  for (let i = 0; i < 4; i++) {
    const el = $('t'+i);
    el.className = 'threat-seg' + (i <= lvl ? ` t-active-${lvl}` : '');
  }
  $('threat-txt').textContent = lbls[lvl];
  $('threat-txt').style.color = ['var(--green)','var(--yellow)','var(--orange)','var(--red)'][lvl];
}

const evtSource = new EventSource('/telemetria');

evtSource.onopen = () => { $('conn-led').className = 'ok'; };
evtSource.onerror = () => {
  $('conn-led').className = 'err';
  $('target').textContent = 'Sin conexión…';
};

evtSource.onmessage = function(e) {
  const d = JSON.parse(e.data);

  // Uptime
  $('uptime-display').textContent = fmtUptime(d.uptime || 0);

  // ── GAUGES ──
  const gFps = $('g-fps');
  gFps.textContent = d.fps;
  gFps.style.color = d.fps > 40 ? 'var(--green)' : d.fps > 20 ? 'var(--yellow)' : 'var(--red)';

  const gConf = $('g-conf');
  const confPct = Math.round((d.conf_deteccion||0)*100);
  gConf.textContent = confPct + '%';
  gConf.style.color = confPct > 70 ? 'var(--green)' : confPct > 45 ? 'var(--yellow)' : 'var(--red)';

  const gDist = $('g-dist');
  gDist.textContent = (d.dist_estimada_m||0).toFixed(1);
  gDist.style.color = d.detectado ? 'var(--yellow)' : 'var(--muted)';

  // ── MÉTRICAS ──
  $('target').textContent = d.target;
  $('detectado').innerHTML = d.detectado
    ? '<span class="dot dot-green" style="display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:4px;"></span>SÍ'
    : '<span class="dot dot-off" style="display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:4px;"></span>NO';
  $('detectado').className = 'val ' + (d.detectado ? 'val-ok' : '');

  const confEl = $('conf-pct');
  confEl.textContent = confPct + '%';
  confEl.className = 'val ' + (confPct > 70 ? 'val-ok' : confPct > 45 ? 'val-warn' : 'val-alert');
  $('conf-bar').style.width = confPct + '%';
  $('conf-bar').className = 'bar-fill ' + (confPct > 70 ? 'bar-green' : confPct > 45 ? 'bar-yellow' : 'bar-red');

  $('dist-val').textContent = d.detectado ? (d.dist_estimada_m||0).toFixed(1) + ' m' : '—';
  $('fp-val').textContent = (d.frames_perdidos||0) + ' f';
  $('fp-val').className = 'val ' + ((d.frames_perdidos||0)===0 ? 'val-ok' : (d.frames_perdidos||0)<5 ? 'val-warn' : 'val-alert');
  $('kpts-val').textContent = (d.kpts_count||0) + '/17';
  $('kpts-val').className = 'val ' + ((d.kpts_count||0)>=13 ? 'val-ok' : (d.kpts_count||0)>5 ? 'val-warn' : '');

  $('desp_x').textContent = (d.desp_x >= 0 ? '+' : '') + d.desp_x;
  $('desp_y').textContent = (d.desp_y >= 0 ? '+' : '') + d.desp_y;
  $('desp_z').textContent = (d.desp_z >= 0 ? '+' : '') + d.desp_z;
  $('vel-x').textContent  = (d.vel_target_x||0).toFixed(1) + '%';
  $('vel-y').textContent  = (d.vel_target_y||0).toFixed(1) + '%';

  const acc = d.accion_actual || 'DE_PIE';
  const accEl = $('accion');
  accEl.textContent = `${acc}  ${Math.round((d.confianza_accion||0)*100)}%`;
  accEl.className = 'val val-accion-' + acc.toLowerCase().replaceAll('_','-');

  $('gesto').textContent = d.ultimo_gesto !== 'NADA' ? d.ultimo_gesto : '—';

  const reid_pct = ((d.reid_score||0)*100).toFixed(1);
  $('reid_pct').textContent = d.reid_activo ? reid_pct + '%' : 'inactivo';
  $('reid_bar').style.width = d.reid_activo ? reid_pct + '%' : '0%';

  // Status chips
  const det = d.detectado;
  $('chip-det').className     = 'dot ' + (det ? 'dot-green' : 'dot-off');
  $('chip-det-txt').textContent = det ? 'OBJETIVO OK' : 'SIN OBJETIVO';
  $('chip-modo-dot').className = 'dot ' + (d.modo_seguimiento ? 'dot-green' : 'dot-yellow');
  $('chip-modo-txt').textContent = d.modo_seguimiento ? 'AUTO' : 'MANUAL';
  $('chip-obs-dot').className  = 'dot ' + (d.peligro ? 'dot-red' : 'dot-off');
  $('chip-obs-txt').textContent = d.peligro ? '⚠ OBSTÁCULO' : 'ZONA LIBRE';
  $('chip-reid-dot').className = 'dot ' + (d.reid_activo ? 'dot-purple' : 'dot-off');
  $('chip-reid-txt').textContent = d.reid_activo ? 'Re-ID ON' : 'Re-ID OFF';

  // Conteo objetos
  const lista = $('lista-conteo');
  if (d.conteo && Object.keys(d.conteo).length > 0) {
    lista.innerHTML = Object.entries(d.conteo).map(([c,n]) =>
      `<div class="conteo-item"><span class="conteo-clase">${c}</span><span class="conteo-valor">${n}</span></div>`
    ).join('');
  } else {
    lista.innerHTML = '<span class="label" style="font-size:0.72rem;">Sin detecciones</span>';
  }

  // Alert y modo banner
  $('alert-banner').style.display = d.peligro ? 'block' : 'none';
  const banner = $('modo-banner');
  banner.textContent = d.modo_seguimiento ? 'MODO: AUTO 🤖' : 'MODO: MANUAL ✋';
  banner.className   = d.modo_seguimiento ? 'modo-auto' : 'modo-manual';

  // Threat level
  updateThreat(d);

  // ── ACTUALIZAR GRÁFICAS ──
  // Si el servidor manda historial completo, sincronizamos; si no, hacemos push
  if (d.hist_pid_x) {
    syncHistory(pidChart, d.hist_pid_x, d.hist_pid_y, d.hist_pid_z);
  } else {
    pushChart(pidChart, d.desp_x, d.desp_y, d.desp_z);
  }

  if (d.hist_fps) {
    syncHistory(fpsChart, d.hist_fps);
  } else {
    pushChart(fpsChart, d.fps);
  }

  if (d.hist_reid) {
    syncHistory(reidChart, d.hist_reid);
  } else {
    pushChart(reidChart, (d.reid_score||0)*100);
  }

  if (d.hist_conf) {
    syncHistory(confChart, d.hist_conf);
  } else {
    pushChart(confChart, confPct);
  }

  if (d.hist_dist) {
    syncHistory(distChart, d.hist_dist);
  } else {
    pushChart(distChart, d.dist_estimada_m||0);
  }
};
</script>
</body>
</html>
"""

app_flask = Flask(__name__)
app_flask.logger.disabled = True   # silenciar logs de Flask en consola

@app_flask.route('/')
def dashboard_index():
    return render_template_string(_DASHBOARD_HTML)

@app_flask.route('/video_feed')
def video_feed():
    """Stream MJPEG de baja latencia con sincronización por eventos."""
    def generar():
        global clientes_web
        # OPT #5: registrar este cliente para que el bucle de interfaz active la
        # codificación JPEG. Al desconectarse, se decrementa y (si nadie más
        # mira) el bucle deja de codificar.
        with candado_clientes_web:
            clientes_web += 1
        try:
            while not evento_apagado.is_set():
                # Esperamos a que la IA procese un frame (máximo 100ms de espera)
                if evento_nuevo_frame.wait(timeout=0.1):
                    evento_nuevo_frame.clear() # Limpiamos la señal para el siguiente

                    with candado_frame_web:
                        frame_bytes = ultimo_frame_jpg

                    if frame_bytes is not None:
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                else:
                    # Si la IA se tarda más de lo normal, continuamos para no bloquear el hilo
                    continue
        finally:
            with candado_clientes_web:
                clientes_web = max(0, clientes_web - 1)

    return Response(generar(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app_flask.route('/telemetria')
def telemetria_sse():
    """Server-Sent Events con telemetría en tiempo real."""
    def generar():
        # OPT #6: el historial completo (7 series × 80 puntos) sólo se envía en
        # el PRIMER evento de cada conexión. Después mandamos sólo el valor más
        # reciente; el cliente JS ya hace push incremental (rama 'else' de
        # syncHistory/pushChart). Esto recorta el payload ~95% en cada tick.
        primer_envio = True
        while not evento_apagado.is_set():
            with candado_datos:
                dv  = datos_vuelo.copy()
                seg = modo_seguimiento
                nom = nombre_objetivo
                fps = fps_suavizado
                if primer_envio:
                    # FIX error 2: historial_pid se lee bajo el mismo candado.
                    hist_fps   = list(historial_pid['fps'])
                    hist_reid  = list(historial_pid['reid'])
                    hist_conf  = list(historial_pid['conf'])
                    hist_dist  = list(historial_pid['dist'])
                    hist_pid_x = list(historial_pid['x'])
                    hist_pid_y = list(historial_pid['y'])
                    hist_pid_z = list(historial_pid['z'])

            payload = {
                "fps":              fps,
                "target":           nom,
                "detectado":        dv["detectado"],
                "desp_x":           dv["desp_x"],
                "desp_y":           dv["desp_y"],
                "desp_z":           dv["desp_z"],
                "peligro":          dv.get("peligro_choque", False),
                "ultimo_gesto":     dv.get("ultimo_gesto", "NADA"),
                "modo_seguimiento": seg,
                "reid_score":       round(float(dv.get("reid_score", 0.0)), 3),
                "reid_activo":      dv.get("reid_activo", False),
                "conteo":           dv.get("conteo_objetos", {}),
                "accion_actual":    dv.get("accion_actual", "DE_PIE"),
                "confianza_accion": round(float(dv.get("confianza_accion", 0.0)), 2),
                "conf_deteccion":   round(float(dv.get("conf_deteccion", 0.0)), 2),
                "dist_estimada_m":  round(float(dv.get("dist_estimada_m", 0.0)), 1),
                "vel_target_x":     round(float(dv.get("vel_target_x", 0.0)), 1),
                "vel_target_y":     round(float(dv.get("vel_target_y", 0.0)), 1),
                "kpts_count":       int(dv.get("kpts_count", 0)),
                "frames_perdidos":  int(dv.get("frames_perdidos", 0)),
                "uptime":           int(time.time() - tiempo_arranque),
            }
            if primer_envio:
                # Sólo la primera vez: sincronización completa de las gráficas.
                payload.update({
                    "hist_fps":   hist_fps,   "hist_reid":  hist_reid,
                    "hist_conf":  hist_conf,  "hist_dist":  hist_dist,
                    "hist_pid_x": hist_pid_x, "hist_pid_y": hist_pid_y,
                    "hist_pid_z": hist_pid_z,
                })
                primer_envio = False

            yield f"data: {json.dumps(payload)}\n\n"
            time.sleep(0.20)   # 5 actualizaciones/segundo

    return Response(
        generar(),
        mimetype='text/event-stream',
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

def bucle_dashboard():
    """Arranca el servidor web usando Waitress para multihilo real y estabilidad."""
    import logging
    
    # Silenciamos los logs innecesarios de peticiones para no saturar la consola
    log = logging.getLogger('waitress')
    log.setLevel(logging.ERROR)
    
    print(f"🌐 Dashboard táctico de alto rendimiento en → http://0.0.0.0:{DASHBOARD_PORT}")
    
    # threads=8 permite que varios dispositivos (celular, tablet, PC) vean el stream a la vez
    serve(app_flask, host='0.0.0.0', port=DASHBOARD_PORT, threads=8, _quiet=True)


# ==========================================
# LANZAMIENTO (IGNICIÓN)
# =========================
if __name__ == '__main__':
    calentar_modelos()

    # FIX error 3: motor_dron se instancia aquí, después de calentar modelos,
    # para evitar que conectar() se ejecute a nivel de módulo (antes de que
    # los modelos estén listos) y pueda colapsar el arranque con una excepción.
    motor_dron = MotorScrcpyDirecto()

    threading.Thread(target=perro_guardian,       daemon=True).start()
    threading.Thread(target=bucle_ia,             daemon=True).start()
    threading.Thread(target=bucle_identificacion, daemon=True).start()
    threading.Thread(target=bucle_fisico,         daemon=True).start()
    #threading.Thread(target=bucle_voz,            daemon=True).start()
    #threading.Thread(target=bucle_habla,          daemon=True).start()  # FIX: hilo de síntesis de voz activo
    threading.Thread(target=bucle_dashboard,      daemon=True).start()
    threading.Thread(target=bucle_telemetria_csv, daemon=True).start()

    bucle_interfaz_opencv()