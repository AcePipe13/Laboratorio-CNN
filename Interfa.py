"""
=============================================================
INTERFAZ GRÁFICA — CNN NAVEGACIÓN ROBÓTICA MÓVIL
Universidad Militar Nueva Granada - Ingeniería Mecatrónica
=============================================================

Dependencias:
    pip install tensorflow scikit-learn matplotlib numpy opencv-python pillow

Ejecutar con:
    python interfaz_cnn_robotica.py
"""

import os
import sys
import time
import threading
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.gridspec as gridspec

# ── Importaciones opcionales (se verifican al arrancar) ──────────────────────
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from sklearn.metrics import confusion_matrix, classification_report
    TF_OK = True
except ImportError:
    TF_OK = False

try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False

# ─────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL
# ─────────────────────────────────────────────
IMG_SIZE   = (128, 128)
BATCH_SIZE = 32
EPOCHS     = 20
CLASES     = ["Inodoro", "Acensor", "Escaleras", "Pasillo"]
DIR_TRAIN  = "dataset/entrenamiento"
DIR_TEST   = "dataset/prueba"

# Paleta de colores
C_BG       = "#0D1117"
C_PANEL    = "#161B22"
C_CARD     = "#1C2128"
C_ACCENT   = "#00D9FF"
C_ACCENT2  = "#7C3AED"
C_GREEN    = "#3FB950"
C_ORANGE   = "#F0883E"
C_RED      = "#F85149"
C_TEXT     = "#E6EDF3"
C_MUTED    = "#8B949E"
C_BORDER   = "#30363D"

NOMBRES_MODELOS = ["CNN Simple", "CNN Media", "CNN Profunda"]


# =============================================================
# ARQUITECTURAS CNN (idénticas al script original)
# =============================================================
def crear_cnn_simple():
    m = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        layers.Conv2D(16, (3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(32, (3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(len(CLASES), activation="softmax"),
    ], name="CNN_Simple")
    return m

def crear_cnn_media():
    m = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        layers.Conv2D(32,(3,3), activation="relu", padding="same"),
        layers.Conv2D(32,(3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(64,(3,3), activation="relu", padding="same"),
        layers.Conv2D(64,(3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(len(CLASES), activation="softmax"),
    ], name="CNN_Media")
    return m

def crear_cnn_profunda():
    m = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        layers.Conv2D(32,(3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(32,(3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(64,(3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64,(3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(128,(3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(128,(3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(len(CLASES), activation="softmax"),
    ], name="CNN_Profunda")
    return m

CONSTRUCTORES = {
    "CNN Simple":   crear_cnn_simple,
    "CNN Media":    crear_cnn_media,
    "CNN Profunda": crear_cnn_profunda,
}


# =============================================================
# UTILIDADES
# =============================================================
def preprocesar_imagen(ruta):
    """Devuelve array (1, 128, 128, 3) listo para predecir."""
    img = Image.open(ruta).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def preprocesar_frame(frame_bgr):
    """Convierte frame de OpenCV a array para predicción."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb).resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def pil_a_tk(img_pil, max_w=420, max_h=300):
    img_pil.thumbnail((max_w, max_h), Image.LANCZOS)
    return ImageTk.PhotoImage(img_pil)


# =============================================================
# VENTANA PRINCIPAL
# =============================================================
class AppCNN(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CNN · Navegación Robótica Móvil — UMNG")
        self.geometry("1280x820")
        self.minsize(1100, 700)
        self.configure(bg=C_BG)

        # Estado
        self.modelos_cargados: dict = {}       # nombre → modelo keras
        self.historias:        dict = {}       # nombre → history
        self.resultados:       list = []       # lista de dicts de métricas
        self.video_activo      = False
        self.video_cap         = None
        self.modelo_activo     = tk.StringVar(value="CNN Simple")
        self.modo_video        = tk.BooleanVar(value=False)

        self._build_ui()
        self._verificar_dependencias()

    # ── UI principal ──────────────────────────────────────────
    def _build_ui(self):
        # ── Header ──────────────────────────────────────────────
        hdr = tk.Frame(self, bg=C_PANEL, height=56)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="⬡  CNN · Navegación Robótica Móvil",
                 font=("Courier New", 16, "bold"),
                 fg=C_ACCENT, bg=C_PANEL).pack(side="left", padx=20, pady=10)
        tk.Label(hdr, text="Universidad Militar Nueva Granada · Mecatrónica",
                 font=("Courier New", 9), fg=C_MUTED, bg=C_PANEL).pack(side="right", padx=20)

        # ── Notebook de pestañas ─────────────────────────────────
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("Dark.TNotebook",       background=C_BG,    borderwidth=0)
        style.configure("Dark.TNotebook.Tab",   background=C_PANEL, foreground=C_MUTED,
                        padding=[18, 8], font=("Courier New", 10))
        style.map("Dark.TNotebook.Tab",
                  background=[("selected", C_CARD)],
                  foreground=[("selected", C_ACCENT)])

        self.nb = ttk.Notebook(self, style="Dark.TNotebook")
        self.nb.pack(fill="both", expand=True, padx=10, pady=(0,10))

        self._tab_inferencia()
        self._tab_entrenamiento()
        self._tab_analisis()
        self._tab_comparativa()

    # ─────────────────────────────────────────────────────────────
    # TAB 1 — INFERENCIA
    # ─────────────────────────────────────────────────────────────
    def _tab_inferencia(self):
        tab = tk.Frame(self.nb, bg=C_BG)
        self.nb.add(tab, text="  🤖  Inferencia  ")

        # Panel izquierdo: controles
        left = tk.Frame(tab, bg=C_PANEL, width=300)
        left.pack(side="left", fill="y", padx=(10,5), pady=10)
        left.pack_propagate(False)

        self._section(left, "MODELO ACTIVO")
        for nm in NOMBRES_MODELOS:
            rb = tk.Radiobutton(left, text=nm, variable=self.modelo_activo,
                                value=nm, bg=C_PANEL, fg=C_TEXT, selectcolor=C_CARD,
                                activebackground=C_PANEL, activeforeground=C_ACCENT,
                                font=("Courier New", 10), cursor="hand2")
            rb.pack(anchor="w", padx=20, pady=2)

        ttk.Separator(left, orient="horizontal").pack(fill="x", padx=20, pady=10)
        self._section(left, "CARGAR MODELO .h5")
        self._btn(left, "📂  Cargar modelo", self._cargar_modelo_h5)

        ttk.Separator(left, orient="horizontal").pack(fill="x", padx=20, pady=10)
        self._section(left, "ENTRADA")

        tk.Checkbutton(left, text="Modo video (webcam / archivo)",
                       variable=self.modo_video,
                       bg=C_PANEL, fg=C_TEXT, selectcolor=C_CARD,
                       activebackground=C_PANEL, activeforeground=C_ACCENT,
                       font=("Courier New", 9), cursor="hand2",
                       command=self._toggle_modo).pack(anchor="w", padx=20, pady=4)

        self._btn(left, "🖼  Cargar imagen",      self._cargar_imagen)
        self._btn(left, "🎬  Cargar video",       self._cargar_video,    color=C_ACCENT2)
        self._btn(left, "📷  Webcam (iniciar)",   self._iniciar_webcam,  color=C_GREEN)
        self._btn(left, "⏹  Detener video",       self._detener_video,   color=C_RED)

        # Etiqueta de estado del modelo
        self.lbl_modelo_estado = tk.Label(left, text="⚠ Sin modelo cargado",
                                          font=("Courier New", 9), fg=C_ORANGE,
                                          bg=C_PANEL, wraplength=260, justify="left")
        self.lbl_modelo_estado.pack(padx=16, pady=(14,0), anchor="w")

        # Panel derecho: visualización
        right = tk.Frame(tab, bg=C_BG)
        right.pack(side="left", fill="both", expand=True, padx=(5,10), pady=10)

        # Canvas de imagen/video
        self.canvas_inf = tk.Canvas(right, bg=C_CARD, highlightthickness=1,
                                    highlightbackground=C_BORDER)
        self.canvas_inf.pack(fill="both", expand=True)
        self._canvas_placeholder(self.canvas_inf, "Carga una imagen o video para clasificar")

        # Resultado
        res_frame = tk.Frame(right, bg=C_PANEL, height=120)
        res_frame.pack(fill="x", pady=(8,0))
        res_frame.pack_propagate(False)

        self.lbl_clase = tk.Label(res_frame, text="—",
                                  font=("Courier New", 22, "bold"),
                                  fg=C_ACCENT, bg=C_PANEL)
        self.lbl_clase.pack(pady=(12,0))

        self.lbl_conf = tk.Label(res_frame, text="Confianza: —",
                                 font=("Courier New", 11), fg=C_MUTED, bg=C_PANEL)
        self.lbl_conf.pack()

        # Barra de probabilidades
        self.frame_probs = tk.Frame(right, bg=C_BG)
        self.frame_probs.pack(fill="x", pady=(8,0))
        self._init_barras_prob()

    def _init_barras_prob(self):
        self.barras_prob = {}
        COLORES_BARRA = [C_ACCENT, C_ACCENT2, C_GREEN, C_ORANGE]
        for i, cls in enumerate(CLASES):
            row = tk.Frame(self.frame_probs, bg=C_BG)
            row.pack(fill="x", padx=12, pady=2)
            tk.Label(row, text=cls, width=10, anchor="w",
                     font=("Courier New", 9), fg=C_TEXT, bg=C_BG).pack(side="left")
            cv = tk.Canvas(row, height=16, bg=C_CARD,
                           highlightthickness=0)
            cv.pack(side="left", fill="x", expand=True, padx=4)
            lbl = tk.Label(row, text="0.00%", width=7, anchor="e",
                           font=("Courier New", 9), fg=C_MUTED, bg=C_BG)
            lbl.pack(side="left")
            self.barras_prob[cls] = (cv, lbl, COLORES_BARRA[i])

    def _actualizar_barras(self, probs):
        for i, cls in enumerate(CLASES):
            cv, lbl, color = self.barras_prob[cls]
            p = float(probs[i])
            cv.update_idletasks()
            w = cv.winfo_width()
            cv.delete("all")
            cv.create_rectangle(0, 0, int(w * p), 16, fill=color, outline="")
            lbl.config(text=f"{p*100:.1f}%", fg=color)

    # ─────────────────────────────────────────────────────────────
    # TAB 2 — ENTRENAMIENTO
    # ─────────────────────────────────────────────────────────────
    def _tab_entrenamiento(self):
        tab = tk.Frame(self.nb, bg=C_BG)
        self.nb.add(tab, text="  🏋  Entrenamiento  ")

        left = tk.Frame(tab, bg=C_PANEL, width=300)
        left.pack(side="left", fill="y", padx=(10,5), pady=10)
        left.pack_propagate(False)

        self._section(left, "PARÁMETROS")

        params = [
            ("Épocas",       "epochs_var",  str(EPOCHS)),
            ("Batch size",   "batch_var",   str(BATCH_SIZE)),
            ("Dir. Train",   "dir_train_var", DIR_TRAIN),
            ("Dir. Test",    "dir_test_var",  DIR_TEST),
        ]
        self.epochs_var    = tk.StringVar(value=str(EPOCHS))
        self.batch_var     = tk.StringVar(value=str(BATCH_SIZE))
        self.dir_train_var = tk.StringVar(value=DIR_TRAIN)
        self.dir_test_var  = tk.StringVar(value=DIR_TEST)

        for lbl_txt, var_name, _ in params:
            f = tk.Frame(left, bg=C_PANEL)
            f.pack(fill="x", padx=16, pady=3)
            tk.Label(f, text=lbl_txt, width=12, anchor="w",
                     font=("Courier New", 9), fg=C_MUTED, bg=C_PANEL).pack(side="left")
            ent = tk.Entry(f, textvariable=getattr(self, var_name),
                           bg=C_CARD, fg=C_TEXT, insertbackground=C_TEXT,
                           relief="flat", font=("Courier New", 9), width=18)
            ent.pack(side="left", padx=4)

        self._section(left, "ARQUITECTURAS A ENTRENAR")
        self.chk_simple   = tk.BooleanVar(value=True)
        self.chk_media    = tk.BooleanVar(value=True)
        self.chk_profunda = tk.BooleanVar(value=True)
        for txt, var in [("CNN Simple", self.chk_simple),
                         ("CNN Media",  self.chk_media),
                         ("CNN Profunda", self.chk_profunda)]:
            tk.Checkbutton(left, text=txt, variable=var,
                           bg=C_PANEL, fg=C_TEXT, selectcolor=C_CARD,
                           activebackground=C_PANEL, font=("Courier New", 10),
                           cursor="hand2").pack(anchor="w", padx=20, pady=2)

        ttk.Separator(left, orient="horizontal").pack(fill="x", padx=20, pady=10)
        self._btn(left, "▶  Iniciar entrenamiento", self._iniciar_entrenamiento,
                  color=C_GREEN)
        self._btn(left, "💾  Guardar modelos .h5", self._guardar_modelos,
                  color=C_ACCENT2)

        # Estado
        self.lbl_train_estado = tk.Label(left, text="Esperando...",
                                         font=("Courier New", 9), fg=C_MUTED,
                                         bg=C_PANEL, wraplength=260, justify="left")
        self.lbl_train_estado.pack(padx=16, pady=6, anchor="w")

        self.progress = ttk.Progressbar(left, orient="horizontal",
                                        mode="indeterminate", length=260)
        self.progress.pack(padx=16, pady=4)

        # Log de entrenamiento (derecha)
        right = tk.Frame(tab, bg=C_BG)
        right.pack(side="left", fill="both", expand=True, padx=(5,10), pady=10)

        tk.Label(right, text="LOG DE ENTRENAMIENTO",
                 font=("Courier New", 10, "bold"), fg=C_ACCENT, bg=C_BG).pack(anchor="w", padx=8)

        self.log_text = tk.Text(right, bg=C_CARD, fg=C_TEXT, insertbackground=C_TEXT,
                                font=("Courier New", 9), relief="flat",
                                state="disabled", wrap="word")
        scrl = ttk.Scrollbar(right, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrl.set)
        scrl.pack(side="right", fill="y")
        self.log_text.pack(fill="both", expand=True, padx=(8,0), pady=4)

        self.log_text.tag_config("ok",   foreground=C_GREEN)
        self.log_text.tag_config("warn", foreground=C_ORANGE)
        self.log_text.tag_config("err",  foreground=C_RED)
        self.log_text.tag_config("inf",  foreground=C_ACCENT)

    # ─────────────────────────────────────────────────────────────
    # TAB 3 — ANÁLISIS / GRÁFICAS
    # ─────────────────────────────────────────────────────────────
    def _tab_analisis(self):
        tab = tk.Frame(self.nb, bg=C_BG)
        self.nb.add(tab, text="  📊  Análisis  ")

        # Toolbar izquierda
        left = tk.Frame(tab, bg=C_PANEL, width=240)
        left.pack(side="left", fill="y", padx=(10,5), pady=10)
        left.pack_propagate(False)

        self._section(left, "GRÁFICAS")
        self._btn(left, "📈  Curvas de aprendizaje", self._mostrar_curvas)
        self._btn(left, "🔲  Matrices de confusión", self._mostrar_confusion)
        self._btn(left, "💾  Guardar todas las gráficas", self._guardar_graficas,
                  color=C_ACCENT2)

        ttk.Separator(left, orient="horizontal").pack(fill="x", padx=20, pady=10)
        self._section(left, "MODELO A ANALIZAR")
        self.modelo_analisis = tk.StringVar(value="CNN Simple")
        for nm in NOMBRES_MODELOS:
            tk.Radiobutton(left, text=nm, variable=self.modelo_analisis,
                           value=nm, bg=C_PANEL, fg=C_TEXT, selectcolor=C_CARD,
                           activebackground=C_PANEL, activeforeground=C_ACCENT,
                           font=("Courier New", 10), cursor="hand2").pack(anchor="w", padx=20, pady=2)

        # Canvas para gráficas
        right = tk.Frame(tab, bg=C_BG)
        right.pack(side="left", fill="both", expand=True, padx=(5,10), pady=10)

        self.fig_analisis = plt.Figure(figsize=(8,5), facecolor=C_BG)
        self.canvas_analisis = FigureCanvasTkAgg(self.fig_analisis, master=right)
        self.canvas_analisis.get_tk_widget().pack(fill="both", expand=True)
        self._dibujar_placeholder_fig(self.fig_analisis, "Entrena un modelo para ver las gráficas")

    # ─────────────────────────────────────────────────────────────
    # TAB 4 — COMPARATIVA
    # ─────────────────────────────────────────────────────────────
    def _tab_comparativa(self):
        tab = tk.Frame(self.nb, bg=C_BG)
        self.nb.add(tab, text="  ⚖  Comparativa  ")

        left = tk.Frame(tab, bg=C_PANEL, width=220)
        left.pack(side="left", fill="y", padx=(10,5), pady=10)
        left.pack_propagate(False)

        self._section(left, "ACCIONES")
        self._btn(left, "🔄  Actualizar comparativa", self._mostrar_comparativa)
        self._btn(left, "💾  Exportar tabla .txt",    self._exportar_tabla,
                  color=C_ACCENT2)

        self.lbl_comp_info = tk.Label(left, text="Sin datos",
                                      font=("Courier New", 9), fg=C_MUTED,
                                      bg=C_PANEL, wraplength=200, justify="left")
        self.lbl_comp_info.pack(padx=16, pady=8, anchor="w")

        right = tk.Frame(tab, bg=C_BG)
        right.pack(side="left", fill="both", expand=True, padx=(5,10), pady=10)

        self.fig_comp = plt.Figure(figsize=(9,5), facecolor=C_BG)
        self.canvas_comp = FigureCanvasTkAgg(self.fig_comp, master=right)
        self.canvas_comp.get_tk_widget().pack(fill="both", expand=True)
        self._dibujar_placeholder_fig(self.fig_comp, "Entrena o carga modelos para comparar")

    # ─────────────────────────────────────────────────────────────
    # LÓGICA — INFERENCIA
    # ─────────────────────────────────────────────────────────────
    def _cargar_modelo_h5(self):
        if not TF_OK:
            messagebox.showerror("Error", "TensorFlow no está instalado."); return
        ruta = filedialog.askopenfilename(
            title="Cargar modelo .h5",
            filetypes=[("HDF5 / Keras", "*.h5 *.keras"), ("Todos", "*.*")])
        if not ruta: return
        try:
            nombre = self.modelo_activo.get()
            self.log(f"Cargando {nombre} desde {os.path.basename(ruta)}…", "inf")
            modelo = tf.keras.models.load_model(ruta)
            self.modelos_cargados[nombre] = modelo
            self.lbl_modelo_estado.config(
                text=f"✔ {nombre} cargado\n{modelo.count_params():,} parámetros",
                fg=C_GREEN)
            self.log(f"✔  Modelo '{nombre}' listo.", "ok")
        except Exception as e:
            messagebox.showerror("Error al cargar", str(e))

    def _predecir(self, arr):
        nombre = self.modelo_activo.get()
        if nombre not in self.modelos_cargados:
            return None, None
        modelo = self.modelos_cargados[nombre]
        probs = modelo.predict(arr, verbose=0)[0]
        idx   = int(np.argmax(probs))
        return CLASES[idx], probs

    def _mostrar_resultado(self, clase, probs):
        if clase is None:
            self.lbl_clase.config(text="⚠ Sin modelo", fg=C_RED)
            self.lbl_conf.config(text="Carga un modelo .h5 primero")
            return
        conf = float(np.max(probs))
        color = C_GREEN if conf > 0.8 else C_ORANGE if conf > 0.5 else C_RED
        self.lbl_clase.config(text=clase.upper(), fg=color)
        self.lbl_conf.config(text=f"Confianza: {conf*100:.1f}%", fg=color)
        self._actualizar_barras(probs)

    def _cargar_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos", "*.*")])
        if not ruta: return
        try:
            img_pil = Image.open(ruta).convert("RGB")
            tk_img  = pil_a_tk(img_pil, 640, 360)
            self._mostrar_en_canvas(self.canvas_inf, tk_img)

            arr = preprocesar_imagen(ruta)
            clase, probs = self._predecir(arr)
            self._mostrar_resultado(clase, probs if probs is not None else np.zeros(len(CLASES)))
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _cargar_video(self):
        if not CV2_OK:
            messagebox.showerror("Error", "OpenCV no está instalado.\npip install opencv-python"); return
        ruta = filedialog.askopenfilename(
            title="Seleccionar video",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Todos", "*.*")])
        if not ruta: return
        self._iniciar_stream(ruta)

    def _iniciar_webcam(self):
        if not CV2_OK:
            messagebox.showerror("Error", "OpenCV no está instalado.\npip install opencv-python"); return
        self._iniciar_stream(0)

    def _iniciar_stream(self, fuente):
        self._detener_video()
        self.video_cap = cv2.VideoCapture(fuente)
        if not self.video_cap.isOpened():
            messagebox.showerror("Error", "No se pudo abrir la fuente de video."); return
        self.video_activo = True
        threading.Thread(target=self._loop_video, daemon=True).start()

    def _loop_video(self):
        while self.video_activo and self.video_cap and self.video_cap.isOpened():
            ret, frame = self.video_cap.read()
            if not ret: break

            arr = preprocesar_frame(frame)
            clase, probs = self._predecir(arr)

            # Dibujar etiqueta en el frame
            if clase is not None:
                conf = float(np.max(probs))
                label = f"{clase}  {conf*100:.1f}%"
                cv2.putText(frame, label, (10, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,217,255), 2)

            # Convertir a PIL → Tk
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil   = Image.fromarray(frame_rgb)
            tk_img    = pil_a_tk(img_pil, 640, 400)

            self.canvas_inf.after(0, self._mostrar_en_canvas, self.canvas_inf, tk_img)
            if clase is not None:
                self.canvas_inf.after(0, self._mostrar_resultado, clase,
                                      probs if probs is not None else np.zeros(len(CLASES)))

            time.sleep(0.033)

        if self.video_cap:
            self.video_cap.release()

    def _detener_video(self):
        self.video_activo = False
        if self.video_cap:
            self.video_cap.release()
            self.video_cap = None

    def _toggle_modo(self):
        pass  # reservado para lógica futura

    # ─────────────────────────────────────────────────────────────
    # LÓGICA — ENTRENAMIENTO
    # ─────────────────────────────────────────────────────────────
    def _iniciar_entrenamiento(self):
        if not TF_OK:
            messagebox.showerror("Error", "TensorFlow no está instalado."); return

        seleccionados = []
        if self.chk_simple.get():   seleccionados.append("CNN Simple")
        if self.chk_media.get():    seleccionados.append("CNN Media")
        if self.chk_profunda.get(): seleccionados.append("CNN Profunda")
        if not seleccionados:
            messagebox.showwarning("Sin modelos", "Selecciona al menos una arquitectura."); return

        threading.Thread(target=self._entrenar_thread,
                         args=(seleccionados,), daemon=True).start()

    def _entrenar_thread(self, seleccionados):
        self.progress.start(10)
        self.lbl_train_estado.config(text="Entrenando…", fg=C_ORANGE)

        try:
            EPOCHS_     = int(self.epochs_var.get())
            BATCH_SIZE_ = int(self.batch_var.get())
            dir_train   = self.dir_train_var.get()
            dir_test    = self.dir_test_var.get()

            gen_train = ImageDataGenerator(
                rescale=1./255, rotation_range=15,
                width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True)
            gen_test  = ImageDataGenerator(rescale=1./255)

            train_ds = gen_train.flow_from_directory(
                dir_train, target_size=IMG_SIZE,
                batch_size=BATCH_SIZE_, class_mode="categorical",
                classes=CLASES, shuffle=True)
            test_ds = gen_test.flow_from_directory(
                dir_test, target_size=IMG_SIZE,
                batch_size=BATCH_SIZE_, class_mode="categorical",
                classes=CLASES, shuffle=False)

            for nombre in seleccionados:
                self.log(f"\n{'═'*48}", "inf")
                self.log(f"  Entrenando: {nombre}", "inf")
                self.log(f"{'═'*48}", "inf")
                self.lbl_train_estado.config(text=f"Entrenando {nombre}…", fg=C_ORANGE)

                modelo = CONSTRUCTORES[nombre]()
                modelo.compile(optimizer="adam",
                               loss="categorical_crossentropy",
                               metrics=["accuracy"])

                # Callback personalizado para loggear
                class LogCallback(tf.keras.callbacks.Callback):
                    def __init__(cb_self):
                        super().__init__()
                    def on_epoch_end(cb_self, epoch, logs=None):
                        logs = logs or {}
                        msg = (f"  Época {epoch+1:>3}/{EPOCHS_} "
                               f"— loss: {logs.get('loss',0):.4f} "
                               f"acc: {logs.get('accuracy',0):.4f} "
                               f"val_acc: {logs.get('val_accuracy',0):.4f}")
                        self.log(msg, "ok" if logs.get("val_accuracy",0) > 0.7 else "warn")

                t0 = time.time()
                historia = modelo.fit(train_ds, epochs=EPOCHS_,
                                      validation_data=test_ds, verbose=0,
                                      callbacks=[LogCallback()])
                t_train = time.time() - t0

                # Tiempo de inferencia
                imgs, _ = next(iter(test_ds))
                modelo.predict(imgs[:1], verbose=0)
                t_i0 = time.time()
                modelo.predict(imgs, verbose=0)
                t_inf = (time.time() - t_i0) / len(imgs) * 1000

                # Métricas
                y_pred = np.argmax(modelo.predict(test_ds, verbose=0), axis=1)
                y_real = test_ds.classes
                report = classification_report(y_real, y_pred,
                                               target_names=CLASES, output_dict=True)
                acc  = report["accuracy"]
                prec = report["weighted avg"]["precision"]
                rec  = report["weighted avg"]["recall"]
                f1   = report["weighted avg"]["f1-score"]
                cm   = confusion_matrix(y_real, y_pred)

                self.modelos_cargados[nombre] = modelo
                self.historias[nombre]        = historia
                # Guardar o actualizar en resultados
                entry = {"nombre": nombre, "accuracy": acc, "precision": prec,
                         "recall": rec, "f1": f1, "t_train": t_train,
                         "t_inf": t_inf, "params": modelo.count_params(),
                         "cm": cm, "historia": historia}
                self.resultados = [r for r in self.resultados if r["nombre"] != nombre]
                self.resultados.append(entry)

                self.log(f"  ✔  {nombre} — Accuracy: {acc:.4f}  F1: {f1:.4f}  "
                         f"Inferencia: {t_inf:.2f}ms", "ok")

            self.lbl_train_estado.config(text="✔ Entrenamiento completo", fg=C_GREEN)
            self.log("\n✔  Todos los modelos entrenados.", "ok")
            self.lbl_modelo_estado.config(text=f"✔ Modelos entrenados ({len(seleccionados)})",
                                          fg=C_GREEN)

        except Exception as e:
            self.log(f"\n✖  Error: {e}", "err")
            self.lbl_train_estado.config(text=f"Error: {e}", fg=C_RED)
        finally:
            self.progress.stop()

    def _guardar_modelos(self):
        if not self.modelos_cargados:
            messagebox.showinfo("Sin modelos", "No hay modelos entrenados/cargados."); return
        for nombre, modelo in self.modelos_cargados.items():
            fname = f"modelo_{nombre.lower().replace(' ','_')}.h5"
            modelo.save(fname)
            self.log(f"✔  Guardado: {fname}", "ok")
        messagebox.showinfo("Guardado", "Modelos guardados en el directorio actual.")

    # ─────────────────────────────────────────────────────────────
    # LÓGICA — ANÁLISIS
    # ─────────────────────────────────────────────────────────────
    def _mostrar_curvas(self):
        nombre = self.modelo_analisis.get()
        if nombre not in self.historias:
            messagebox.showinfo("Sin datos", f"No hay historial de entrenamiento para {nombre}."); return

        historia = self.historias[nombre]
        self.fig_analisis.clear()
        self.fig_analisis.set_facecolor(C_BG)
        gs = gridspec.GridSpec(1, 2, figure=self.fig_analisis, wspace=0.35)

        ax1 = self.fig_analisis.add_subplot(gs[0])
        ax2 = self.fig_analisis.add_subplot(gs[1])

        epochs = range(1, len(historia.history["accuracy"]) + 1)

        for ax in (ax1, ax2):
            ax.set_facecolor(C_CARD)
            for sp in ax.spines.values(): sp.set_edgecolor(C_BORDER)
            ax.tick_params(colors=C_MUTED)

        ax1.plot(epochs, historia.history["accuracy"],     color=C_ACCENT,  lw=2, label="Train")
        ax1.plot(epochs, historia.history["val_accuracy"], color=C_GREEN,   lw=2, label="Validación", linestyle="--")
        ax1.set_title(f"Accuracy — {nombre}", color=C_TEXT, fontsize=10)
        ax1.set_xlabel("Época", color=C_MUTED)
        ax1.set_ylabel("Accuracy", color=C_MUTED)
        ax1.legend(facecolor=C_PANEL, edgecolor=C_BORDER, labelcolor=C_TEXT)

        ax2.plot(epochs, historia.history["loss"],     color=C_ORANGE,  lw=2, label="Train")
        ax2.plot(epochs, historia.history["val_loss"], color=C_RED,     lw=2, label="Validación", linestyle="--")
        ax2.set_title(f"Loss — {nombre}", color=C_TEXT, fontsize=10)
        ax2.set_xlabel("Época", color=C_MUTED)
        ax2.set_ylabel("Loss", color=C_MUTED)
        ax2.legend(facecolor=C_PANEL, edgecolor=C_BORDER, labelcolor=C_TEXT)

        self.canvas_analisis.draw()

    def _mostrar_confusion(self):
        nombre = self.modelo_analisis.get()
        entry  = next((r for r in self.resultados if r["nombre"] == nombre), None)
        if entry is None:
            messagebox.showinfo("Sin datos", f"No hay datos de evaluación para {nombre}."); return

        cm = entry["cm"]
        self.fig_analisis.clear()
        self.fig_analisis.set_facecolor(C_BG)
        ax = self.fig_analisis.add_subplot(111)
        ax.set_facecolor(C_CARD)
        for sp in ax.spines.values(): sp.set_edgecolor(C_BORDER)
        ax.tick_params(colors=C_MUTED)

        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        self.fig_analisis.colorbar(im, ax=ax)
        ax.set_xticks(np.arange(len(CLASES)))
        ax.set_yticks(np.arange(len(CLASES)))
        ax.set_xticklabels(CLASES, rotation=30, ha="right", color=C_TEXT)
        ax.set_yticklabels(CLASES, color=C_TEXT)
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                        color="white" if cm[i,j] > thresh else "black", fontsize=12)
        ax.set_title(f"Matriz de Confusión — {nombre}", color=C_TEXT)
        ax.set_ylabel("Real", color=C_MUTED)
        ax.set_xlabel("Predicho", color=C_MUTED)
        self.fig_analisis.tight_layout()
        self.canvas_analisis.draw()

    def _guardar_graficas(self):
        if not self.resultados and not self.historias:
            messagebox.showinfo("Sin datos", "Entrena modelos primero."); return
        guardados = []
        for nombre in NOMBRES_MODELOS:
            if nombre in self.historias:
                historia = self.historias[nombre]
                fig, (a1, a2) = plt.subplots(1, 2, figsize=(11,4), facecolor=C_BG)
                epochs = range(1, len(historia.history["accuracy"])+1)
                a1.plot(epochs, historia.history["accuracy"],     label="Train")
                a1.plot(epochs, historia.history["val_accuracy"], label="Val")
                a1.set_title(f"Accuracy — {nombre}"); a1.legend()
                a2.plot(epochs, historia.history["loss"],     label="Train")
                a2.plot(epochs, historia.history["val_loss"], label="Val")
                a2.set_title(f"Loss — {nombre}"); a2.legend()
                plt.tight_layout()
                fname = f"curvas_{nombre.lower().replace(' ','_')}.png"
                plt.savefig(fname, dpi=150); plt.close()
                guardados.append(fname)

            entry = next((r for r in self.resultados if r["nombre"] == nombre), None)
            if entry:
                cm = entry["cm"]
                fig, ax = plt.subplots(figsize=(6,5))
                im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
                plt.colorbar(im, ax=ax)
                ax.set_xticks(np.arange(len(CLASES))); ax.set_yticks(np.arange(len(CLASES)))
                ax.set_xticklabels(CLASES, rotation=30, ha="right")
                ax.set_yticklabels(CLASES)
                thresh = cm.max()/2.0
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                                color="white" if cm[i,j]>thresh else "black",fontsize=12)
                ax.set_title(f"Conf. — {nombre}"); ax.set_ylabel("Real"); ax.set_xlabel("Predicho")
                plt.tight_layout()
                fname = f"confusion_{nombre.lower().replace(' ','_')}.png"
                plt.savefig(fname, dpi=150); plt.close()
                guardados.append(fname)

        messagebox.showinfo("Guardado", "Archivos guardados:\n" + "\n".join(guardados))

    # ─────────────────────────────────────────────────────────────
    # LÓGICA — COMPARATIVA
    # ─────────────────────────────────────────────────────────────
    def _mostrar_comparativa(self):
        if not self.resultados:
            messagebox.showinfo("Sin datos", "Entrena modelos primero."); return

        res = self.resultados
        nombres   = [r["nombre"]    for r in res]
        accuracy  = [r["accuracy"]  for r in res]
        precision = [r["precision"] for r in res]
        recall    = [r["recall"]    for r in res]
        f1        = [r["f1"]        for r in res]
        t_inf     = [r["t_inf"]     for r in res]
        params    = [r["params"]    for r in res]

        self.fig_comp.clear()
        self.fig_comp.set_facecolor(C_BG)
        gs = gridspec.GridSpec(1, 3, figure=self.fig_comp, wspace=0.4)

        ax_m = self.fig_comp.add_subplot(gs[0])
        ax_t = self.fig_comp.add_subplot(gs[1])
        ax_p = self.fig_comp.add_subplot(gs[2])

        PALETA = [C_ACCENT, C_ACCENT2, C_GREEN]
        for ax in (ax_m, ax_t, ax_p):
            ax.set_facecolor(C_CARD)
            for sp in ax.spines.values(): sp.set_edgecolor(C_BORDER)
            ax.tick_params(colors=C_MUTED)

        x = np.arange(len(nombres))
        w = 0.2
        ax_m.bar(x - w*1.5, accuracy,  w, label="Accuracy",  color=C_ACCENT)
        ax_m.bar(x - w*0.5, precision, w, label="Precision", color=C_ACCENT2)
        ax_m.bar(x + w*0.5, recall,    w, label="Recall",    color=C_GREEN)
        ax_m.bar(x + w*1.5, f1,        w, label="F1",        color=C_ORANGE)
        ax_m.set_xticks(x); ax_m.set_xticklabels(nombres, rotation=12, color=C_TEXT, fontsize=8)
        ax_m.set_ylim(0, 1.18); ax_m.set_title("Métricas", color=C_TEXT)
        ax_m.set_ylabel("Valor", color=C_MUTED)
        ax_m.legend(facecolor=C_PANEL, edgecolor=C_BORDER, labelcolor=C_TEXT, fontsize=7)

        bars1 = ax_t.bar(nombres, t_inf, color=PALETA[:len(nombres)])
        ax_t.set_title("Inferencia (ms/img)", color=C_TEXT)
        ax_t.set_ylabel("ms", color=C_MUTED)
        ax_t.set_xticklabels(nombres, rotation=12, color=C_TEXT, fontsize=8)
        for bar, v in zip(bars1, t_inf):
            ax_t.text(bar.get_x()+bar.get_width()/2, v+0.02, f"{v:.2f}",
                      ha="center", fontsize=8, color=C_TEXT)

        bars2 = ax_p.bar(nombres, params, color=PALETA[:len(nombres)])
        ax_p.set_title("Parámetros", color=C_TEXT)
        ax_p.set_ylabel("# Params", color=C_MUTED)
        ax_p.set_xticklabels(nombres, rotation=12, color=C_TEXT, fontsize=8)
        for bar, v in zip(bars2, params):
            ax_p.text(bar.get_x()+bar.get_width()/2, v*1.02, f"{v:,}",
                      ha="center", fontsize=7, color=C_TEXT)

        self.fig_comp.tight_layout()
        self.canvas_comp.draw()

        info = "\n".join([f"{r['nombre']}: acc={r['accuracy']:.3f} f1={r['f1']:.3f}"
                          for r in res])
        self.lbl_comp_info.config(text=info, fg=C_TEXT)

    def _exportar_tabla(self):
        if not self.resultados:
            messagebox.showinfo("Sin datos", "No hay resultados para exportar."); return
        lines = [f"{'Arquitectura':<16} {'Params':>10} {'T.Inf(ms)':>12} {'Accuracy':>10} {'F1':>8}",
                 "─" * 60]
        for r in self.resultados:
            lines.append(f"{r['nombre']:<16} {r['params']:>10,} {r['t_inf']:>12.3f} "
                         f"{r['accuracy']:>10.4f} {r['f1']:>8.4f}")
        txt = "\n".join(lines)
        ruta = filedialog.asksaveasfilename(defaultextension=".txt",
                                            filetypes=[("Texto","*.txt")],
                                            initialfile="comparativa_cnn.txt")
        if ruta:
            with open(ruta, "w") as f: f.write(txt)
            messagebox.showinfo("Exportado", f"Guardado: {ruta}")

    # ─────────────────────────────────────────────────────────────
    # UTILIDADES UI
    # ─────────────────────────────────────────────────────────────
    def _section(self, parent, titulo):
        tk.Label(parent, text=titulo,
                 font=("Courier New", 8, "bold"), fg=C_ACCENT, bg=C_PANEL).pack(
                     anchor="w", padx=16, pady=(14,2))

    def _btn(self, parent, texto, comando, color=C_ACCENT):
        f = tk.Frame(parent, bg=C_PANEL)
        f.pack(fill="x", padx=12, pady=3)
        btn = tk.Button(f, text=texto, command=comando,
                        bg=C_CARD, fg=color, activebackground=C_BG,
                        activeforeground=color, relief="flat", cursor="hand2",
                        font=("Courier New", 9, "bold"), padx=10, pady=6,
                        borderwidth=0, highlightthickness=1,
                        highlightbackground=C_BORDER)
        btn.pack(fill="x")

    def _canvas_placeholder(self, canvas, texto):
        canvas.update_idletasks()
        w, h = canvas.winfo_width() or 640, canvas.winfo_height() or 360
        canvas.create_text(w//2, h//2, text=texto, fill=C_MUTED,
                           font=("Courier New", 11), anchor="center")

    def _mostrar_en_canvas(self, canvas, tk_img):
        canvas._tk_img = tk_img  # evitar GC
        canvas.delete("all")
        canvas.update_idletasks()
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        iw, ih = tk_img.width(), tk_img.height()
        canvas.create_image(cw//2 - iw//2, ch//2 - ih//2,
                            anchor="nw", image=tk_img)

    def _dibujar_placeholder_fig(self, fig, texto):
        ax = fig.add_subplot(111)
        ax.set_facecolor(C_BG)
        ax.text(0.5, 0.5, texto, ha="center", va="center",
                color=C_MUTED, fontsize=11, transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)

    def log(self, msg, tag=""):
        def _do():
            self.log_text.config(state="normal")
            self.log_text.insert("end", msg + "\n", tag)
            self.log_text.see("end")
            self.log_text.config(state="disabled")
        self.after(0, _do)

    # ─────────────────────────────────────────────────────────────
    # VERIFICACIÓN INICIAL
    # ─────────────────────────────────────────────────────────────
    def _verificar_dependencias(self):
        msgs = []
        if not TF_OK:  msgs.append("⚠  TensorFlow no encontrado — pip install tensorflow")
        if not CV2_OK: msgs.append("⚠  OpenCV no encontrado — pip install opencv-python")
        if msgs:
            for m in msgs:
                self.log(m, "warn")
            self.lbl_modelo_estado.config(text="\n".join(msgs), fg=C_RED)
        else:
            self.log("✔  Todas las dependencias OK.", "ok")
            self.log(f"   TensorFlow {tf.__version__}", "inf")

        # Crear estructura de carpetas si no existe
        for split in ["entrenamiento", "prueba"]:
            for cls in CLASES:
                os.makedirs(os.path.join("dataset", split, cls), exist_ok=True)
        self.log("✔  Estructura de carpetas lista.", "ok")


# =============================================================
# ENTRADA
# =============================================================
if __name__ == "__main__":
    app = AppCNN()
    app.mainloop()