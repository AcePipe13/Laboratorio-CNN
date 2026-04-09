import cv2
import os
import random
import shutil

def extraer_y_dividir_dataset(video_path, area_nombre, dataset_root="dataset", intervalo_frames=10, porcentaje_prueba=0.2):
    """
    Extrae frames de un video y los divide automáticamente en:
    - entrenamiento/area_x/
    - prueba/area_x/
    
    El 20% (o el porcentaje definido) se asigna aleatoriamente a prueba.
    """

    # -----------------------------
    # 1. Verificar existencia video
    # -----------------------------
    if not os.path.exists(video_path):
        print(f"❌ ERROR: El archivo '{video_path}' no existe.")
        print("Archivos disponibles:", os.listdir("."))
        return

    # -----------------------------
    # 2. Abrir video
    # -----------------------------
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ ERROR: No se pudo abrir el video.")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"✅ Video detectado: {total_frames} frames | {fps} FPS")

    if total_frames <= 0:
        print("❌ ERROR: Video vacío o formato no compatible.")
        return

    # -----------------------------
    # 3. Crear carpetas temporales
    # -----------------------------
    temp_folder = os.path.join(dataset_root, "temp_frames")
    os.makedirs(temp_folder, exist_ok=True)

    entrenamiento_folder = os.path.join(dataset_root, "entrenamiento", area_nombre)
    prueba_folder = os.path.join(dataset_root, "prueba", area_nombre)

    os.makedirs(entrenamiento_folder, exist_ok=True)
    os.makedirs(prueba_folder, exist_ok=True)

    # -----------------------------
    # 4. Extraer frames
    # -----------------------------
    count = 0
    saved_count = 0
    frames_guardados = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % intervalo_frames == 0:
            nombre_archivo = os.path.join(temp_folder, f"frame_{saved_count:04d}.jpg")
            success = cv2.imwrite(nombre_archivo, frame)

            if success:
                frames_guardados.append(nombre_archivo)
                saved_count += 1
            else:
                print(f"❌ Error guardando {nombre_archivo}")

        count += 1

    cap.release()

    print(f"📸 Frames extraídos: {saved_count}")

    # -----------------------------
    # 5. Selección aleatoria 20% prueba
    # -----------------------------
    cantidad_prueba = int(len(frames_guardados) * porcentaje_prueba)
    frames_prueba = random.sample(frames_guardados, cantidad_prueba)

    # -----------------------------
    # 6. Mover imágenes
    # -----------------------------
    for frame_path in frames_guardados:
        nombre = os.path.basename(frame_path)

        if frame_path in frames_prueba:
            destino = os.path.join(prueba_folder, nombre)
        else:
            destino = os.path.join(entrenamiento_folder, nombre)

        shutil.move(frame_path, destino)

    # Eliminar carpeta temporal vacía
    os.rmdir(temp_folder)

    print(f"✅ Entrenamiento: {len(frames_guardados) - cantidad_prueba} imágenes")
    print(f"✅ Prueba: {cantidad_prueba} imágenes")
    print("🎯 Dataset creado correctamente")


# --------------------------------------
# EJEMPLO DE USO
# --------------------------------------
archivo = "Bano.mp4"
extraer_y_dividir_dataset(
    video_path=archivo,
    area_nombre="area_1",
    intervalo_frames=2,
    porcentaje_prueba=0.2
)
archivo = "Acensor.mp4"
extraer_y_dividir_dataset(
    video_path=archivo,
    area_nombre="area_2",
    intervalo_frames=2,
    porcentaje_prueba=0.2
)
archivo = "Escaleras.mp4"
extraer_y_dividir_dataset(
    video_path=archivo,
    area_nombre="area_3",
    intervalo_frames=2,
    porcentaje_prueba=0.2
)
archivo = "Pasillo.mp4"
extraer_y_dividir_dataset(
    video_path=archivo,
    area_nombre="area_4",
    intervalo_frames=2,
    porcentaje_prueba=0.2
)
