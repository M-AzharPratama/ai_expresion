import cv2
from fer import FER
import time
from collections import deque

# Inisialisasi detektor ekspresi wajah
detector = FER(mtcnn=False)

# Buka kamera
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Buffer untuk stabilisasi emosi
emotion_window = deque(maxlen=10)  # rata-rata dari 10 frame terakhir

frame_count = 0
skip_frames = 5
results_cache = []
prev_time = time.time()
fps_display_interval = 1
frame_rate = 0
frame_count_fps = 0
stable_emotion = "neutral"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    frame_count_fps += 1
    current_time = time.time()

    # Hitung FPS
    if (current_time - prev_time) > fps_display_interval:
        frame_rate = frame_count_fps / (current_time - prev_time)
        prev_time = current_time
        frame_count_fps = 0

    # Jalankan deteksi tiap beberapa frame
    if frame_count % skip_frames == 0:
        results_cache = detector.detect_emotions(frame)

    if results_cache:
        for result in results_cache:
            (x, y, w, h) = result["box"]
            emotions = result["emotions"]
            top_emotion = max(emotions, key=emotions.get)
            confidence = emotions[top_emotion]

            # Masukkan hasil ke buffer hanya jika cukup yakin
            if confidence > 0.6:
                emotion_window.append(top_emotion)

            # Hitung emosi dominan dari buffer
            if len(emotion_window) > 0:
                stable_emotion = max(set(emotion_window), key=emotion_window.count)

            # Gambar wajah dan emosi yang distabilkan
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{stable_emotion}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # Tampilkan FPS
    cv2.putText(frame, f"FPS: {frame_rate:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Facial Expression Detection (Stabilized)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
