import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort

# --------------------------------------------
# 1 Load ONNX via ONNX Runtime
# --------------------------------------------
sess = ort.InferenceSession(
    "model_bs-32_lr-0.001_dropout-0.5.onnx",
    providers=["CPUExecutionProvider"]
)
input_meta = sess.get_inputs()[0]
input_name = input_meta.name
input_shape = input_meta.shape  # e.g. [1, 299, 299, 3] atau [1, 3, 299, 299]

# Tentukan layout berdasarkan dimensi yang sama dengan 3:
if isinstance(input_shape[1], int) and input_shape[1] == 3:
    layout = "NCHW"
elif isinstance(input_shape[-1], int) and input_shape[-1] == 3:
    layout = "NHWC"
else:
    raise ValueError(f"Gagal deteksi layout model: {input_shape}")

# --------------------------------------------
# 2 Init MediaPipe Face Detection
# --------------------------------------------
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

# --------------------------------------------
# 3 Buka webcam
# --------------------------------------------
cap = cv2.VideoCapture(0)  # ganti ke 1 untuk kamera eksternal

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    if results.detections:
        for det in results.detections:
            bbox = det.location_data.relative_bounding_box
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            face = frame[y1:y1+bh, x1:x1+bw]
            if face.size == 0:
                continue

            # Resize dan normalisasi
            face_resized = cv2.resize(face, (299, 299))
            img = face_resized.astype(np.float32) / 255.0

            # Siapkan tensor sesuai layout
            if layout == "NCHW":
                # HWC -> CHW -> add batch
                img_in = img.transpose(2, 0, 1)[np.newaxis, ...]
            else:  # NHWC
                img_in = img[np.newaxis, ...]

            # Inference
            outputs = sess.run(None, {input_name: img_in})
            prob_female = float(outputs[0][0])

            # Interpretasi
            if prob_female > 0.5:
                label, conf, color = "Female", prob_female, (255, 0, 255)
            else:
                label, conf, color = "Male", 1 - prob_female, (0, 255, 255)

            # Gambar hasil
            cv2.rectangle(frame, (x1, y1), (x1 + bw, y1 + bh), color, 2)
            cv2.putText(
                frame,
                f"{label} ({conf*100:.1f}%)",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

    cv2.imshow("Gender Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
