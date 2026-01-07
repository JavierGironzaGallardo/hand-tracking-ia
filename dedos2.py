import cv2
import mediapipe as mp

# -------- CONFIG --------
INPUT_VIDEO = "input.mp4"
OUTPUT_VIDEO = "output.mp4"
# ------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    print("❌ No se pudo abrir el video.")
    exit()

# FPS
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30.0

# Redimensionado rápido
display_width = 640
orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
aspect_ratio = orig_height / orig_width
display_height = int(display_width * aspect_ratio)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (display_width, display_height))

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 🔥 COLORES VIVOS (BGR)
COLOR_POINTS = (0, 255, 255)     # Amarillo neón
COLOR_LINES  = (255, 0, 255)     # Magenta neón
COLOR_GLOW   = (255, 255, 0)     # Cian glow

print("🚀 Procesando con overlay fuerte (Q para salir)")

def draw_neon_hand(frame, hand_landmarks):
    overlay = frame.copy()
    h, w = frame.shape[:2]

    points = []
    for lm in hand_landmarks.landmark:
        points.append((int(lm.x * w), int(lm.y * h)))

    # --- GLOW (líneas gruesas) ---
    for a, b in mp_hands.HAND_CONNECTIONS:
        cv2.line(overlay, points[a], points[b], COLOR_GLOW, 12, cv2.LINE_AA)

    for (x, y) in points:
        cv2.circle(overlay, (x, y), 10, COLOR_GLOW, -1, cv2.LINE_AA)

    overlay = cv2.GaussianBlur(overlay, (25, 25), 0)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # --- TRAZO PRINCIPAL (nítido) ---
    for a, b in mp_hands.HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], COLOR_LINES, 3, cv2.LINE_AA)

    for (x, y) in points:
        cv2.circle(frame, (x, y), 5, COLOR_POINTS, -1, cv2.LINE_AA)


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (display_width, display_height))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            draw_neon_hand(frame, hand)

    cv2.imshow("Hand Tracking IA", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
hands.close()
cv2.destroyAllWindows()

print(f"\n✅ Video guardado como: {OUTPUT_VIDEO}")
