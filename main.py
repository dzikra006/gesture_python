import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import threading

# Inisialisasi suara TTS
engine = pyttsx3.init(driverName='sapi5')
engine.setProperty('rate', 160)
engine.setProperty('volume', 1.0)

is_speaking = False
def speak(text):
    global is_speaking
    if is_speaking:
        return
    def run():
        global is_speaking
        try:
            is_speaking = True
            engine.say(text)
            engine.runAndWait()
        finally:
            is_speaking = False
    t = threading.Thread(target=run)
    t.daemon = True
    t.start()
    
# Inisialisasi mediapipe hand
mp_hands = mp.solutions.hands
HL = mp_hands.HandLandmark
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

last_gesture = None

# Fungsi untuk mengenali gesture tangan
def recognize_gesture(hand):
    index_open = hand.landmark[HL.INDEX_FINGER_TIP].y < hand.landmark[HL.INDEX_FINGER_MCP].y
    middle_open = hand.landmark[HL.MIDDLE_FINGER_TIP].y < hand.landmark[HL.MIDDLE_FINGER_MCP].y
    ring_open = hand.landmark[HL.RING_FINGER_TIP].y < hand.landmark[HL.RING_FINGER_MCP].y
    pinky_open = hand.landmark[HL.PINKY_TIP].y < hand.landmark[HL.PINKY_MCP].y

    thumb_tip = np.array([hand.landmark[HL.THUMB_TIP].x, hand.landmark[HL.THUMB_TIP].y])
    index_mcp = np.array([hand.landmark[HL.INDEX_FINGER_MCP].x, hand.landmark[HL.INDEX_FINGER_MCP].y])
    thumb_distance = np.linalg.norm(thumb_tip - index_mcp)
    thumb_open = thumb_distance > 0.15 


    if thumb_open and index_open and middle_open and ring_open and pinky_open:
        return "Perkenalkan"
    if thumb_open and index_open and pinky_open and not middle_open and not ring_open:
        return "Dilla"
    if not thumb_open and index_open and pinky_open and not middle_open and not ring_open:
        return "Nama Saya"
    if not thumb_open and not index_open and not middle_open and not ring_open and not pinky_open:
        return "Terima Kasih"   
    return "UNKNOWN"

# Proses suara berdasarkan gesture
def process_gesture(gesture):
    global last_gesture
    if gesture != last_gesture and gesture != "UNKNOWN":
        last_gesture = gesture
        if not is_speaking:
          speak(gesture) 
          

# Fungsi untuk mendeteksi tangan dengan mediapipe
def detect_hand_gesture(image, hand_tracker):
    global last_gesture
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hand_tracker.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            gesture = recognize_gesture(hand_landmarks)
            process_gesture(gesture)
            mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.putText(image, gesture, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        last_gesture = None
    return image

# Membuka kamera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Tidak dapat membuka kamera")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Gagal menangkap frame")
        break
    frame = cv2.flip(frame, 1)
    frame = detect_hand_gesture(frame, hands)
    cv2.imshow("Hand Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()