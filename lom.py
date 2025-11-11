import cv2
import mediapipe as mp
import requests
import time

# ====== TELEGRAM CONFIG ======
BOT_TOKEN = "8314750392:AAGGXY3HwEYgkJwXfMBxoFJ1Kd1U89CFWPc"
CHAT_ID = 7707514933

def send_telegram_photo(image_path, caption=""):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        files = {"photo": photo}
        data = {"chat_id": CHAT_ID, "caption": caption}
        requests.post(url, files=files, data=data)

# ====== MEDIAPIPE CONFIG ======
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)
last_sent_time = 0
cooldown = 10  # วินาทีป้องกันส่งถี่เกินไป

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)
    h, w, _ = frame.shape

    if results.pose_landmarks:
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        landmarks = results.pose_landmarks.landmark
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]

        x_min, x_max = int(min(xs)), int(max(xs))
        y_min, y_max = int(min(ys)), int(max(ys))

        head_y = landmarks[mp_pose.PoseLandmark.NOSE].y
        ankle_y = (landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y +
                   landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].y) / 2

        status = "STANDING"
        color = (0, 255, 0)

        if abs(head_y - ankle_y) < 0.25:
            status = "FALL DETECTED"
            color = (0, 0, 255)

            # ส่ง Telegram เมื่อพบการล้ม
            now = time.time()
            if now - last_sent_time > cooldown:
                image_path = "fall_detected.jpg"
                cv2.imwrite(image_path, frame)
                send_telegram_photo(image_path, "🚨 ตรวจพบการล้ม!")
                last_sent_time = now

        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
        cv2.putText(frame, status, (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)

    cv2.imshow("Fall Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
