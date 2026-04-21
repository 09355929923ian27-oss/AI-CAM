from ultralytics import YOLO
import cv2
import os
from datetime import datetime

# 1. Setup
model = YOLO("runs/detect/train2/weights/best.pt")
save_path = "captured_parcels"

if not os.path.exists(save_path):
    os.makedirs(save_path)

cap = cv2.VideoCapture(0)
print("Starting Camera... Waiting for high-confidence detection.")

# --- NEW VARIABLES ---
capture_count = 0
max_captures = 3
# ---------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(
        source=frame, 
        conf=0.15, 
        imgsz=640, 
        verbose=False,
        augment=True,
        iou=0.45
    )

    detection_in_this_frame = False

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            
            if conf >= 0.90:
                capture_count += 1
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"parcel_{timestamp}.jpg"
                full_path = os.path.join(save_path, filename)
                
                cv2.imwrite(full_path, frame)
                print(f"[{capture_count}/{max_captures}] Captured! Confidence: {conf:.2f}")
                
                detection_in_this_frame = True
                
                # Check if we hit the limit
                if capture_count >= max_captures:
                    print("Limit reached. Closing system.")
                    cap.release()
                    cv2.destroyAllWindows()
                    exit() # Stops the entire script immediately

    # Display the feed
    annotated_frame = results[0].plot()
    cv2.imshow("Thesis AI Camera - Live Test", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()