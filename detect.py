from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train-2/weights/best.pt")
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    annotated = model(frame, conf=0.2, device=0)[0].plot()
    cv2.imshow("Detection", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()