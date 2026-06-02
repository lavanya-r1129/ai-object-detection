# install ultralytics opencv-python

from ultralytics import YOLO
import cv2

# Load YOLO model
print("Loading YOLOv8 Model...")
model = YOLO("yolov8n.pt")
print("YOLOv8 Model Loaded Successfully")

# Open webcam
cap = cv2.VideoCapture(0)

# Check camera
if not cap.isOpened():
    print("Cannot access camera")
    exit()

# AI switch
ai_enabled = False

print("===================================")
print("Press A -> ON/OFF AI Detection")
print("Press Q -> Quit")
print("===================================")

while True:

    # Read webcam frame
    success, frame = cap.read()

    if not success:
        break

    # Resize for smooth performance
    frame = cv2.resize(frame, (900, 600))

    # If AI is ON
    if ai_enabled:

        # Detect objects
        results = model(frame)

        # Get results
        result = results[0]

        # Draw detections
        for box in result.boxes:

            # Coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Confidence
            confidence = float(box.conf[0])

            # Class ID
            class_id = int(box.cls[0])

            # Label name
            label = model.names[class_id]

            # Detection text
            text = f"{label} {confidence*100:.1f}%"

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            # Draw text
            cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

    # AI status text
    status = "AI : ON" if ai_enabled else "AI : OFF"

    cv2.putText(
        frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        3
    )

    # Show output window
    cv2.imshow("AI Object Detection", frame)

    # Keyboard controls
    key = cv2.waitKey(1)

    # A = toggle AI
    if key == ord('a'):
        ai_enabled = not ai_enabled

    # Q = quit
    if key == ord('q'):
        break

# Release camera
cap.release()

# Close windows
cv2.destroyAllWindows()