"""
- Module for tracking a phone and visulizing its path in 2D.
- Data given through the webcam and process with a YOLOv8 model.
- Prediction and estimation performed with CA Kalman filter
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

import kalman

# Toggle between live webcam (0) and recorded video (1)
USE_RECORDED = False  # Set to True to use recorded video, False for live webcam
VIDEO_SOURCE = './recordings/sample.mp4' if USE_RECORDED else 0

# Defining the input videostream
cap = cv2.VideoCapture(VIDEO_SOURCE)

model = YOLO('yolov8n.pt')

# Defining the frame resolution and size
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
center_x = width // 2
center_y = height // 2  

# Use frame-based timing for consistency
dt = 0.033  # Default to ~30fps if fps is invalid

kalman.dt = dt  # Set the Kalman filter's dt

# INitialize Kalman filter state and covariance
x = np.array([center_x, center_y, 0, 0, 0, 0], dtype=float)  # Initial state: [x, y, vx, vy, ax, ay]
P = np.eye(6) * 1000  # Initial covariance

# Storage for tracking data
measurements = []
predictions = []
updates = []
estimations = []

while True:
    ok, frame = cap.read()
    if not ok:
        break 

    results = model(frame, classes=[67], verbose=False)

    x_pred, P = kalman.predict(x, P, dt)

    predictions.append((x_pred[0], x_pred[1]))

    if len(results) > 0 and len(results[0].boxes) > 0:
        box = results[0].boxes[0].xyxy[0].cpu().numpy()
        
        # Calculate object center
        obj_x = int((box[0] + box[2]) / 2)
        obj_y = int((box[1] + box[3]) / 2)

        measurements.append((obj_x, obj_y))

        z = np.array([obj_x, obj_y], dtype=float)
        x_up, P = kalman.update(x_pred, P, z)
        x = x_up
        updates.append((x_up[0], x_up[1]))

        # Draw visual markers
        cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)
        cv2.circle(frame, (obj_x, obj_y), 5, (0, 0, 255), -1)
        
    
    else:
        x = x_pred
        
        measurements.append((None, None))  # No measurement
        updates.append((None, None))  # No update
        
    estimations.append((x[0], x[1]))

    cv2.circle(frame , (int(x[0]), int(x[1])), 3, (255, 0, 0), -1)

    cv2.putText(frame, f"Velocity: {np.linalg.norm(x[2:]):.2f} px/s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Display frame
    cv2.imshow("Webcam Object Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


### Visualization of the tracking results

print("Visualizing tracking results...")
print(f"Total measurements: {len(measurements)}, Predictions: {len(predictions)}, Updates: {len(updates)}")

plt.figure()

plt.plot([m[0] for m in measurements if m[0] is not None], [m[1] for m in measurements if m[1] is not None], 'x-', label='Measurements')
#plt.plot([p[0] for p in predictions], [p[1] for p in predictions], 'o-', label='Predictions')
#plt.plot([u[0] for u in updates if u[0] is not None], [u[1] for u in updates if u[1] is not None], '-', label='Updates')
plt.plot([e[0] for e in estimations], [e[1] for e in estimations], 's-', label='Estimations')

plt.title('Object Tracking with Kalman Filter')
plt.xlabel('X Position')
plt.ylabel('Y Position')
# Invert the y-axis so plotted coordinates match image pixel coordinates (origin at top-left)
plt.gca().invert_yaxis()
plt.legend()
plt.show()
