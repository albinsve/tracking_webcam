import cv2

cap = cv2.VideoCapture(0)

output_dir = 'recordings/sample.mp4'

# Get video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

print(f"Capture found with resolution: {width} x {height} at {fps} FPS")

# Create video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_dir, fourcc, fps, (width, height))

while True:
    ok, frame = cap.read()
    if not ok:
        break 

    cv2.imshow("webcamera", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
