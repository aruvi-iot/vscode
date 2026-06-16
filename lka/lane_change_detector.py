import cv2
import numpy as np
import json

# -------------------------------
# ROI MASK
# -------------------------------
def region_of_interest(img):
    height, width = img.shape
    mask = np.zeros_like(img)

    polygon = np.array([[
        (0, height),
        (width, height),
        (width//2, int(height * 0.6))
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(img, mask)


# -------------------------------
# DETECT LINES
# -------------------------------
def detect_lanes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    roi = region_of_interest(edges)

    lines = cv2.HoughLinesP(
        roi,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=50,
        maxLineGap=150
    )

    return lines


# -------------------------------
# AVERAGE LEFT & RIGHT LANES
# -------------------------------
def average_slope_intercept(frame, lines):
    left_fit = []
    right_fit = []

    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = line[0]

        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1

        if slope < -0.5:
            left_fit.append((slope, intercept))
        elif slope > 0.5:
            right_fit.append((slope, intercept))

    left_lane = np.mean(left_fit, axis=0) if left_fit else None
    right_lane = np.mean(right_fit, axis=0) if right_fit else None

    return left_lane, right_lane


# -------------------------------
# CREATE LINE POINTS
# -------------------------------
def make_points(frame, line):
    height, width, _ = frame.shape
    slope, intercept = line

    y1 = height
    y2 = int(height * 0.6)

    if slope == 0:
        return None

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    return [x1, y1, x2, y2]


# -------------------------------
# DRAW LANES
# -------------------------------
def draw_lanes(frame, left_lane, right_lane):
    if left_lane is not None:
        pts = make_points(frame, left_lane)
        if pts:
            cv2.line(frame, (pts[0], pts[1]), (pts[2], pts[3]), (0, 255, 0), 5)

    if right_lane is not None:
        pts = make_points(frame, right_lane)
        if pts:
            cv2.line(frame, (pts[0], pts[1]), (pts[2], pts[3]), (0, 255, 0), 5)


# -------------------------------
# DRAW LANE AREA (ADAS STYLE)
# -------------------------------
def draw_lane_area(frame, left_lane, right_lane):
    if left_lane is None or right_lane is None:
        return

    left = make_points(frame, left_lane)
    right = make_points(frame, right_lane)

    if left is None or right is None:
        return

    pts = np.array([
        [left[0], left[1]],
        [left[2], left[3]],
        [right[2], right[3]],
        [right[0], right[1]]
    ])

    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], (0, 255, 0))
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)


# -------------------------------
# LANE CHANGE DETECTOR
# -------------------------------
class LaneChangeDetector:
    def __init__(self):
        self.prev_offset = None

    def detect(self, offset):
        if self.prev_offset is None:
            self.prev_offset = offset
            return "NONE", 0.0

        diff = offset - self.prev_offset
        self.prev_offset = offset

        if diff > 20:
            return "RIGHT", min(abs(diff)/100, 1.0)
        elif diff < -20:
            return "LEFT", min(abs(diff)/100, 1.0)
        else:
            return "NONE", 0.5


# -------------------------------
# MAIN PROCESS
# -------------------------------
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    detector = LaneChangeDetector()

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0:
        fps = 30

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter("output.mp4", fourcc, fps, (width, height))

    results = []
    frame_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        lines = detect_lanes(frame)
        left_lane, right_lane = average_slope_intercept(frame, lines)

        draw_lanes(frame, left_lane, right_lane)
        draw_lane_area(frame, left_lane, right_lane)

        vehicle_center = width / 2

        if left_lane is not None and right_lane is not None:
            left_pts = make_points(frame, left_lane)
            right_pts = make_points(frame, right_lane)

            if left_pts and right_pts:
                lane_center = (left_pts[0] + right_pts[0]) / 2
                offset = vehicle_center - lane_center

                direction, confidence = detector.detect(offset)

                data = {
                    "frame": frame_id,
                    "offset": float(offset),
                    "lane_change": direction,
                    "confidence": float(confidence)
                }

                results.append(data)

                # Draw info
                cv2.putText(frame, f"{direction} ({confidence:.2f})",
                            (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 2)

                # Draw center line
                cv2.line(frame,
                         (int(vehicle_center), height),
                         (int(lane_center), height//2),
                         (255, 0, 0), 3)

        out.write(frame)
        frame_id += 1

    cap.release()
    out.release()

    # Save JSON
    with open("output.json", "w") as f:
        json.dump(results, f, indent=4)

    print("Done!")
    print("output.mp4 generated")
    print("output.json generated")


# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    process_video("challenge_video.mp4")