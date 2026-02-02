from flask import Flask, render_template, Response, jsonify, request
import cv2, time, threading
from ultralytics import YOLO

app = Flask(__name__)

# ================= LOAD BOTH MODELS =================
coco_model = YOLO("yolov8n.pt")  # COCO
custom_model = YOLO("runs/detect/train6/weights/best.pt")  # YOUR MODEL

# ================= CAMERA =================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ================= GLOBAL STATE =================
latest_frame = None
lock = threading.Lock()
mode = None

last_boxes = []          # (x1,y1,x2,y2,label,conf)
detected_objects = set()

search_object = None
search_status = ""
caption_text = ""

# ================= CAMERA THREAD =================
def camera_loop():
    global latest_frame
    while True:
        ret, frame = cap.read()
        if ret:
            with lock:
                latest_frame = frame.copy()
        time.sleep(0.01)

# ================= DETECTION THREAD =================
def detection_loop():
    global last_boxes, detected_objects, caption_text, search_status

    while True:
        if latest_frame is None:
            time.sleep(0.1)
            continue

        with lock:
            frame = latest_frame.copy()

        boxes = []
        objs = set()

        # -------- COCO MODEL --------
        coco_results = coco_model(frame, conf=0.4, verbose=False)
        for r in coco_results:
            for b in r.boxes:
                label = coco_model.names[int(b.cls)]
                if label == "cell phone":  # avoid conflict
                    continue
                x1,y1,x2,y2 = map(int, b.xyxy[0])
                boxes.append((x1,y1,x2,y2,label,b.conf.item()))
                objs.add(label.lower())

        # -------- CUSTOM MODEL (PRIORITY) --------
        custom_results = custom_model(frame, conf=0.4, verbose=False)
        for r in custom_results:
            for b in r.boxes:
                label = custom_model.names[int(b.cls)]
                x1,y1,x2,y2 = map(int, b.xyxy[0])

                # 🔥 REMOVE OVERLAPPING COCO BOXES
                boxes = [bx for bx in boxes if not (
                    abs(bx[0]-x1)<40 and abs(bx[1]-y1)<40
                )]

                boxes.append((x1,y1,x2,y2,label,b.conf.item()))
                objs.add(label.lower())

        last_boxes = boxes
        detected_objects = objs

        # -------- SEARCH STATUS --------
        if search_object:
            if search_object in objs:
                search_status = f"OBJECT FOUND: {search_object}"
            else:
                search_status = f"Searching for {search_object}..."

        # -------- LIVE CAPTION --------
        if mode == "caption":
            if "person" in objs:
                others = [o for o in objs if o != "person"]
                caption_text = (
                    f"A person with {', '.join(others)}"
                    if others else "A person is present"
                )
            elif objs:
                caption_text = f"Detected {', '.join(objs)}"
            else:
                caption_text = "No significant object detected"

        time.sleep(0.4)

# ================= VIDEO STREAM =================
def generate_frames():
    while True:
        if latest_frame is None or mode is None:
            time.sleep(0.05)
            continue

        with lock:
            frame = latest_frame.copy()

        display = frame.copy()

        # DRAW BOXES
        if mode == "detect":
            for x1,y1,x2,y2,label,conf in last_boxes:
                cv2.rectangle(display,(x1,y1),(x2,y2),(0,255,180),2)
                cv2.putText(display,f"{label} {conf:.2f}",
                    (x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,180),2)

            if search_object:
                cv2.rectangle(display,(0,0),(display.shape[1],40),(0,0,0),-1)
                cv2.putText(display,search_status,(15,28),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,180),2)

        # LIVE CAPTION
        if mode == "caption":
            h,w = display.shape[:2]
            cv2.rectangle(display,(0,h-45),(w,h),(0,0,0),-1)
            cv2.putText(display,caption_text,(15,h-15),
                cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,180),2)

        _, buffer = cv2.imencode(".jpg", display)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

# ================= ROUTES =================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/set_mode/<m>")
def set_mode(m):
    global mode
    mode = m if m in ["detect","caption"] else None
    return ("",204)

@app.route("/detections")
def detections():
    return jsonify(sorted(detected_objects))

@app.route("/search_object", methods=["POST"])
def search():
    global search_object, search_status
    search_object = request.json.get("object","").lower()
    search_status = f"Searching for {search_object}..."
    return jsonify({"status":"ok"})

# ================= START =================
if __name__ == "__main__":
    threading.Thread(target=camera_loop, daemon=True).start()
    threading.Thread(target=detection_loop, daemon=True).start()
    app.run(debug=False, threaded=True)
