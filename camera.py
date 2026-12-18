import torch, cv2, random, time, pickle as pkl
import numpy as np
import threading
from datetime import datetime
from util import write_results, load_classes
from preprocess import letterbox_image
from darknet import Darknet

# ── GPU setup ──
CUDA = torch.cuda.is_available()
if CUDA:
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.set_default_tensor_type('torch.cuda.FloatTensor')

print(f"[INFO] CUDA available: {CUDA}")

# ── Dangerous animals ──
DANGEROUS_ANIMALS = {
    'bear':     {'threat': 'critical', 'message': '🐻 BEAR detected! Extremely dangerous — do NOT approach!'},
    'elephant': {'threat': 'critical', 'message': '🐘 ELEPHANT detected! Large and unpredictable — keep far away!'},
    'dog':      {'threat': 'warning',  'message': '🐕 DOG detected! Could be aggressive — stay cautious.'},
    'horse':    {'threat': 'warning',  'message': '🐎 HORSE detected! Can kick or charge — maintain distance.'},
    'cow':      {'threat': 'warning',  'message': '🐄 COW detected! May charge if provoked — keep distance.'},
    'cat':      {'threat': 'caution',  'message': '🐈 CAT detected nearby. Generally low risk.'},
    'bird':     {'threat': 'caution',  'message': '🐦 BIRD detected nearby. Generally low risk.'},
}

# ── Shared state (written by background thread, read by Flask routes) ──
detection_data = []
alert_data     = {"active": False, "alerts": [], "history": []}
latest_jpeg    = b''
_lock          = threading.Lock()


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def prep_image(img, inp_dim):
    img_lb = letterbox_image(img, (inp_dim, inp_dim))
    img_   = img_lb[:, :, ::-1].transpose(2, 0, 1).copy()
    tensor = torch.from_numpy(img_).float().div(255.0).unsqueeze(0)
    return tensor


def draw_detection(row, frame, classes, colors, det_list, alert_list):
    """Draw one bounding box and collect data."""
    x1, y1, x2, y2 = int(row[1]), int(row[2]), int(row[3]), int(row[4])
    cls   = int(row[-1])
    label = classes[cls]
    color = random.choice(colors)

    # Distance formula
    w = x2 - x1
    h = y2 - y1
    if w + h * 360 == 0:
        return
    distance = (2 * 3.14 * 180) / (w + h * 360) * 1000 + 3

    is_dangerous = label.lower() in DANGEROUS_ANIMALS

    det_list.append({
        "label": label,
        "distance": round(distance, 2),
        "bbox": [x1, y1, x2, y2],
        "dangerous": is_dangerous
    })

    font      = cv2.FONT_HERSHEY_DUPLEX
    fscale    = 0.55
    fthick    = 1

    if is_dangerous:
        info   = DANGEROUS_ANIMALS[label.lower()]
        threat = info['threat']
        box_c  = (0, 0, 255) if threat == 'critical' else \
                 (0, 140, 255) if threat == 'warning' else (0, 220, 220)
        thick  = 4 if threat == 'critical' else 3 if threat == 'warning' else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_c, thick)
        txt = f"⚠ {label.upper()}  {distance:.0f} in"
        cv2.putText(frame, txt, (x1, max(y1 - 8, 14)), font, 0.65, box_c, 2, cv2.LINE_AA)
        alert_list.append({
            "label":    label,
            "threat":   threat,
            "message":  info['message'],
            "distance": round(distance, 2),
            "time":     datetime.now().strftime("%H:%M:%S")
        })
    else:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label,              (x1, max(y1 - 16, 14)), font, fscale, (255,255,255), fthick, cv2.LINE_AA)
        cv2.putText(frame, f"{distance:.1f}in",(x1, max(y1 -  2, 28)), font, fscale, (0, 230, 0),  fthick, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  Background detection thread
# ─────────────────────────────────────────────

class DetectionThread(threading.Thread):
    """
    Runs continuously in the background:
      - reads camera frames
      - runs YOLO inference
      - updates detection_data, alert_data, latest_jpeg
    Flask routes just read those shared variables.
    """

    INP_DIM              = 320   # tiny works great at 320 — fast on CPU, still detects well
    CONFIDENCE           = 0.55  # raised — reduces false positives significantly
    DANGER_MIN_CONF      = 0.60  # extra-high threshold specifically for dangerous animals
    NMS_THRESH           = 0.4
    CAM_W                = 640
    CAM_H                = 480
    ALERT_CONFIRM_FRAMES = 4     # animal must appear this many consecutive frames to alert
    ALERT_CLEAR_FRAMES   = 6     # animal must be absent this many frames before alert clears

    def __init__(self, cam_id=0):
        super().__init__(daemon=True)
        self._stop_event = threading.Event()
        self.cam_id      = cam_id

    def run(self):
        global detection_data, alert_data, latest_jpeg

        # ── Load model once ──
        print("[INFO] Loading YOLOv3-tiny model …")
        model = Darknet("cfg/yolov3-tiny.cfg")
        model.load_weights("yolov3-tiny.weights")
        model.net_info["height"] = self.INP_DIM
        model.eval()
        if CUDA:
            model.cuda()
        print("[INFO] Model ready.")

        classes = load_classes("data/coco.names")
        colors  = pkl.load(open("pallete", "rb"))

        # ── Open camera ──
        cap = cv2.VideoCapture(self.cam_id, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.CAM_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)

        t_prev = time.time()

        # ── Consecutive-frame counters per dangerous animal label ──
        # confirm_counts[label]: frames in a row this animal has been seen
        # clear_counts[label]:   frames in a row this animal has been absent
        # confirmed[label]:      whether the alert is currently active
        confirm_counts = {k: 0 for k in DANGEROUS_ANIMALS}
        clear_counts   = {k: 0 for k in DANGEROUS_ANIMALS}
        confirmed      = {k: False for k in DANGEROUS_ANIMALS}

        while not self._stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.resize(frame, (self.CAM_W, self.CAM_H))
            det_list          = []
            # Set of dangerous-animal labels actually seen this frame (above DANGER_MIN_CONF)
            seen_danger_labels = set()

            try:
                with torch.no_grad():
                    tensor = prep_image(frame, self.INP_DIM)
                    if CUDA:
                        tensor = tensor.cuda()

                    output = model(tensor, CUDA)
                    output = write_results(
                        output, self.CONFIDENCE, 80,
                        nms=True, nms_conf=self.NMS_THRESH
                    )

                    if type(output) != int and output.shape[0] > 0:
                        output[:, 1:5] = torch.clamp(
                            output[:, 1:5], 0.0, float(self.INP_DIM)
                        ) / self.INP_DIM
                        output[:, 1] *= frame.shape[1]   # x1
                        output[:, 2] *= frame.shape[0]   # y1
                        output[:, 3] *= frame.shape[1]   # x2
                        output[:, 4] *= frame.shape[0]   # y2

                        for row in output:
                            cls       = int(row[-1])
                            label     = classes[cls]
                            obj_conf  = float(row[5])   # objectness × class score

                            # Skip dangerous animals that don't meet the higher threshold
                            if label.lower() in DANGEROUS_ANIMALS and obj_conf < self.DANGER_MIN_CONF:
                                continue

                            draw_detection(row, frame, classes, colors, det_list, [])
                            if label.lower() in DANGEROUS_ANIMALS:
                                seen_danger_labels.add(label.lower())

            except Exception as e:
                print(f"[ERROR] Detection: {e}")

            # ── Consecutive-frames confirmation logic ──
            confirmed_alerts = []
            for animal in DANGEROUS_ANIMALS:
                if animal in seen_danger_labels:
                    # Animal seen this frame → increment confirm, reset clear
                    confirm_counts[animal] += 1
                    clear_counts[animal]    = 0
                    if confirm_counts[animal] >= self.ALERT_CONFIRM_FRAMES:
                        confirmed[animal] = True
                else:
                    # Animal not seen this frame → increment clear, reset confirm
                    confirm_counts[animal] = 0
                    clear_counts[animal]  += 1
                    if clear_counts[animal] >= self.ALERT_CLEAR_FRAMES:
                        confirmed[animal]     = False
                        clear_counts[animal]  = 0

                # If confirmed, add to active alerts
                if confirmed[animal]:
                    # Find the closest detection distance for this animal
                    dist = next(
                        (d["distance"] for d in det_list if d["label"].lower() == animal),
                        0
                    )
                    info = DANGEROUS_ANIMALS[animal]
                    confirmed_alerts.append({
                        "label":    animal,
                        "threat":   info["threat"],
                        "message":  info["message"],
                        "distance": dist,
                        "time":     datetime.now().strftime("%H:%M:%S")
                    })
                    # Also draw the danger box on the frame for confirmed animals
                    for d in det_list:
                        if d["label"].lower() == animal:
                            x1, y1, x2, y2 = d["bbox"]
                            box_c = (0,0,255) if info["threat"]=="critical" else \
                                    (0,140,255) if info["threat"]=="warning" else (0,220,220)
                            thick = 4 if info["threat"]=="critical" else 3 if info["threat"]=="warning" else 2
                            cv2.rectangle(frame, (x1,y1), (x2,y2), box_c, thick)
                            cv2.putText(frame, f"⚠ DANGER: {animal.upper()} ({d['distance']:.0f}in)",
                                        (x1, max(y1-8,14)), cv2.FONT_HERSHEY_DUPLEX, 0.65, box_c, 2, cv2.LINE_AA)

            # ── Mark dangerous detections in det_list ──
            for d in det_list:
                d["dangerous"] = confirmed[d["label"].lower()] if d["label"].lower() in confirmed else False

            # ── FPS overlay ──
            t_now = time.time()
            fps   = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 24),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 230, 0), 1, cv2.LINE_AA)

            # ── JPEG encode ──
            ret2, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ret2:
                continue

            # ── Update shared state (thread-safe) ──
            with _lock:
                latest_jpeg        = jpeg.tobytes()
                detection_data[:]  = det_list
                alert_data["active"]  = bool(confirmed_alerts)
                alert_data["alerts"]  = confirmed_alerts
                if confirmed_alerts:
                    for a in confirmed_alerts:
                        # Only add to history if not already the last entry for this animal
                        if not alert_data["history"] or alert_data["history"][0]["label"] != a["label"]:
                            alert_data["history"].insert(0, a)
                    alert_data["history"] = alert_data["history"][:20]

        cap.release()

    def stop(self):
        self._stop_event.set()


# ── Start background thread immediately when module is imported ──
_detector = DetectionThread(cam_id=0)
_detector.start()


def get_jpeg():
    """Return the latest encoded JPEG frame."""
    with _lock:
        return latest_jpeg


def get_detections():
    with _lock:
        return list(detection_data)


def get_alerts():
    with _lock:
        return dict(alert_data)