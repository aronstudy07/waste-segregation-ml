"""
Waste Classification — Real-Time Camera Inference
==================================================
15 waste classes | Blue bounding box | Live webcam detection

Usage:
    python inference.py --model outputs/<run_id>/best_model.pth
    python inference.py --model outputs/<run_id>/best_model.pth --camera 0 --threshold 0.65
"""

import cv2
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import warnings
from collections import deque
from torchvision import transforms, models

warnings.filterwarnings("ignore")


# ─── CONFIG ───────────────────────────────────────────────────────────────────
MOTION_THRESHOLD  = 2000
MOTION_COOLDOWN_S = 1.5
CONF_THRESHOLD    = 0.65
IMG_SIZE          = 224

BOX_COLOR     = (255, 100, 0)   # Blue (BGR)
BOX_THICKNESS = 3
CORNER_LENGTH = 28
CORNER_THICK  = 5

# ── 15 Waste Classes ──────────────────────────────────────────────────────────
WASTE_CLASSES = [
    "plastic",
    "glass",
    "metal",
    "card board",
    "food wastage",
    "battery",
    "biological",
    "cloths",
    "egg waste",
    "paper",
    "office waste",
    "shoe",
    "styrofoam",
    "paper cups",
    "tea bags",
    "steel cans",
]

DISPOSAL_TIPS = {
    "plastic":      "Rinse & drop in blue recycling bin",
    "glass":        "Place in glass recycling container",
    "metal":        "Crush cans, place in metal recycling bin",
    "card board":   "Flatten & place in cardboard recycling",
    "food wastage": "Add to compost or green waste bin",
    "battery":      "Take to hazardous waste drop-off point",
    "biological":   "Dispose in biohazard / organic waste bin",
    "cloths":       "Donate if reusable, else textile recycling",
    "egg waste":    "Add to compost bin",
    "paper":        "Fold & place in paper recycling bin",
    "office waste": "Shred sensitive docs, recycle the rest",
    "shoe":         "Donate if wearable, else special waste bin",
    "styrofoam":    "Check local depot — avoid general bin",
    "paper cups":   "Remove lid, recycle if clean & dry",
    "tea bags":     "Compost if plastic-free, else general bin",
    "steel cans":   "Rinse, crush & place in metal recycling bin",
}

CLASS_COLORS = {
    "plastic":      ( 52, 211, 153),   # green
    "glass":        ( 59, 130, 246),   # blue
    "metal":        (251, 191,  36),   # yellow
    "card board":   (249, 115,  22),   # orange
    "food wastage": (167, 139, 250),   # purple
    "battery":      ( 34, 211, 238),   # cyan
    "biological":   (  0, 200, 100),   # lime
    "cloths":       (236,  72, 153),   # pink
    "egg waste":    (253, 224,  71),   # light yellow
    "paper":        (148, 163, 184),   # slate
    "office waste": (251, 146,  60),   # amber
    "shoe":         (129, 140, 248),   # indigo
    "styrofoam":    (240, 240, 240),   # white-grey
    "paper cups":   (204, 153, 102),   # tan/brown
    "tea bags":     ( 90, 160,  90),   # olive green
    "steel cans":   (180, 200, 220),   # steel silver-blue
}
# ──────────────────────────────────────────────────────────────────────────────


# ─── MODEL ────────────────────────────────────────────────────────────────────
class WasteClassifier(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.backbone = models.efficientnet_b3(weights=None)
        in_features   = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def load_model(model_path: str):
    checkpoint  = torch.load(model_path, map_location="cpu")
    class_names = checkpoint["class_names"]
    config      = checkpoint.get("config", {})
    num_classes = len(class_names)

    model = WasteClassifier(num_classes=num_classes, dropout=config.get("dropout", 0.4))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    model  = model.to(device)

    print(f"✅ Model loaded")
    print(f"   Classes ({num_classes}): {class_names}")
    print(f"   Device : {device}")
    return model, class_names, device


# ─── PREPROCESSING ────────────────────────────────────────────────────────────
def get_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def predict(model, frame_rgb, transform, class_names, device):
    tensor = transform(frame_rgb).unsqueeze(0).to(device)
    logits = model(tensor)
    probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idx    = int(np.argmax(probs))
    return class_names[idx], float(probs[idx]), probs


# ─── MOTION DETECTION ─────────────────────────────────────────────────────────
class MotionDetector:
    def __init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=False
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame):
        mask = self.bg_subtractor.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return False, 0, None

        largest = max(contours, key=cv2.contourArea)
        area    = cv2.contourArea(largest)

        if area < MOTION_THRESHOLD:
            return False, int(area), None

        x, y, w, h = cv2.boundingRect(largest)
        return True, int(area), (x, y, w, h)


# ─── BLUE BOUNDING BOX ───────────────────────────────────────────────────────
def draw_bounding_box(frame, bbox, class_name, confidence, show_label):
    if bbox is None:
        return frame

    x, y, w, h = bbox
    fh, fw     = frame.shape[:2]

    pad = 20
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, fw)
    y2 = min(y + h + pad, fh)

    # Main blue rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)

    # Corner accents
    cl, ct = CORNER_LENGTH, CORNER_THICK
    cv2.line(frame, (x1, y1), (x1 + cl, y1), BOX_COLOR, ct)
    cv2.line(frame, (x1, y1), (x1, y1 + cl), BOX_COLOR, ct)
    cv2.line(frame, (x2, y1), (x2 - cl, y1), BOX_COLOR, ct)
    cv2.line(frame, (x2, y1), (x2, y1 + cl), BOX_COLOR, ct)
    cv2.line(frame, (x1, y2), (x1 + cl, y2), BOX_COLOR, ct)
    cv2.line(frame, (x1, y2), (x1, y2 - cl), BOX_COLOR, ct)
    cv2.line(frame, (x2, y2), (x2 - cl, y2), BOX_COLOR, ct)
    cv2.line(frame, (x2, y2), (x2, y2 - cl), BOX_COLOR, ct)

    # Label tag above box
    if show_label and class_name:
        label = f"  {class_name.upper()}  {confidence*100:.1f}%  "
        font  = cv2.FONT_HERSHEY_DUPLEX
        fs, thick = 0.62, 2
        (tw, th), _ = cv2.getTextSize(label, font, fs, thick)

        tag_x1 = x1
        tag_y1 = max(y1 - th - 16, 0)
        tag_x2 = x1 + tw
        tag_y2 = y1

        cv2.rectangle(frame, (tag_x1, tag_y1), (tag_x2, tag_y2), BOX_COLOR, -1)
        cv2.putText(frame, label, (tag_x1, tag_y2 - 5),
                    font, fs, (255, 255, 255), thick, cv2.LINE_AA)

    return frame


# ─── UI PANELS ───────────────────────────────────────────────────────────────
def draw_result_panel(frame, class_name, confidence, probs, class_names):
    h, w  = frame.shape[:2]
    color = CLASS_COLORS.get(class_name, (255, 255, 255))

    # Bottom panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 130), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)

    tip = DISPOSAL_TIPS.get(class_name, "")
    cv2.putText(frame, tip, (15, h - 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (210, 210, 210), 1, cv2.LINE_AA)

    # Confidence bar
    bar_x, bar_y, bar_h = 15, h - 58, 12
    bar_w = int((w - 30) * confidence)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + (w - 30), bar_y + bar_h), (50, 50, 50), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w,    bar_y + bar_h), color, -1)
    cv2.putText(frame, f"Confidence: {confidence*100:.1f}%",
                (bar_x, h - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (170, 170, 170), 1)

    cv2.putText(frame, class_name.upper(),
                (15, h - 18), cv2.FONT_HERSHEY_DUPLEX, 0.85, color, 2, cv2.LINE_AA)

    # Right panel — all 15 class probability bars
    panel_x = w - 210
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (panel_x - 8, 78),
                  (w - 4, 84 + len(class_names) * 24), (12, 12, 12), -1)
    frame = cv2.addWeighted(overlay2, 0.65, frame, 0.35, 0)

    for i, (cls, prob) in enumerate(zip(class_names, probs)):
        py        = 94 + i * 24
        c         = CLASS_COLORS.get(cls, (120, 120, 120))
        txt_color = c if cls == class_name else (130, 130, 130)
        cv2.putText(frame, cls[:13], (panel_x, py),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, txt_color, 1)
        bw = int(112 * prob)
        cv2.rectangle(frame, (panel_x,     py + 2), (panel_x + 112, py + 9),  (40, 40, 40), -1)
        cv2.rectangle(frame, (panel_x,     py + 2), (panel_x + bw,  py + 9),  c, -1)
        cv2.putText(frame, f"{prob*100:.0f}%", (panel_x + 116, py + 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (130, 130, 130), 1)

    return frame


def draw_scanning(frame):
    h, w    = frame.shape[:2]
    t       = time.time()
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 50), (w, h), (8, 8, 8), -1)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
    dots  = "." * (int(t * 2) % 4)
    cv2.putText(frame, f"Scanning for waste{dots}", (15, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (70, 200, 110), 1, cv2.LINE_AA)
    return frame


def draw_header(frame, fps, num_classes):
    cv2.putText(frame, "WASTE DETECTOR", (10, 28),
                cv2.FONT_HERSHEY_DUPLEX, 0.82, (60, 220, 120), 2, cv2.LINE_AA)
    cv2.putText(frame, f"{num_classes} classes  |  FPS: {fps:.1f}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.putText(frame, "Press Q to quit", (10, 67),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
    return frame


# ─── MAIN LOOP ────────────────────────────────────────────────────────────────
def run_inference(model_path: str, camera_id: int = 0, conf_threshold: float = CONF_THRESHOLD):
    model, class_names, device = load_model(model_path)
    transform  = get_transform()
    motion_det = MotionDetector()

    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print(f"❌ Cannot open camera {camera_id}")
        print(f"   Try: python inference.py --model {model_path} --camera 1")
        return

    print(f"\n🎥 Camera live! Hold waste in front of the camera.")
    print(f"   Blue box appears around detected objects.")
    print(f"   Confidence threshold : {conf_threshold*100:.0f}%")
    print(f"   Press Q to quit.\n")

    last_detection_time = 0
    last_class          = None
    last_conf           = 0.0
    last_probs          = np.zeros(len(class_names))
    last_bbox           = None
    fps_deque           = deque(maxlen=30)
    t_prev              = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Lost camera feed.")
            break

        t_now = time.time()
        fps_deque.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        fps    = np.mean(fps_deque)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        has_motion, _, bbox = motion_det.detect(frame)
        cooldown_ok = (t_now - last_detection_time) > MOTION_COOLDOWN_S

        if has_motion and bbox is not None:
            last_bbox = bbox

        if has_motion and cooldown_ok:
            class_name, confidence, probs = predict(
                model, frame_rgb, transform, class_names, device
            )
            if confidence >= conf_threshold:
                last_class          = class_name
                last_conf           = confidence
                last_probs          = probs
                last_detection_time = t_now
                print(f"  🗑️  {class_name:<20}  conf={confidence*100:.1f}%")

        # Draw
        frame      = draw_header(frame, fps, len(class_names))
        time_since = t_now - last_detection_time
        detected   = last_class is not None and time_since < 4.0

        if last_bbox is not None and time_since < 4.0:
            frame = draw_bounding_box(
                frame, last_bbox, last_class, last_conf, show_label=detected
            )

        if detected:
            frame = draw_result_panel(frame, last_class, last_conf, last_probs, class_names)
        else:
            frame = draw_scanning(frame)

        cv2.imshow("Waste Classifier - 15 Classes", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n👋 Camera closed. Goodbye!")


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Real-time waste detection — 15 classes")
    p.add_argument("--model",     type=str,   required=True)
    p.add_argument("--camera",    type=int,   default=0)
    p.add_argument("--threshold", type=float, default=CONF_THRESHOLD)
    args = p.parse_args()

    run_inference(args.model, args.camera, args.threshold)
