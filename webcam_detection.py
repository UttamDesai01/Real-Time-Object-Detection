# =============================================================================
# FILE     : modules/webcam_detection.py
# PURPOSE  : Handles live webcam detection routes using YOLOv5s.
#
# ROUTES:
#   GET  /webcam               — Serves the live webcam page (webcam.html)
#   POST /process_frame_webcam — Receives one JPEG frame from the browser,
#                                runs YOLOv5s detection, and returns JSON with
#                                bounding box coordinates + class labels.
#
# HOW LIVE DETECTION WORKS:
#   The browser (webcam.js) captures frames from the laptop camera and sends
#   them here as base64-encoded JPEG strings via HTTP POST every 1.5 seconds.
#   This server-side function decodes the image, runs YOLOv5s, and returns JSON.
#   The browser then draws the bounding boxes on a transparent canvas overlay.
#
# KEY DIFFERENCE FROM YOLOv3 VERSION:
#   YOLOv3: blob → net.forward(output_layers) → manual parse → manual NMS
#   YOLOv5s: model(frame) → results[0].boxes → done (auto NMS included)
#
#   No more output_layers, blobFromImage, or NMSBoxes needed!
#
# FRAME SANITY CHECK (important — carried over from YOLOv3 version):
#   Some laptop cameras (e.g. Chicony 04f2:b7b9) can produce corrupted
#   green-tinted frames. Sending these to YOLO causes thousands of false
#   detections (800+ objects on a solid green frame).
#   We check pixel statistics before running detection:
#     - Low std_dev (< 15) → almost solid colour → skip
#     - High green channel relative to R+B → green screen → skip
#
# KEY CONCEPTS:
#   - JSON API        : This route acts as a REST API endpoint
#   - base64 decoding : Browser sends image as text, we decode to binary
#   - PIL/Pillow      : Opens the decoded image bytes
#   - Confidence 0.60 : Slightly lower than YOLOv3's 0.75 since YOLOv5s is
#                       more accurate and better calibrated on webcam frames
# =============================================================================

# Flask imports
from flask import Blueprint, render_template, request, jsonify, current_app

# Standard library
import base64    # Decode base64-encoded image data from browser
import io        # BytesIO — treat bytes as a file object for PIL
import traceback # Detailed error output

# Third-party libraries
import cv2               # OpenCV — image colour conversion and drawing
import numpy as np       # NumPy — array operations
from PIL import Image    # Pillow — decode JPEG bytes to array

# Local — per-class box config (colors, size filters, enabled/scale)
from modules.class_config import get_class_config, apply_box_filter, get_display_label


# Create the webcam Blueprint
webcam_bp = Blueprint('webcam_detection', __name__, url_prefix='/')


# =============================================================================
# ROUTE : GET /webcam
# PURPOSE: Renders the Live Webcam Detection page.
# =============================================================================
@webcam_bp.route('/webcam')
def webcam_page():
    """Serve the live webcam detection HTML page."""
    try:
        return render_template('webcam.html')
    except Exception as e:
        print(f"❌ Error loading webcam page: {e}")
        return "Error loading webcam page", 400


# =============================================================================
# ROUTE : POST /process_frame_webcam
# PURPOSE: Receives a single JPEG frame from webcam.js, runs YOLOv5s detection,
#          and returns a JSON list of detected objects with bounding boxes.
#
# REQUEST BODY (JSON):
#   { "image": "data:image/jpeg;base64,/9j/4AAQ..." }
#
# RESPONSE (JSON):
#   { "detections": [
#       { "label": "person", "confidence": 0.923, "box": [x, y, w, h], "color": "#00ff00" },
#       { "label": "chair",  "confidence": 0.812, "box": [x, y, w, h], "color": "#ffa500" }
#   ]}
# =============================================================================
@webcam_bp.route('/process_frame_webcam', methods=['POST'])
def process_frame_webcam():
    """Decode a webcam frame, run YOLOv5s, and return detections as JSON."""
    try:
        # ── Parse JSON request body ───────────────────────────────────────────
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400

        # ── Retrieve YOLOv5s model from Flask app context ─────────────────────
        # KEY CHANGE FROM YOLOv3:
        #   YOLOv3: current_app.net, current_app.output_layers
        #   YOLOv5s: current_app.model (Ultralytics YOLO)
        model   = current_app.model
        classes = current_app.classes

        # Validate model is present
        if model is None:
            return jsonify({'error': 'YOLOv5s model not loaded'}), 500
        if not classes:
            return jsonify({'error': 'Classes not loaded'}), 500

        # ── Decode the base64 image from the browser ──────────────────────────
        # The browser sends: "data:image/jpeg;base64,<base64data>"
        # We need only the base64 part after the comma.
        try:
            image_data  = data['image'].split(',')[1] if ',' in data['image'] \
                          else data['image']
            image_bytes = base64.b64decode(image_data)       # text → binary bytes
            image       = Image.open(io.BytesIO(image_bytes)) # binary → PIL Image
            frame       = np.array(image)                     # PIL Image → NumPy array
        except Exception as e:
            print(f"❌ Error decoding image: {e}")
            return jsonify({'error': 'Invalid image data'}), 400

        # ── FRAME SANITY CHECK ────────────────────────────────────────────────
        # This guard prevents YOLOv5s from processing corrupted camera frames.
        # A valid real-world frame has varied pixel values (high std_dev).
        # A corrupted/green frame has low variance or a dominant green channel.
        #
        # Without this check, a green frame causes hundreds of false detections!
        try:
            # Average across RGB channels → grayscale-equivalent for std_dev check
            gray      = np.mean(frame, axis=2)
            std_dev   = float(np.std(gray))          # How varied the pixels are

            mean_green = float(np.mean(frame[:, :, 1]))  # Green channel average
            mean_red   = float(np.mean(frame[:, :, 0]))  # Red channel average
            mean_blue  = float(np.mean(frame[:, :, 2]))  # Blue channel average

            # Condition 1: Very low variance = nearly solid colour = corrupted frame
            if std_dev < 15:
                return jsonify({'detections': [], 'note': 'Low variance frame skipped'})

            # Condition 2: Green channel dominates = green screen artefact
            if mean_green > 180 and mean_green > (mean_red + mean_blue) * 1.5:
                return jsonify({'detections': [], 'note': 'Green-tinted frame skipped'})

        except Exception:
            pass  # If sanity check itself errors, continue with detection anyway

        # ── Convert colour space: RGB (PIL) → BGR (OpenCV) ───────────────────
        # PIL uses RGB order; OpenCV and YOLOv5s (behind the scenes) expect BGR
        try:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"❌ Error converting color space: {e}")
            return jsonify({'error': 'Failed to process image colours'}), 400

        try:
            height, width, channels = frame_bgr.shape

            if width <= 0 or height <= 0:
                return jsonify({'error': 'Invalid frame dimensions'}), 400

            # ── Run YOLOv8n inference on the webcam frame ─────────────────────
            # YOLOv8n is more accurate and better calibrated than YOLOv5s.
            #
            # conf=0.45  — Lower than before (0.60) since YOLOv8n is more confident
            #              Catches more real objects without many false positives
            # iou=0.40   — Strict NMS: removes boxes overlapping > 40%
            # imgsz=416  — Balance: faster than 640, more accurate than 320
            #              Use 640 for max accuracy (slower), 320 for max speed
            # verbose=False — Suppress Ultralytics console spam
            results = model(
                frame_bgr,
                conf=0.45,
                iou=0.40,
                imgsz=416,
                verbose=False
            )

            # ── Parse detections from results ─────────────────────────────────
            # results[0].boxes contains all detections that survived NMS.
            # results[0].boxes.xyxy → tensor of [x1, y1, x2, y2] per detection
            # results[0].boxes.conf → tensor of confidence scores
            # results[0].boxes.cls  → tensor of class indices
            detections = []

            if results and len(results) > 0 and results[0].boxes is not None:
                boxes_data = results[0].boxes

                for box in boxes_data:
                    # ── Extract detection data from box object ────────────────
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    confidence      = float(box.conf[0].cpu().numpy())
                    class_id        = int(box.cls[0].cpu().numpy())

                    # Guard against NaN/Inf confidence values
                    if not np.isfinite(confidence):
                        confidence = 0.0

                    # Convert xyxy → xywh format
                    x, y = x1, y1
                    w, h = x2 - x1, y2 - y1

                    # Get class label from model's names list
                    raw_label = classes[class_id] if class_id < len(classes) \
                                else f"Unknown_{class_id}"

                    # Apply alias: model name → custom display name
                    # e.g. "airplane" → "fan" (defined in LABEL_ALIASES)
                    display_label = get_display_label(raw_label)

                    # Apply per-class filter and scale (uses raw_label for lookup)
                    accept, x, y, w, h = apply_box_filter(raw_label, x, y, w, h)
                    if not accept:
                        continue   # Class disabled or box wrong size — skip

                    # Get per-class color for JavaScript canvas drawing (uses raw_label)
                    cfg = get_class_config(raw_label)
                    # Convert BGR (OpenCV) → RGB hex for JavaScript canvas
                    b, g, r = cfg["color_bgr"]
                    color_hex = f"#{r:02x}{g:02x}{b:02x}"

                    detections.append({
                        "label"     : display_label,   # alias-applied name
                        "confidence": round(float(confidence), 3),
                        "box"       : [int(x), int(y), int(w), int(h)],
                        "color"     : color_hex
                    })

            print(f"✓ Webcam frame processed: {len(detections)} objects detected")
            # Return JSON — webcam.js reads this to draw bounding boxes on canvas
            return jsonify({'detections': detections})

        except Exception as e:
            print(f"❌ Error in YOLOv5s detection pipeline: {e}")
            traceback.print_exc()
            return jsonify({'error': f'Detection failed: {str(e)}'}), 500

    except Exception as e:
        print(f"❌ Unexpected error in process_frame_webcam: {e}")
        traceback.print_exc()
        return jsonify({'error': 'Internal server error'}), 500