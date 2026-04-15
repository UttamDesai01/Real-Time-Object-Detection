# =============================================================================
# FILE     : modules/image_detection.py
# PURPOSE  : Handles image upload and YOLOv5s object detection for still images.
#
# ROUTE:
#   POST /upload_image  — Receives an uploaded image file, runs YOLOv5s detection,
#                         draws bounding boxes, and returns result.html with
#                         the annotated image encoded as base64.
#
# YOLOv5s DETECTION PIPELINE (step by step):
#   1. Read image from disk using OpenCV (cv2.imread)
#   2. Pass image directly to model() — Ultralytics handles preprocessing internally
#   3. model() returns a Results object with all detections (NMS already applied!)
#   4. Loop through results[0].boxes to get: xyxy coords, confidence, class_id
#   5. Apply per-class filter from class_config.py (min/max size, enabled, scale)
#   6. Draw bounding boxes and labels on the image using cv2.rectangle/putText
#   7. Save & encode the annotated image as base64 for embedding in HTML
#
# KEY DIFFERENCE FROM YOLOv3:
#   YOLOv3: blob → forward(output_layers) → manual parse 3 scale outputs → manual NMS
#   YOLOv5s: model(image) → results (NMS done!) → results[0].boxes (direct access)
#
#   No more:
#     - cv2.dnn.blobFromImage()
#     - net.setInput() / net.forward()
#     - Manual score parsing (detection[5:])
#     - Manual NMS (cv2.dnn.NMSBoxes)
#
# KEY CONCEPTS:
#   - Ultralytics YOLO  : model(image) returns Results object with .boxes
#   - results[0].boxes  : Contains xyxy, confidence, cls for each detection
#   - Blueprint         : Flask module pattern for organising routes
#   - Base64            : Encodes binary image as text for HTML/JSON embedding
# =============================================================================

# Flask imports
from flask import Blueprint, render_template, request, current_app
from werkzeug.utils import secure_filename

# Standard library
import base64
import os
import traceback

# Third-party libraries
import cv2
import numpy as np

# Local — per-class configuration (colours, size filters, scale)
from modules.class_config import get_class_config, apply_box_filter, get_display_label


# Create the Blueprint
image_bp = Blueprint('image_detection', __name__, url_prefix='/')


# =============================================================================
# FUNCTION : perform_image_detection(image_path)
# PURPOSE  : Core YOLOv5s detection logic for a single image file.
#
# PARAMETERS:
#   image_path (str) — Absolute or relative path to the saved image file
#
# RETURNS:
#   detected_image_bytes (bytes) — JPEG bytes of the annotated image
#   detection_details    (str)   — Text summary of all detections
# =============================================================================
def perform_image_detection(image_path):
    """Detect objects in an image using the loaded YOLOv5s model."""
    try:
        # ── Validation: check the file actually exists ────────────────────────
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        # ── Retrieve YOLOv5s model from Flask's app context ───────────────────
        # These were loaded once at startup in app.py and stored in current_app.
        # KEY CHANGE FROM YOLOv3:
        #   YOLOv3 used: current_app.net, current_app.classes, current_app.output_layers
        #   YOLOv5s uses: current_app.model, current_app.classes  (no output_layers!)
        model   = current_app.model    # Ultralytics YOLO model object
        classes = current_app.classes  # List of 80 COCO class name strings

        # Validate that the model loaded successfully
        if model is None:
            raise ValueError("YOLOv5s model not loaded. Check app.py load_yolov5()")
        if not classes:
            raise ValueError("Classes not loaded. Check load_yolov5() in app.py")

        # ── STEP 1: Read the image from disk ──────────────────────────────────
        # cv2.imread returns a NumPy array of shape (height, width, 3) in BGR format
        print(f"Reading image: {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to read image (may be corrupted): {image_path}")

        height, width, channels = image.shape
        print(f"Image dimensions: {width}x{height}, channels: {channels}")

        # ── STEP 2: Run YOLOv8n inference ─────────────────────────────────────
        # model(image) is the ENTIRE detection pipeline:
        #   - Preprocessing: resize to 640x640, normalize to [0,1]
        #   - Forward pass through PyTorch YOLOv8n network
        #   - Non-Maximum Suppression (NMS) applied automatically
        #   - Returns a list of Results objects (one per image)
        #
        # ACCURACY SETTINGS (YOLOv8n optimised):
        #   conf=0.35   — Lower threshold = catches more objects (better recall)
        #                 Increase to 0.6+ if you see too many false positives
        #   iou=0.40    — Stricter NMS: removes boxes overlapping > 40%
        #   imgsz=640   — Full 640px input = maximum detection accuracy
        #   verbose=False — Suppress Ultralytics console output
        print("Running YOLOv8n inference (conf=0.35, iou=0.40, imgsz=640)...")
        results = model(image, conf=0.35, iou=0.40, imgsz=640, verbose=False)

        # ── STEP 3: Parse detections from results ─────────────────────────────
        # results is a list; results[0] is the first (and only) image result.
        # results[0].boxes contains all survived detections after NMS.
        #
        # Each box object has:
        #   .xyxy[0]  — [x1, y1, x2, y2] bounding box corners in pixels
        #   .conf[0]  — Confidence score (float, 0.0-1.0)
        #   .cls[0]   — Class index (int)
        detections = []

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes_data = results[0].boxes  # All detections for this image

            for box in boxes_data:
                # Extract bounding box coordinates (top-left x1,y1 and bottom-right x2,y2)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence      = float(box.conf[0].cpu().numpy())
                class_id        = int(box.cls[0].cpu().numpy())

                # Convert (x1,y1,x2,y2) → (x,y,w,h) format for our code consistency
                # x1,y1 = top-left corner; w,h = width and height of box
                # Explicitly convert to Python int (not numpy int64) for JSON serialization
                x = int(x1)
                y = int(y1)
                w = int(x2 - x1)
                h = int(y2 - y1)

                # Get class label string from model's names list
                raw_label = classes[class_id] if class_id < len(classes) \
                            else f"Unknown_{class_id}"

                # Apply alias: convert model name → custom display name
                # e.g. "airplane" → "fan"  (set in LABEL_ALIASES in class_config.py)
                # CLASS_CONFIG filter uses raw_label; display uses display_label
                display_label = get_display_label(raw_label)

                # Apply per-class filter + scale from class_config.py
                # NOTE: uses raw_label so CLASS_CONFIG keys still match model names
                accept, x, y, w, h = apply_box_filter(raw_label, x, y, w, h)
                if not accept:
                    continue   # Skip this detection (disabled or wrong size)

                # Get per-class color from class_config.py
                cfg   = get_class_config(raw_label)
                color = cfg["color_bgr"]   # Unique color per class!

                # Store detection info — use display_label in output
                # Store confidence as float (not string) for JSON serialization
                detections.append({
                    "label"     : display_label,
                    "confidence": confidence,
                    "box"       : [x, y, w, h]
                })

                # Draw colored rectangle around detected object
                cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

                # Draw label text above the box — shows custom alias name
                cv2.putText(
                    image,
                    f"{display_label}: {int(confidence * 100)}%",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )

        # ── STEP 6: Encode the annotated image as bytes ───────────────────────
        # Encode directly to JPEG in memory (no temp file needed)
        success, encoded_image = cv2.imencode('.jpg', image)
        if not success:
            raise ValueError("Failed to encode annotated image to JPEG")

        img_buffer_bytes = encoded_image.tobytes()

        # Build structured detection list for TABLE display in result.html
        # Each entry is a dict with: #, Class, Confidence %, Box (x y w h)
        detection_details = []
        for idx, det in enumerate(detections, 1):
            detection_details.append({
                "no"        : idx,
                "label"     : det['label'],
                "confidence": f"{det['confidence'] * 100:.1f}%",
                "x"         : int(det['box'][0]),
                "y"         : int(det['box'][1]),
                "w"         : int(det['box'][2]),
                "h"         : int(det['box'][3]),
            })
        if not detections:
            detection_details = []  # Empty list = "No objects detected" shown in template

        print(f"Detection complete. Found {len(detections)} objects")
        return img_buffer_bytes, detection_details

    except FileNotFoundError as e:
        print(f"❌ File Error: {e}")
        raise
    except ValueError as e:
        print(f"❌ Value Error: {e}")
        raise
    except Exception as e:
        print(f"❌ Unexpected error in image detection: {e}")
        traceback.print_exc()
        raise


# =============================================================================
# ROUTE : POST /upload_image
# PURPOSE: Receives the uploaded image from the HTML form, saves it temporarily,
#          calls the detection function, then returns result.html with results.
#
# FLOW:
#   Browser → POST /upload_image (with image file)
#   → Save image to temp/ folder
#   → Run YOLOv5s detection (perform_image_detection)
#   → Encode annotated image as base64
#   → Render result.html with base64 image + detection text
#   → Browser shows detected image inline
# =============================================================================
@image_bp.route('/upload_image', methods=['POST'])
def upload_image():
    """Handle image upload, run YOLOv5s detection, and return the result page."""
    try:
        # ── Validate: ensure a file was actually included in the request ──────
        if 'image' not in request.files:
            return "❌ Error: No image part in the request.", 400

        file = request.files['image']  # Get the uploaded file object

        if file.filename == '':
            return "❌ Error: No image selected.", 400

        if not file:
            return "❌ Error: Invalid file.", 400

        # ── Ensure temp directory exists ──────────────────────────────────────
        temp_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "temp"))
        os.makedirs(temp_dir, exist_ok=True)

        # ── Save the uploaded file to the temp/ folder ────────────────────────
        # secure_filename() removes invalid characters for Windows/Linux filesystems
        sanitized_filename = secure_filename(file.filename)
        if not sanitized_filename:
            return "❌ Error: Invalid filename after sanitization.", 400
        
        image_path = os.path.normpath(os.path.join(temp_dir, sanitized_filename))
        print(f"Attempting to save image to: {image_path}")
        file.save(image_path)
        print(f"Image saved to: {image_path}")

        # ── Run YOLOv5s detection ─────────────────────────────────────────────
        detected_image_bytes, detection_details = perform_image_detection(image_path)

        # ── Clean up the original uploaded file ───────────────────────────────
        if os.path.exists(image_path):
            os.remove(image_path)

        # ── Return the result HTML page with embedded detected image ──────────
        # base64.b64encode() converts binary bytes to a text string
        # .decode('utf-8') converts bytes → Python str for the Jinja2 template
        return render_template(
            'result.html',
            detected_image_bytes=base64.b64encode(detected_image_bytes).decode('utf-8'),
            detection_details=detection_details,
            input_type='image',          # Tells result.html to show the image section
            original_filename=sanitized_filename
        )

    except Exception as e:
        print(f"❌ Error in upload_image: {e}")
        traceback.print_exc()
        return f"❌ Error processing image: {str(e)}", 400