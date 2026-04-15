# =============================================================================
# FILE     : app.py
# PURPOSE  : Main entry point of the Real-Time Object Detection Flask Web Application
# AUTHOR   : Uttam Desai
# DATE     : 2025
#
# DESCRIPTION:
#   This file initialises the Flask web server, loads the YOLOv8n deep-learning
#   model into memory once (at startup), and registers all route blueprints.
#
# KEY CONCEPTS USED:
#   - Flask      : Python micro web-framework used to serve pages and handle requests
#   - YOLOv8n    : "You Only Look Once" v8 nano — PyTorch-based real-time object
#                  detection model by Ultralytics. Faster and more accurate than YOLOv5.
#   - Ultralytics: Python library that provides a simple API to load and run YOLOv5/v8
#   - Blueprint  : Flask feature to split routes across multiple files (modules)
#
# KEY DIFFERENCE FROM YOLOv3:
#   YOLOv3 used cv2.dnn.readNet() to load Darknet .weights + .cfg files (~236 MB).
#   YOLOv8n uses the Ultralytics library (PyTorch) which:
#     - Auto-downloads yolov8n.pt (~6 MB) on first run
#     - Is MUCH simpler: model(image) returns results directly
#     - No manual blob creation, no output layer parsing, no NMS code needed
#     - Built-in NMS, confidence filtering, and class name lookup
# =============================================================================

# ── Standard library imports ──────────────────────────────────────────────────
import os          # File/directory operations
import traceback   # Detailed error reporting for debugging

# ── Third-party library imports ───────────────────────────────────────────────
from flask import Flask, current_app   # Flask web framework
from ultralytics import YOLO           # YOLOv5s model loader (Ultralytics library)

# ── Local module imports (our own Blueprint route files) ──────────────────────
from modules.image_detection  import image_bp   # Routes: /upload_image
from modules.video_detection  import video_bp   # Routes: /upload_video
from modules.webcam_detection import webcam_bp  # Routes: /webcam, /process_frame_webcam
from modules.main             import main_bp    # Routes: /, /result, /result2


# =============================================================================
# WORKING DIRECTORY SETUP
# Always set the working directory to THIS file's folder so that relative
# paths like "yolov5s.pt" always resolve correctly, regardless of where
# the user launches the app from.
# =============================================================================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(APP_DIR)

# Create the temporary upload folder if it doesn't already exist.
# This folder stores uploaded images/videos during processing.
temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "temp")
os.makedirs(temp_dir, exist_ok=True)
print("✔ Created 'temp' directory for temporary file uploads")


# =============================================================================
# FLASK APPLICATION INSTANCE
# __name__ tells Flask the root path of the application so it can find
# the 'templates/' and 'static/' folders automatically.
# =============================================================================
app = Flask(__name__)


# =============================================================================
# FUNCTION : load_yolov8()
# PURPOSE  : Loads the YOLOv8n neural network model into memory using Ultralytics.
#
# MODEL FILE:
#   yolov8n.pt  — Pre-trained YOLOv8 nano model (~6 MB).
#                 Auto-downloaded from Ultralytics on first run if not found.
#                 Trained on COCO dataset (80 classes).
#
# HOW YOLOv8 WORKS (compared to YOLOv5):
#   YOLOv5 (old): YOLO('yolov5s.pt') → model(image) → results (slower)
#   YOLOv8 (new): YOLO('yolov8n.pt') → model(image) → results (faster & better!)
#
#   The Ultralytics API handles:
#     1. Image preprocessing (resize, normalize)
#     2. Forward pass through the PyTorch network
#     3. Non-Maximum Suppression (NMS) automatically
#     4. Result parsing: returns boxes, confidence, class labels directly
#
# RETURNS:
#   model   — The loaded Ultralytics YOLO model object
#   classes — List of 80 COCO class name strings (from model.names)
# =============================================================================
def load_yolov8():
    """Load YOLOv8n model using Ultralytics with step-by-step error handling."""

    print("=" * 50)
    print("Loading YOLOv8n model...")
    print("="  * 50)

    model   = None
    classes = []

    try:
        # ── STEP 1: Check if local model file exists ──────────────────────────
        # On first run, yolov8n.pt does NOT exist — Ultralytics downloads it.
        # On subsequent runs, the local file is used (faster startup).
        print("\n[STEP 1] Checking for YOLOv8n model file...")
        model_path = "yolov8n.pt"

        if os.path.exists(model_path):
            file_size = os.path.getsize(model_path) / (1024 ** 2)  # bytes → MB
            print(f"  ✓ {model_path} found locally ({file_size:.1f} MB)")
        else:
            print(f"  ℹ {model_path} not found — Ultralytics will auto-download it (~6 MB)")

        # ── STEP 2: Load the YOLOv8n model with Ultralytics ──────────────────
        # YOLO('yolov8n.pt') will:
        #   - Download yolov8n.pt automatically if not present (~6 MB)
        #   - Load the PyTorch model into memory
        #   - Prepare it for inference
        print("\n[STEP 2] Loading YOLOv8n model via Ultralytics YOLO()...")
        model = YOLO(model_path)

        if model is None:
            raise ValueError("YOLO() returned None — model failed to load")

        print("  ✓ YOLOv8n model loaded successfully")

        # ── STEP 3: Extract the class names from the model ────────────────────
        # model.names is a dict: {0: 'person', 1: 'bicycle', ..., 79: 'toothbrush'}
        # We convert it to a list sorted by index for easy lookup by class_id.
        print("\n[STEP 3] Reading class names from model...")
        classes = [model.names[i] for i in range(len(model.names))]

        if not classes:
            raise ValueError("No class names found in model.names")

        print(f"  ✓ Loaded {len(classes)} classes from model")  # Should be 80
        print(f"  ✓ First 5 classes: {classes[:5]}")

        # ── STEP 4: Run a warm-up inference (optional but improves first-request speed)
        # YOLOv8 with PyTorch has a JIT compile step on the very first inference.
        # Running a dummy forward pass here moves this delay to startup, not first user request.
        print("\n[STEP 4] Warming up YOLOv8n model (first inference is always slow)...")
        try:
            import numpy as np
            dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)  # Black 640x640 image
            _ = model.predict(dummy_img, conf=0.25, verbose=False)  # Run silent warm-up pass
        except Exception as warmup_error:
            print(f"  ⚠ Warm-up skipped due to: {warmup_error}")
        print("  ✓ Model warm-up complete")

        print("\n" + "=" * 50)
        print("✓ SUCCESS: YOLOv8n model loaded successfully!")
        print(f"  - Classes : {len(classes)}")
        print(f"  - Model   : YOLOv8n (PyTorch via Ultralytics)")
        print("=" * 50 + "\n")

    # ── Error handlers ────────────────────────────────────────────────────────
    except FileNotFoundError as e:
        print(f"\n✗ FILE ERROR: {e}")
        print("  → Ensure yolov8n.pt exists or internet is available for auto-download")

    except ValueError as e:
        print(f"\n✗ VALUE ERROR: {e}")
        traceback.print_exc()

    except Exception as e:
        print(f"\n✗ UNEXPECTED ERROR loading YOLOv8n: {e}")
        traceback.print_exc()

    return model, classes  # Return even if partially loaded


# =============================================================================
# FLASK BEFORE-REQUEST HOOK
# This function runs automatically before every HTTP request.
# It loads YOLOv5s only ONCE and stores it in Flask's application context
# (current_app) so all routes can reuse it without reloading.
# =============================================================================
@app.before_request
def initialize():
    """Load YOLOv8n model once and store in Flask app context."""
    with app.app_context():
        if not hasattr(current_app, 'yolo_loaded'):
            # First request: load the model and attach it to the app context
            model, classes = load_yolov8()
            current_app.model   = model    # Ultralytics YOLO model object
            current_app.classes = classes  # List of 80 class name strings
            current_app.yolo_loaded = True # Flag to prevent reloading
            print("YOLOv8n model stored in current_app.")
        # Subsequent requests: model already in memory — nothing to do


# =============================================================================
# BLUEPRINT REGISTRATION
# Each Blueprint groups related routes into a separate file (module).
# This keeps the codebase clean and organised.
#
#   main_bp   → Routes: /, /result, /result2  (page navigation)
#   image_bp  → Route:  /upload_image         (image detection)
#   video_bp  → Route:  /upload_video         (video detection)
#   webcam_bp → Routes: /webcam, /process_frame_webcam  (live detection)
# =============================================================================
app.register_blueprint(main_bp)
app.register_blueprint(image_bp)
app.register_blueprint(video_bp)
app.register_blueprint(webcam_bp)


# =============================================================================
# APPLICATION ENTRY POINT
# debug=True enables the Flask debugger and auto-reloads the server
# when code changes are saved during development.
# =============================================================================
if __name__ == '__main__':
    # threaded=True  → Flask handles multiple requests simultaneously.
    #   Without this, a slow YOLO detection request blocks the video feed.
    # debug=True     → Auto-reloads server on code changes (development only).
    app.run(debug=True, threaded=True)