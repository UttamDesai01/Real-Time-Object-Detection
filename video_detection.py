# =============================================================================
# FILE     : modules/video_detection.py
# PURPOSE  : Handles video upload and YOLOv5s object detection for video files.
#
# ROUTE:
#   POST /upload_video — Receives an uploaded video file, runs YOLOv5s detection
#                        on each frame, saves annotated video, returns result.html.
#
# YOLOv5s DETECTION PIPELINE PER FRAME:
#   1. cap.read() — Read each frame from OpenCV VideoCapture
#   2. model(frame) — Ultralytics handles preprocessing + NMS automatically
#   3. results[0].boxes — Direct access to all detections (no manual parsing)
#   4. Draw boxes using xyxy coordinates from results
#   5. out.write(frame) — Save annotated frame to output video
#
# KEY DIFFERENCE FROM YOLOv3:
#   YOLOv3: blob → forward() → manual parse → manual NMS → draw
#   YOLOv5s: model(frame) → results[0].boxes → draw (3 lines instead of 30!)
#
# PERFORMANCE NOTE:
#   YOLOv5s is significantly faster than YOLOv3 for video processing:
#   - Smaller model (~14 MB vs ~236 MB)
#   - Optimized PyTorch implementation
#   - Built-in NMS (no extra overhead)
#   Every 3rd frame is processed (SKIP=3) to further speed up video processing.
# =============================================================================

from flask import Blueprint, render_template, request, current_app
from werkzeug.utils import secure_filename
import base64
import os
import cv2
import numpy as np
import traceback

# Local — per-class configuration (colours, size filters, scale)
from modules.class_config import get_class_config, apply_box_filter, get_display_label

video_bp = Blueprint('video_detection', __name__, url_prefix='/')


# =============================================================================
# FUNCTION : perform_video_detection(video_path)
# PURPOSE  : Core YOLOv5s detection logic for a video file.
#
# PARAMETERS:
#   video_path (str) — Path to the uploaded video file
#
# RETURNS:
#   video_bytes       (bytes) — Bytes of the annotated output video
#   detection_details (str)   — Text summary of all detections per frame
# =============================================================================
def perform_video_detection(video_path):
    """
    Detect objects in a video using YOLOv5s.
    Returns: (video_bytes, detection_details)
    """
    try:
        # ── Validate inputs ───────────────────────────────────────────────────
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        # ── Retrieve YOLOv5s model from Flask app context ─────────────────────
        # KEY CHANGE FROM YOLOv3:
        #   YOLOv3: current_app.net, current_app.output_layers (cv2.dnn)
        #   YOLOv5s: current_app.model (Ultralytics YOLO object)
        model   = current_app.model    # Ultralytics YOLO model
        classes = current_app.classes  # List of 80 class name strings

        # Validate YOLO model is loaded
        if model is None:
            raise ValueError("YOLOv5s model not loaded. Check app.py load_yolov5()")
        if not classes:
            raise ValueError("Classes not loaded. Check load_yolov5() in app.py")

        # ── Setup output file paths ────────────────────────────────────────────
        temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "temp")
        os.makedirs(temp_dir, exist_ok=True)
        
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_video_path = os.path.join(temp_dir, f"{video_name}_detected.mp4")
        output_text_path  = os.path.join(temp_dir, f"{video_name}_detection_results.txt")

        # ── Open input video ───────────────────────────────────────────────────
        print(f"Opening video: {video_path}")
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise IOError(f"Could not open video file: {video_path}")

        # ── Get video properties ───────────────────────────────────────────────
        frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps          = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video properties: {frame_width}x{frame_height} @ {fps} FPS, {total_frames} frames")

        # ── Validate video properties ──────────────────────────────────────────
        if frame_width <= 0 or frame_height <= 0 or fps <= 0:
            raise ValueError(f"Invalid video properties: {frame_width}x{frame_height} @ {fps}")

        # ── Create output video writer ─────────────────────────────────────────
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

            if not out.isOpened():
                # Try alternative codec
                print("⚠️ mp4v codec failed, trying MJPEG...")
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

                if not out.isOpened():
                    raise IOError("Could not open video writer with any codec")
        except Exception as e:
            raise IOError(f"Failed to create video writer: {e}")

        # ── Open text file for detection results ───────────────────────────────
        try:
            f = open(output_text_path, "w")
        except Exception as e:
            cap.release()
            out.release()
            raise IOError(f"Could not open output text file: {e}")

        # ── Process frames ─────────────────────────────────────────────────────
        # PERFORMANCE OPTIMIZATION: Process every Nth frame with YOLOv5s,
        # copy last known detections to skipped frames.
        # This reduces processing time significantly for long videos.
        SKIP = 3              # Process 1 out of every 3 frames (adjust as needed)
        frame_count    = 0
        skipped_frames = 0
        last_detections = []  # Cached detections from last processed frame
        all_detections  = []  # Accumulated list for table display in result.html
        det_index       = 0   # Running row number across all frames

        try:
            while cap.isOpened():
                ret, frame = cap.read()

                if not ret:
                    break

                frame_count += 1

                if frame_count % 10 == 0:
                    print(f"Processing frame {frame_count}/{total_frames}")

                try:
                    # ── FRAME SKIP LOGIC ──────────────────────────────────────
                    # Only run YOLOv8n inference on every SKIP-th frame.
                    # For skipped frames, redraw the last known boxes on the frame.
                    if frame_count % SKIP == 0:
                        # ── RUN YOLOv8n INFERENCE ────────────────────────────
                        # model(frame) does:
                        #   1. Resize frame to 640x640 (full res = best accuracy)
                        #   2. Forward pass through YOLOv8n network
                        #   3. Apply NMS automatically
                        #   4. Return Results object
                        results = model(frame, conf=0.35, iou=0.40, imgsz=640, verbose=False)

                        last_detections = []  # Reset cached detections

                        if results and len(results) > 0 and results[0].boxes is not None:
                            for box in results[0].boxes:
                                # ── Extract detection data ────────────────────
                                # box.xyxy[0] → [x1, y1, x2, y2] in pixels
                                # box.conf[0] → confidence score
                                # box.cls[0]  → class index
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                                confidence      = float(box.conf[0].cpu().numpy())
                                class_id        = int(box.cls[0].cpu().numpy())

                                # Convert xyxy → xywh
                                # Explicitly convert to Python int (not numpy int64) for JSON serialization
                                x, y = int(x1), int(y1)
                                w, h = int(x2 - x1), int(y2 - y1)

                                # Get class label from model's names list
                                raw_label = classes[class_id] if class_id < len(classes) \
                                            else f"Unknown_{class_id}"

                                # Apply alias: model name → custom display name
                                display_label = get_display_label(raw_label)

                                # Apply per-class filter + scale (uses raw_label)
                                accept, x, y, w, h = apply_box_filter(raw_label, x, y, w, h)
                                if not accept:
                                    continue

                                # Get per-class color (uses raw_label)
                                cfg   = get_class_config(raw_label)
                                color = cfg["color_bgr"]

                                # Cache this detection for skipped frames
                                last_detections.append({
                                    "label"     : display_label,
                                    "confidence": confidence,
                                    "box"       : [x, y, w, h],
                                    "color"     : color
                                })

                                # Accumulate for structured table in result.html
                                det_index += 1
                                all_detections.append({
                                    "no"        : det_index,
                                    "label"     : display_label,
                                    "confidence": f"{confidence * 100:.1f}%",
                                    "x"         : x,
                                    "y"         : y,
                                    "w"         : w,
                                    "h"         : h,
                                })

                                # Write detection to text file (backup log)
                                f.write(f"Frame {frame_count}: Class: {label}, "
                                       f"Confidence: {confidence:.2f}, "
                                       f"Box: [{x}, {y}, {w}, {h}]\n")

                    # ── DRAW ALL DETECTIONS (from current or cached inference) ─
                    # Whether we ran inference this frame or not, draw the boxes
                    for det in last_detections:
                        x, y, w, h = det["box"]
                        label      = det["label"]
                        confidence = det["confidence"]
                        color      = det["color"]

                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(
                            frame,
                            f"{label}: {int(confidence * 100)}%",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
                        )

                    # Write annotated frame to output video
                    out.write(frame)

                except Exception as e:
                    print(f"⚠️ Error processing frame {frame_count}: {e}")
                    skipped_frames += 1
                    out.write(frame)  # Write unprocessed frame instead of dropping
                    continue

        finally:
            cap.release()
            out.release()
            f.close()

        print(f"✓ Video processing complete: {frame_count} frames, {skipped_frames} skipped")

        # ── Read output video as bytes ─────────────────────────────────────────
        try:
            with open(output_video_path, 'rb') as video_file:
                video_bytes = video_file.read()
            os.remove(output_video_path)
        except FileNotFoundError:
            print("⚠️ Output video file not found")
            video_bytes = None
        except Exception as e:
            print(f"⚠️ Error reading video file: {e}")
            video_bytes = None

        # ── Read detection results text (backup log) ────────────────────────────
        try:
            os.remove(output_text_path)
        except Exception:
            pass

        # Return video bytes + structured detection list (for table in result.html)
        return video_bytes, all_detections

    except FileNotFoundError as e:
        print(f"❌ File Error: {e}")
        raise
    except IOError as e:
        print(f"❌ IO Error: {e}")
        raise
    except Exception as e:
        print(f"❌ Unexpected error in video detection: {e}")
        traceback.print_exc()
        raise


@video_bp.route('/upload_video', methods=['POST'])
def upload_video():
    """Handle video upload, run YOLOv8n detection, and return the result page."""
    try:
        # ── Validate request ───────────────────────────────────────────────────
        if 'video' not in request.files:
            return "❌ Error: No video part in the request.", 400

        file = request.files['video']

        if file.filename == '':
            return "❌ Error: No video selected.", 400

        if not file:
            return "❌ Error: Invalid file.", 400

        # ── Create temp directory if needed ────────────────────────────────────
        temp_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "temp"))
        os.makedirs(temp_dir, exist_ok=True)

        # ── Save uploaded file ─────────────────────────────────────────────────
        # secure_filename() removes invalid characters for Windows/Linux filesystems
        sanitized_filename = secure_filename(file.filename)
        if not sanitized_filename:
            return "❌ Error: Invalid filename after sanitization.", 400
        
        video_path = os.path.normpath(os.path.join(temp_dir, sanitized_filename))
        print(f"Attempting to save video to: {video_path}")
        file.save(video_path)
        print(f"Video saved to: {video_path}")

        # ── Perform YOLOv5s detection ──────────────────────────────────────────
        video_bytes, detection_details = perform_video_detection(video_path)

        # ── Cleanup original upload ────────────────────────────────────────────
        if os.path.exists(video_path):
            os.remove(video_path)

        # ── Return results ─────────────────────────────────────────────────────
        if video_bytes and detection_details is not None:
            return render_template(
                'result.html',
                video_bytes=base64.b64encode(video_bytes).decode('utf-8'),
                detection_details=detection_details,
                input_type='video',
                original_filename=sanitized_filename
            )
        else:
            return "❌ Error: Could not process video.", 400

    except Exception as e:
        print(f"❌ Error in upload_video: {e}")
        traceback.print_exc()
        return f"❌ Error processing video: {str(e)}", 400