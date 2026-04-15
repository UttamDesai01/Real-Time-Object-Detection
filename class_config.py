# =============================================================================
# FILE     : modules/class_config.py
# PURPOSE  : Per-class configuration for ALL 80 COCO object classes.
#            Used by image_detection.py, video_detection.py, webcam_detection.py
#
# MODEL    : YOLOv8n (Ultralytics)
#
# HOW TO EDIT — SIMPLE GUIDE:
#   Each class (object type) has its OWN block below with 7 settings.
#   Find the class you want to change and edit its values.
#   Restart Flask server after saving to apply changes.
#
# ┌──────────────┬──────────────────────────────────────────────────────────────┐
# │  SETTING     │  WHAT IT DOES                                                │
# ├──────────────┼──────────────────────────────────────────────────────────────┤
# │  enabled     │  True  = detect this object                                  │
# │              │  False = completely ignore this object                        │
# ├──────────────┼──────────────────────────────────────────────────────────────┤
# │  min_w       │  Minimum box WIDTH in pixels.                                 │
# │              │  Boxes narrower than this are IGNORED (removes tiny noise).   │
# ├──────────────┼──────────────────────────────────────────────────────────────┤
# │  min_h       │  Minimum box HEIGHT in pixels.                                │
# │              │  Boxes shorter than this are IGNORED.                         │
# ├──────────────┼──────────────────────────────────────────────────────────────┤
# │  max_w       │  Maximum box WIDTH in pixels.                                 │
# │              │  Boxes wider than this are IGNORED (removes wrong detections).│
# ├──────────────┼──────────────────────────────────────────────────────────────┤
# │  max_h       │  Maximum box HEIGHT in pixels.                                │
# │              │  Boxes taller than this are IGNORED.                          │
# ├──────────────┼──────────────────────────────────────────────────────────────┤
# │  scale       │  Scales the box size around its centre.                       │
# │              │  1.0 = original size (no change)                              │
# │              │  1.2 = make box 20% BIGGER                                    │
# │              │  0.8 = make box 20% SMALLER                                   │
# ├──────────────┼──────────────────────────────────────────────────────────────┤
# │  color_bgr   │  Box color in BGR format: (Blue, Green, Red)                  │
# │              │  (0, 255, 0)   = Green                                        │
# │              │  (0, 0, 255)   = Red                                          │
# │              │  (255, 0, 0)   = Blue                                         │
# │              │  (0, 255, 255) = Yellow                                       │
# │              │  (0, 165, 255) = Orange                                       │
# │              │  (255, 0, 255) = Magenta                                      │
# └──────────────┴──────────────────────────────────────────────────────────────┘
#
# NOTE: YOLOv8n uses updated COCO class names vs YOLOv3:
#   "airplane"    (not "aeroplane")    "motorcycle"  (not "motorbike")
#   "couch"       (not "sofa")         "potted plant"(not "pottedplant")
#   "dining table"(not "diningtable")  "tv"          (not "tvmonitor")
# =============================================================================


CLASS_CONFIG = {

    # =========================================================================
    # PEOPLE
    # =========================================================================
    "person": {
        "enabled"  : True,         # Detect people
        "min_w"    : 20,           # Ignore boxes narrower than 20px
        "min_h"    : 30,           # Ignore boxes shorter than 30px
        "max_w"    : 2000,         # Ignore boxes wider than 2000px
        "max_h"    : 2000,         # Ignore boxes taller than 2000px
        "scale"    : 1.0,          # Normal box size
        "color_bgr": (0, 255, 0),  # GREEN
    },

    # =========================================================================
    # VEHICLES
    # =========================================================================
    "bicycle": {
        "enabled"  : True,
        "min_w"    : 30,
        "min_h"    : 20,
        "max_w"    : 2000,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (0, 200, 255),  # YELLOW-GREEN
    },

    "car": {
        "enabled"  : True,
        "min_w"    : 40,
        "min_h"    : 25,
        "max_w"    : 2000,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (0, 165, 255),  # ORANGE
    },

    "motorcycle": {
        "enabled"  : True,
        "min_w"    : 30,
        "min_h"    : 20,
        "max_w"    : 2000,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (0, 200, 200),  # YELLOW
    },

    "airplane": {
        "enabled"  : True,
        "min_w"    : 40,
        "min_h"    : 20,
        "max_w"    : 2000,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (255, 200, 0),  # CYAN-BLUE
    },

    "bus": {
        "enabled"  : True,
        "min_w"    : 50,
        "min_h"    : 30,
        "max_w"    : 2000,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (0, 100, 255),  # ORANGE-RED
    },

    "train": {
        "enabled"  : True,
        "min_w"    : 50,
        "min_h"    : 30,
        "max_w"    : 2000,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (128, 0, 255),  # PURPLE
    },

    "truck": {
        "enabled"  : True,
        "min_w"    : 50,
        "min_h"    : 30,
        "max_w"    : 2000,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (0, 50, 200),   # RED-ORANGE
    },

    "boat": {
        "enabled"  : True,
        "min_w"    : 30,
        "min_h"    : 20,
        "max_w"    : 2000,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (255, 255, 0),  # CYAN
    },

    # =========================================================================
    # STREET OBJECTS
    # =========================================================================
    "traffic light": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 20,
        "max_w"    : 300,
        "max_h"    : 600,
        "scale"    : 1.0,
        "color_bgr": (0, 255, 255),  # YELLOW
    },

    "fire hydrant": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 15,
        "max_w"    : 300,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (0, 0, 255),    # RED
    },

    "stop sign": {
        "enabled"  : True,
        "min_w"    : 15,
        "min_h"    : 15,
        "max_w"    : 400,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (0, 0, 200),    # RED
    },

    "parking meter": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 15,
        "max_w"    : 200,
        "max_h"    : 500,
        "scale"    : 1.0,
        "color_bgr": (128, 128, 128),  # GREY
    },

    "bench": {
        "enabled"  : True,
        "min_w"    : 30,
        "min_h"    : 15,
        "max_w"    : 800,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (180, 130, 70),   # BROWN
    },

    # =========================================================================
    # ANIMALS
    # =========================================================================
    "bird": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 10,
        "max_w"    : 600,
        "max_h"    : 600,
        "scale"    : 1.1,            # Slightly bigger box for small birds
        "color_bgr": (255, 128, 0),  # SKY-BLUE
    },

    "cat": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 20,
        "max_w"    : 600,
        "max_h"    : 600,
        "scale"    : 1.0,
        "color_bgr": (200, 100, 255),  # PINK
    },

    "dog": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 20,
        "max_w"    : 700,
        "max_h"    : 700,
        "scale"    : 1.0,
        "color_bgr": (100, 200, 255),  # LIGHT ORANGE
    },

    "horse": {
        "enabled"  : True,
        "min_w"    : 40,
        "min_h"    : 40,
        "max_w"    : 1500,
        "max_h"    : 1500,
        "scale"    : 1.0,
        "color_bgr": (160, 100, 50),   # DARK BROWN
    },

    "sheep": {
        "enabled"  : True,
        "min_w"    : 25,
        "min_h"    : 25,
        "max_w"    : 800,
        "max_h"    : 800,
        "scale"    : 1.0,
        "color_bgr": (220, 220, 220),  # LIGHT GREY
    },

    "cow": {
        "enabled"  : True,
        "min_w"    : 40,
        "min_h"    : 40,
        "max_w"    : 1500,
        "max_h"    : 1500,
        "scale"    : 1.0,
        "color_bgr": (80, 80, 80),     # DARK GREY
    },

    "elephant": {
        "enabled"  : True,
        "min_w"    : 60,
        "min_h"    : 60,
        "max_w"    : 2000,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (100, 100, 100),  # GREY
    },

    "bear": {
        "enabled"  : True,
        "min_w"    : 40,
        "min_h"    : 40,
        "max_w"    : 1500,
        "max_h"    : 1500,
        "scale"    : 1.0,
        "color_bgr": (50, 80, 120),    # DARK BROWN
    },

    "zebra": {
        "enabled"  : True,
        "min_w"    : 40,
        "min_h"    : 40,
        "max_w"    : 1500,
        "max_h"    : 1500,
        "scale"    : 1.0,
        "color_bgr": (30, 30, 30),     # BLACK
    },

    "giraffe": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 60,
        "max_w"    : 800,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (0, 160, 220),    # ORANGE-TAN
    },

    # =========================================================================
    # ACCESSORIES / PERSONAL ITEMS
    # =========================================================================
    "backpack": {
        "enabled"  : True,
        "min_w"    : 15,
        "min_h"    : 20,
        "max_w"    : 500,
        "max_h"    : 600,
        "scale"    : 1.0,
        "color_bgr": (200, 0, 200),    # MAGENTA
    },

    "umbrella": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 10,
        "max_w"    : 600,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (0, 128, 255),    # BLUE
    },

    "handbag": {
        "enabled"  : True,
        "min_w"    : 15,
        "min_h"    : 15,
        "max_w"    : 400,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (180, 50, 180),   # PURPLE
    },

    "tie": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 20,
        "max_w"    : 150,
        "max_h"    : 500,
        "scale"    : 1.0,
        "color_bgr": (30, 30, 180),    # DARK BLUE
    },

    "suitcase": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 25,
        "max_w"    : 700,
        "max_h"    : 800,
        "scale"    : 1.0,
        "color_bgr": (60, 120, 180),   # STEEL BLUE
    },

    # =========================================================================
    # SPORTS EQUIPMENT
    # =========================================================================
    "frisbee": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 10,
        "max_w"    : 400,
        "max_h"    : 400,
        "scale"    : 1.1,
        "color_bgr": (0, 255, 200),    # MINT GREEN
    },

    "skis": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 40,
        "max_w"    : 300,
        "max_h"    : 1000,
        "scale"    : 1.0,
        "color_bgr": (200, 230, 255),  # LIGHT BLUE
    },

    "snowboard": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 30,
        "max_w"    : 300,
        "max_h"    : 800,
        "scale"    : 1.0,
        "color_bgr": (220, 220, 255),  # LAVENDER
    },

    "sports ball": {
        "enabled"  : True,
        "min_w"    : 8,
        "min_h"    : 8,
        "max_w"    : 500,
        "max_h"    : 500,
        "scale"    : 1.2,            # Bigger box so ball is fully inside
        "color_bgr": (0, 200, 255),  # YELLOW-ORANGE
    },

    "kite": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 10,
        "max_w"    : 600,
        "max_h"    : 600,
        "scale"    : 1.0,
        "color_bgr": (255, 200, 100),  # LIGHT BLUE
    },

    "baseball bat": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 20,
        "max_w"    : 200,
        "max_h"    : 800,
        "scale"    : 1.0,
        "color_bgr": (180, 100, 50),   # BROWN
    },

    "baseball glove": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 10,
        "max_w"    : 300,
        "max_h"    : 300,
        "scale"    : 1.0,
        "color_bgr": (100, 180, 220),  # LIGHT BLUE
    },

    "skateboard": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 5,
        "max_w"    : 600,
        "max_h"    : 200,
        "scale"    : 1.0,
        "color_bgr": (80, 80, 200),    # BLUE-PURPLE
    },

    "surfboard": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 30,
        "max_w"    : 400,
        "max_h"    : 1000,
        "scale"    : 1.0,
        "color_bgr": (200, 240, 255),  # PALE BLUE
    },

    "tennis racket": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 15,
        "max_w"    : 400,
        "max_h"    : 600,
        "scale"    : 1.0,
        "color_bgr": (0, 220, 100),    # GREEN
    },

    # =========================================================================
    # KITCHEN & FOOD
    # =========================================================================
    "bottle": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 15,
        "max_w"    : 300,
        "max_h"    : 700,
        "scale"    : 1.0,
        "color_bgr": (100, 200, 255),  # LIGHT BLUE
    },

    "wine glass": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 15,
        "max_w"    : 200,
        "max_h"    : 500,
        "scale"    : 1.0,
        "color_bgr": (180, 220, 255),  # PALE BLUE
    },

    "cup": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 5,
        "max_w"    : 300,
        "max_h"    : 300,
        "scale"    : 1.0,
        "color_bgr": (80, 200, 255),   # LIGHT BLUE
    },

    "fork": {
        "enabled"  : True,
        "min_w"    : 3,
        "min_h"    : 10,
        "max_w"    : 150,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (200, 200, 200),  # LIGHT GREY
    },

    "knife": {
        "enabled"  : True,
        "min_w"    : 3,
        "min_h"    : 10,
        "max_w"    : 150,
        "max_h"    : 500,
        "scale"    : 1.0,
        "color_bgr": (180, 180, 180),  # GREY
    },

    "spoon": {
        "enabled"  : True,
        "min_w"    : 3,
        "min_h"    : 10,
        "max_w"    : 150,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (160, 160, 160),  # GREY
    },

    "bowl": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 5,
        "max_w"    : 500,
        "max_h"    : 300,
        "scale"    : 1.0,
        "color_bgr": (200, 220, 180),  # PALE GREEN
    },

    "banana": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 5,
        "max_w"    : 400,
        "max_h"    : 300,
        "scale"    : 1.0,
        "color_bgr": (0, 230, 230),    # YELLOW
    },

    "apple": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 5,
        "max_w"    : 300,
        "max_h"    : 300,
        "scale"    : 1.0,
        "color_bgr": (0, 50, 220),     # RED
    },

    "sandwich": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 5,
        "max_w"    : 500,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (60, 180, 255),   # LIGHT ORANGE
    },

    "orange": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 5,
        "max_w"    : 300,
        "max_h"    : 300,
        "scale"    : 1.0,
        "color_bgr": (0, 140, 255),    # ORANGE
    },

    "broccoli": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 10,
        "max_w"    : 400,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (0, 200, 50),     # DARK GREEN
    },

    "carrot": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 10,
        "max_w"    : 200,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (0, 130, 255),    # ORANGE
    },

    "hot dog": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 5,
        "max_w"    : 400,
        "max_h"    : 200,
        "scale"    : 1.0,
        "color_bgr": (50, 100, 220),   # RED-ORANGE
    },

    "pizza": {
        "enabled"  : True,
        "min_w"    : 15,
        "min_h"    : 15,
        "max_w"    : 700,
        "max_h"    : 700,
        "scale"    : 1.0,
        "color_bgr": (20, 100, 255),   # ORANGE-RED
    },

    "donut": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 10,
        "max_w"    : 400,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (100, 150, 255),  # SALMON
    },

    "cake": {
        "enabled"  : True,
        "min_w"    : 15,
        "min_h"    : 15,
        "max_w"    : 600,
        "max_h"    : 600,
        "scale"    : 1.0,
        "color_bgr": (180, 180, 255),  # LAVENDER
    },

    # =========================================================================
    # FURNITURE
    # =========================================================================
    "chair": {
        "enabled"  : True,
        "min_w"    : 15,
        "min_h"    : 15,
        "max_w"    : 800,
        "max_h"    : 800,
        "scale"    : 1.0,
        "color_bgr": (255, 165, 0),    # ORANGE
    },

    "couch": {
        "enabled"  : True,            # YOLOv8 name: "couch" (not "sofa")
        "min_w"    : 40,
        "min_h"    : 20,
        "max_w"    : 2000,
        "max_h"    : 1000,
        "scale"    : 1.0,
        "color_bgr": (200, 100, 150),  # PINK-PURPLE
    },

    "potted plant": {
        "enabled"  : True,            # YOLOv8 name: "potted plant" (not "pottedplant")
        "min_w"    : 10,
        "min_h"    : 15,
        "max_w"    : 600,
        "max_h"    : 800,
        "scale"    : 1.0,
        "color_bgr": (0, 180, 60),     # DARK GREEN
    },

    "bed": {
        "enabled"  : True,
        "min_w"    : 50,
        "min_h"    : 30,
        "max_w"    : 2000,
        "max_h"    : 1500,
        "scale"    : 1.0,
        "color_bgr": (200, 150, 200),  # SOFT PURPLE
    },

    "dining table": {
        "enabled"  : True,            # YOLOv8 name: "dining table" (not "diningtable")
        "min_w"    : 40,
        "min_h"    : 20,
        "max_w"    : 2000,
        "max_h"    : 1500,
        "scale"    : 1.0,
        "color_bgr": (130, 100, 60),   # BROWN
    },

    "toilet": {
        "enabled"  : True,
        "min_w"    : 15,
        "min_h"    : 15,
        "max_w"    : 600,
        "max_h"    : 800,
        "scale"    : 1.0,
        "color_bgr": (220, 220, 255),  # PALE BLUE
    },

    # =========================================================================
    # ELECTRONICS
    # =========================================================================
    "tv": {
        "enabled"  : True,            # YOLOv8 name: "tv" (not "tvmonitor")
        "min_w"    : 20,
        "min_h"    : 15,
        "max_w"    : 1500,
        "max_h"    : 1000,
        "scale"    : 1.0,
        "color_bgr": (50, 50, 200),    # DARK BLUE
    },

    "laptop": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 10,
        "max_w"    : 800,
        "max_h"    : 600,
        "scale"    : 1.0,
        "color_bgr": (255, 0, 128),    # HOT PINK
    },

    "mouse": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 5,
        "max_w"    : 200,
        "max_h"    : 200,
        "scale"    : 1.1,            # Slightly bigger to fully cover mouse
        "color_bgr": (200, 200, 0),  # CYAN
    },

    "remote": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 10,
        "max_w"    : 200,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (100, 100, 200),  # BLUE-PURPLE
    },

    "keyboard": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 5,
        "max_w"    : 800,
        "max_h"    : 300,
        "scale"    : 1.0,
        "color_bgr": (80, 150, 220),   # STEEL BLUE
    },

    "cell phone": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 10,
        "max_w"    : 400,
        "max_h"    : 700,
        "scale"    : 1.1,            # Slightly bigger for small phones
        "color_bgr": (0, 255, 255),  # BRIGHT YELLOW — HIGH VISIBILITY
    },

    "microwave": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 10,
        "max_w"    : 800,
        "max_h"    : 500,
        "scale"    : 1.0,
        "color_bgr": (180, 200, 220),  # PALE BLUE-GREY
    },

    "oven": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 20,
        "max_w"    : 800,
        "max_h"    : 800,
        "scale"    : 1.0,
        "color_bgr": (150, 180, 200),  # GREY-BLUE
    },

    "toaster": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 10,
        "max_w"    : 400,
        "max_h"    : 300,
        "scale"    : 1.0,
        "color_bgr": (180, 180, 200),  # LIGHT GREY
    },

    "sink": {
        "enabled"  : True,
        "min_w"    : 15,
        "min_h"    : 10,
        "max_w"    : 800,
        "max_h"    : 600,
        "scale"    : 1.0,
        "color_bgr": (150, 220, 240),  # PALE CYAN
    },

    "refrigerator": {
        "enabled"  : True,
        "min_w"    : 20,
        "min_h"    : 40,
        "max_w"    : 800,
        "max_h"    : 2000,
        "scale"    : 1.0,
        "color_bgr": (200, 230, 250),  # VERY PALE BLUE
    },

    # =========================================================================
    # HOME OBJECTS
    # =========================================================================
    "book": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 5,
        "max_w"    : 500,
        "max_h"    : 700,
        "scale"    : 1.0,
        "color_bgr": (100, 180, 100),  # MID GREEN
    },

    "clock": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 5,
        "max_w"    : 600,
        "max_h"    : 600,
        "scale"    : 1.0,
        "color_bgr": (50, 150, 250),   # BLUE
    },

    "vase": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 10,
        "max_w"    : 400,
        "max_h"    : 700,
        "scale"    : 1.0,
        "color_bgr": (100, 250, 200),  # MINT
    },

    "scissors": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 10,
        "max_w"    : 300,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (50, 50, 180),    # DARK BLUE
    },

    "teddy bear": {
        "enabled"  : True,
        "min_w"    : 10,
        "min_h"    : 10,
        "max_w"    : 600,
        "max_h"    : 700,
        "scale"    : 1.1,
        "color_bgr": (100, 150, 220),  # STEEL BLUE
    },

    "hair drier": {
        "enabled"  : True,
        "min_w"    : 5,
        "min_h"    : 5,
        "max_w"    : 400,
        "max_h"    : 500,
        "scale"    : 1.0,
        "color_bgr": (220, 200, 100),  # GOLD
    },

    "toothbrush": {
        "enabled"  : True,
        "min_w"    : 3,
        "min_h"    : 10,
        "max_w"    : 200,
        "max_h"    : 400,
        "scale"    : 1.0,
        "color_bgr": (100, 220, 180),  # MINT GREEN
    },
}


# =============================================================================
# DEFAULT CONFIG — Fallback if a class name is not found in CLASS_CONFIG above.
# =============================================================================
DEFAULT_CONFIG = {
    "enabled"  : True,
    "min_w"    : 5,
    "min_h"    : 5,
    "max_w"    : 2000,
    "max_h"    : 2000,
    "scale"    : 1.0,
    "color_bgr": (0, 255, 0),   # Default: bright green
}


# =============================================================================
# LABEL ALIASES — Rename any YOLO class to your own custom display name.
#
# ┌──────────────────────────────────────────────────────────────────────────┐
# │ WHY THIS IS NEEDED:                                                      │
# │ The YOLOv8n model outputs class names from its COCO training data.       │
# │ These names are FIXED inside the .pt model file and cannot be changed    │
# │ just by editing class_config.py.                                         │
# │                                                                          │
# │ LABEL_ALIASES is applied AFTER the model outputs its label, so the       │
# │ displayed name, bounding box text, and detection table all show YOUR     │
# │ custom name instead of the original COCO name.                           │
# │                                                                          │
# │ The CLASS_CONFIG key must still use the ORIGINAL model name (left side). │
# └──────────────────────────────────────────────────────────────────────────┘
#
# FORMAT:
#   "original_model_name" : "your_custom_display_name"
#
# EXAMPLES:
#   "airplane"    : "fan"           ← rename airplane → fan
#   "cell phone"  : "mobile"        ← rename cell phone → mobile
#   "sports ball" : "ball"          ← shorten sports ball → ball
#   "person"      : "human"         ← rename person → human
#
# Leave this dict empty ({}) to use all default COCO names with no changes.
# =============================================================================
LABEL_ALIASES = {
    # ── ADD YOUR CUSTOM RENAMES HERE ──────────────────────────────────────────
    # Format:  "original YOLO name" : "your display name"
    "airplane"    : "fan",          # airplane → fan (custom rename example)
    # "cell phone"  : "mobile",     # uncomment to rename cell phone → mobile
    # "person"      : "human",      # uncomment to rename person → human
    # "sports ball" : "ball",       # uncomment to rename sports ball → ball
    # "motorcycle"  : "bike",       # uncomment to rename motorcycle → bike
    # "dining table": "I-CARD",      # uncomment to rename dining table → table
    # "potted plant": "plant",      # uncomment to rename potted plant → plant
    # ─────────────────────────────────────────────────────────────────────────
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_display_label(model_label: str) -> str:
    """
    Converts a raw model class name into your custom display name.
    If no alias is defined for this label, returns the original name.

    This is the CORRECT way to rename a detected object —
    do NOT rename the key in CLASS_CONFIG, because:
      - CLASS_CONFIG keys must match the raw model output names
      - LABEL_ALIASES translates the name AFTER model output

    Usage:
        raw_label     = classes[class_id]          # e.g. "airplane"
        display_label = get_display_label(raw_label) # e.g. "fan"
    """
    return LABEL_ALIASES.get(model_label, model_label)


def get_class_config(model_label: str) -> dict:
    """
    Returns the config dict for a given class label.
    Uses the ORIGINAL model label (not the alias) for CLASS_CONFIG lookup,
    because CLASS_CONFIG keys must match model output names.
    Falls back to DEFAULT_CONFIG if not found.

    Usage:
        cfg   = get_class_config("airplane")    # looks up "airplane" in CLASS_CONFIG
        color = cfg["color_bgr"]
    """
    return CLASS_CONFIG.get(model_label, DEFAULT_CONFIG)


def apply_box_filter(model_label: str, x: int, y: int, w: int, h: int):
    """
    Checks if a detected box should be accepted based on class_config settings.
    Applies scale factor to box dimensions if scale != 1.0.
    Uses original model label for filter lookup (not alias).

    Returns:
        (accept, x, y, w, h)
            accept = False -> skip this detection entirely
            accept = True  -> draw this detection with returned (x, y, w, h)
    """
    cfg = get_class_config(model_label)

    # Check enabled / disabled
    if not cfg["enabled"]:
        return False, x, y, w, h

    # Check minimum size filter (remove tiny noise boxes)
    if w < cfg["min_w"] or h < cfg["min_h"]:
        return False, x, y, w, h

    # Check maximum size filter (remove impossibly large boxes)
    if w > cfg["max_w"] or h > cfg["max_h"]:
        return False, x, y, w, h

    # Apply scale factor (expand/shrink box around its centre)
    scale = cfg["scale"]
    if scale != 1.0:
        cx = x + w // 2
        cy = y + h // 2
        w  = int(w * scale)
        h  = int(h * scale)
        x  = cx - w // 2
        y  = cy - h // 2
        x  = max(0, x)
        y  = max(0, y)

    return True, x, y, w, h
