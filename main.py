# =============================================================================
# FILE     : modules/main.py
# PURPOSE  : Defines the main page routes for the Flask web application.
#
# ROUTES DEFINED:
#   GET  /           → Renders the home page (index.html)
#   GET  /index.html → Redirects to / (handles common URL typos)
#   GET  /result     → Renders the image/video detection result page
#   GET  /result2    → Renders the video-specific result page
#
# KEY CONCEPT — Flask Blueprint:
#   A Blueprint is a way to organise related routes into separate files.
#   This keeps the project modular and easy to maintain.
#   All routes here use url_prefix='/' meaning they are at the root level.
#
# NOTE: This file is UNCHANGED from YOLOv3 version. The main.py only handles
#       page navigation (HTML rendering) and does NOT interact with the YOLO
#       model directly, so no changes are needed for the YOLOv5s upgrade.
# =============================================================================

# Flask imports:
#   Blueprint       — Groups related routes into a module
#   render_template — Finds and renders HTML files from the 'templates/' folder
#   redirect        — Sends the user's browser to a different URL
#   url_for         — Generates a URL from a route function name (avoids hardcoding)
from flask import Blueprint, render_template, redirect, url_for

# Create the Blueprint object — 'main' is its registered name inside Flask
main_bp = Blueprint('main', __name__, url_prefix='/')


# =============================================================================
# ROUTE: Home Page  →  GET /
# Returns the main landing page where users choose detection mode.
# =============================================================================
@main_bp.route('/')
def index():
    """Render the home page with Image, Video, and Webcam detection cards."""
    return render_template('index.html')


# =============================================================================
# ROUTE: URL Redirect  →  GET /index.html
# Some users may type /index.html in the browser address bar.
# This route catches that and redirects to the correct / route.
# =============================================================================
@main_bp.route('/index.html')
def index_redirect():
    """Redirect /index.html → / so users don't see a 404 page."""
    return redirect(url_for('main.index'))


# =============================================================================
# ROUTE: Detection Results (Image)  →  GET /result
# This page is rendered after an image is uploaded and processed.
# Normally reached via POST redirect from /upload_image.
# The GET version shows an empty state with a "Go Back" button.
# =============================================================================
@main_bp.route('/result')
def result():
    """Render the detection result page (image or video output)."""
    return render_template('result.html')


# =============================================================================
# ROUTE: Detection Results (Video)  →  GET /result2
# Dedicated result page for video detection output.
# Reached via POST redirect from /upload_video.
# =============================================================================
@main_bp.route('/result2')
def result2():
    """Render the video detection result page."""
    return render_template('result2.html')
