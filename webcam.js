// =============================================================================
// FILE     : static/webcam.js
// PURPOSE  : Controls the Live Webcam Object Detection page.
//
// HOW IT WORKS (Overview):
//   1. User clicks "Start Webcam" → browser requests camera access.
//   2. The camera feed is shown directly in the <video> element (smooth, no lag).
//   3. Every 1.5 seconds, a frame is captured from the video, compressed to JPEG,
//      and sent to the Flask server (/process_frame_webcam) via HTTP POST.
//   4. The Flask server runs YOLO detection on the frame and returns bounding
//      box coordinates + class labels as JSON.
//   5. JavaScript draws the bounding boxes on a transparent <canvas> that
//      overlays the video element — the video stays smooth while boxes update.
//   6. Optionally, the user can record: a composite canvas (video + boxes)
//      is captured and downloaded as a .webm video file.
//
// KEY CONCEPTS USED:
//   - getUserMedia API    : Accesses the device camera via the browser
//   - MediaDevices API    : Enumerates available cameras to pick the right one
//   - Canvas API          : Draws detection bounding boxes as a transparent overlay
//   - Fetch API           : Sends JPEG frame data to Flask server asynchronously
//   - MediaRecorder API   : Records composite video (camera + boxes) to a file
//   - localStorage        : Remembers dark/light theme preference
//   - setInterval         : Runs detection loop every 1500ms
//   - async / await       : Handles asynchronous camera and fetch operations
// =============================================================================

document.addEventListener('DOMContentLoaded', function () {

    // ── DOM Element References ────────────────────────────────────────────────
    const videoElement     = document.getElementById('videoElement');    // <video> shows live camera feed
    const canvasElement    = document.getElementById('canvasElement');   // <canvas> transparent box overlay
    const ctx              = canvasElement.getContext('2d');             // 2D drawing context for canvas
    const startButton      = document.getElementById('startButton');
    const stopButton       = document.getElementById('stopButton');
    const recordButton     = document.getElementById('recordButton');
    const stopRecordButton = document.getElementById('stopRecordButton');
    const outputDiv        = document.getElementById('output');          // Status message area
    const detectionList    = document.getElementById('detection-list'); // Live detection labels below video
    const themeToggle      = document.getElementById('theme-toggle');

    // ── State Variables ───────────────────────────────────────────────────────
    let stream        = null;   // MediaStream from the camera
    let mediaRecorder = null;   // MediaRecorder instance (for recording)
    let recordedChunks = [];    // Array of recorded video data chunks
    let detectionTimer = null;  // setInterval handle for the detection loop
    let isDetecting    = false; // Guard flag: prevents overlapping server requests


    // =========================================================================
    // FEATURE: Dark / Light Theme Toggle
    // Reads saved preference from localStorage and restores it on load.
    // =========================================================================
    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            document.body.classList.toggle('light-theme');
            localStorage.setItem(
                'theme',
                document.body.classList.contains('light-theme') ? 'light' : 'dark'
            );
        });
        if (localStorage.getItem('theme') === 'light') {
            document.body.classList.add('light-theme');
        }
    }


    // =========================================================================
    // FUNCTION: startWebcam()
    // PURPOSE : Requests camera access and starts the video stream.
    //
    // CAMERA SELECTION LOGIC:
    //   Some laptops have multiple video devices (e.g. built-in webcam AND
    //   a phone camera connected via "Link to Windows").
    //   We enumerate all devices and skip known virtual/phone cameras
    //   by checking their label for keywords like 'link to windows', 'virtual'.
    //   This ensures we always use the physical laptop camera.
    // =========================================================================
    async function startWebcam() {
        outputDiv.innerText = 'Starting camera…';
        try {
            // Get a list of all connected media devices
            const allDevices  = await navigator.mediaDevices.enumerateDevices();
            const videoDevices = allDevices.filter(d => d.kind === 'videoinput');

            // Keywords that identify virtual or phone cameras to skip
            const badKeywords = [
                'link to windows', 'virtual', 'obs', 'droidcam',
                'iphone', 'android', 'phone', 'snap camera'
            ];

            // Select the first device whose label does NOT contain any bad keyword
            let picked = videoDevices.find(
                d => !badKeywords.some(kw => d.label.toLowerCase().includes(kw))
            ) || videoDevices[0]; // Fallback: use first available device

            // Build constraints — request specific resolution and frame rate
            // ideal: browser uses this if the camera supports it
            // frameRate 30 = smooth, 60 = very smooth (if camera supports it)
            const constraints = picked
                ? { video: { deviceId: { exact: picked.deviceId }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }, audio: false }
                : { video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }, audio: false };

            // Request camera access — browser will show permission popup if needed
            stream = await navigator.mediaDevices.getUserMedia(constraints);
            videoElement.srcObject = stream;  // Pipe camera feed to <video> element

            // Once video dimensions are known, size the overlay canvas to match
            videoElement.onloadedmetadata = () => {
                canvasElement.width  = videoElement.videoWidth  || 640;
                canvasElement.height = videoElement.videoHeight || 480;
                videoElement.play();   // Start playing the video
                startDetectionLoop();  // Begin sending frames to YOLO
                outputDiv.innerText  = picked
                    ? `📷 Camera: ${picked.label || 'Camera'}`
                    : '📷 Webcam active';
                detectionList.innerText = 'Detecting objects…';
            };

            // Update button states
            startButton.disabled      = true;
            stopButton.disabled       = false;
            recordButton.disabled     = false;

        } catch (err) {
            console.error(err);
            outputDiv.innerText = '❌ Cannot access camera. Check browser permissions.';
        }
    }


    // =========================================================================
    // FUNCTION: startDetectionLoop()
    // PURPOSE : Starts a repeating timer that sends frames to the YOLO server.
    //
    // WHY 1500ms?
    //   Sending every frame (30fps) would overload the server.
    //   1500ms (1.5 seconds) gives a good balance: responsive enough for
    //   demonstration, but not so fast that the server/network is overwhelmed.
    //   The video itself still plays at full 30fps — only detection is batched.
    // =========================================================================
    function startDetectionLoop() {
        if (detectionTimer) clearInterval(detectionTimer); // Clear any previous timer
        // PERFORMANCE: 1000ms = 1 detection per second.
        // Lower = more responsive but more server load.
        // Raise to 2000 if server is too slow.
        detectionTimer = setInterval(runDetection, 1000);
    }


    // =========================================================================
    // FUNCTION: runDetection()
    // PURPOSE : Captures one frame from the video, sends it to the Flask YOLO
    //           server, and draws the returned bounding boxes on the canvas.
    //
    // STEPS:
    //   1. Guard check — skip if previous request still in flight (isDetecting)
    //   2. Draw current video frame onto a hidden temporary canvas
    //   3. Export canvas as JPEG data URL (base64 encoded string)
    //   4. POST the JPEG to Flask's /process_frame_webcam endpoint via Fetch API
    //   5. Receive JSON response: { detections: [{label, confidence, box}, ...] }
    //   6. Call drawBoxes() to overlay bounding boxes on the transparent canvas
    //   7. Call updateDetectionList() to show text labels below the video
    // =========================================================================
    async function runDetection() {
        // Guard: skip if last request hasn't finished yet (prevents queue buildup)
        if (isDetecting) return;
        // Guard: skip if video has no frames yet (not ready)
        if (!videoElement.videoWidth || videoElement.readyState < 2) return;

        isDetecting = true; // Lock to prevent concurrent requests
        try {
            // ── Step 1: Draw frame to a SMALL off-screen canvas for the server ──
            // KEY PERFORMANCE TRICK: We send 320×240 to Flask, NOT full 640×480.
            //   • 75% smaller payload → faster HTTP upload each second
            //   • YOLO server resizes to 320×320 blob anyway, so no accuracy loss
            //   • Display stays at full resolution (video element handles that)
            const DETECT_W   = 320;   // ← Change to 160 for even faster (less accurate)
            const DETECT_H   = 240;
            const tmpCanvas  = document.createElement('canvas');
            tmpCanvas.width  = DETECT_W;
            tmpCanvas.height = DETECT_H;
            const tmpCtx     = tmpCanvas.getContext('2d');
            // drawImage with width/height = downscale on the fly
            tmpCtx.drawImage(videoElement, 0, 0, DETECT_W, DETECT_H);

            // ── Step 2: JPEG at 45% quality — small file, fast upload ─────────
            // Raising to 0.8 gives slightly more detail but slower.
            // 0.45 is the sweet spot: small enough to be fast, clear enough for YOLO.
            const imageDataURL = tmpCanvas.toDataURL('image/jpeg', 0.45);

            // ── Step 3: Send to Flask server via POST request (Fetch API) ─────────
            const response = await fetch('/process_frame_webcam', {
                method : 'POST',
                headers: { 'Content-Type': 'application/json' },
                body   : JSON.stringify({ image: imageDataURL })  // Send as JSON
            });

            if (!response.ok) throw new Error('Server error: ' + response.status);

            // ── Step 4: Parse returned JSON detection results ─────────────────────
            const data = await response.json();

            // ── Step 5: Draw boxes and update label list ──────────────────────────
            drawBoxes(data.detections || []);
            updateDetectionList(data.detections || []);

        } catch (err) {
            console.error('Detection error:', err);
        } finally {
            isDetecting = false; // Always release the lock
        }
    }


    // =========================================================================
    // FUNCTION: drawBoxes(detections)
    // PURPOSE : Draws bounding boxes + labels on the transparent canvas overlay.
    //           Each class uses its unique color defined in class_config.py.
    // PARAMETERS:
    //   detections — array of { label, confidence, box:[x,y,w,h], color:"#rrggbb" }
    // =========================================================================
    function drawBoxes(detections) {
        // Clear previous frame's boxes from the overlay canvas
        ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);

        // Scale factors in case canvas size differs from video resolution
        const scaleX = canvasElement.width  / (videoElement.videoWidth  || 640);
        const scaleY = canvasElement.height / (videoElement.videoHeight || 480);

        detections.forEach(det => {
            // Scale box coordinates to canvas
            let [x, y, w, h] = det.box;
            x *= scaleX;
            y *= scaleY;
            w *= scaleX;
            h *= scaleY;

            const label      = det.label;
            const confidence = (parseFloat(det.confidence) * 100).toFixed(1) + '%';

            // Use per-class color from class_config.py (sent as hex string in JSON)
            // Fallback to bright green if no color was provided
            const color = det.color || '#00ff00';

            // ── Draw bounding box rectangle ────────────────────────────────────
            ctx.strokeStyle = color;  // Unique color per class!
            ctx.lineWidth   = 2.5;
            ctx.strokeRect(x, y, w, h);

            // ── Draw filled label background ────────────────────────────────
            const text = `${label} ${confidence}`;
            ctx.font   = 'bold 13px sans-serif';
            const tw   = ctx.measureText(text).width;
            // Parse hex color to semi-transparent rgba for label background
            ctx.fillStyle = color + 'cc';  // 'cc' = ~80% opacity in hex
            ctx.fillRect(x, y > 22 ? y - 22 : y + h, tw + 8, 20);

            // ── Draw white label text ──────────────────────────────────────
            ctx.fillStyle = '#ffffff';
            ctx.fillText(text, x + 4, y > 22 ? y - 6 : y + h + 14);
        });
    }


    // =========================================================================
    // FUNCTION: updateDetectionList(detections)
    // PURPOSE : Updates the text area below the camera with detected class names.
    //           Gives a quick summary of what YOLO found in the current frame.
    // =========================================================================
    function updateDetectionList(detections) {
        if (!detectionList) return;

        if (detections.length === 0) {
            detectionList.innerHTML = '<span style="color:#888">No objects detected</span>';
            return;
        }

        // Format detection list with colored badge matching the box color
        detectionList.innerHTML = detections
            .map(d => {
                const color = d.color || '#00ff00';
                return `<span style="display:inline-flex;align-items:center;gap:4px;margin:2px 6px">
                    <span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${color}"></span>
                    <b>${d.label}</b> ${(d.confidence * 100).toFixed(1)}%
                </span>`;
            })
            .join('<span style="color:#555"> | </span>');
    }


    // =========================================================================
    // EVENT: Stop Webcam Button
    // Stops all camera tracks (releases the camera hardware),
    // clears the canvas overlay, and resets all button states.
    // =========================================================================
    stopButton.addEventListener('click', () => {
        if (stream) {
            stream.getTracks().forEach(t => t.stop()); // Stop each camera track
            videoElement.srcObject = null;
        }
        if (detectionTimer) clearInterval(detectionTimer); // Stop detection timer
        ctx.clearRect(0, 0, canvasElement.width, canvasElement.height); // Clear canvas
        // Reset button states
        startButton.disabled      = false;
        stopButton.disabled       = true;
        recordButton.disabled     = true;
        stopRecordButton.disabled = true;
        outputDiv.innerText       = 'Camera stopped.';
        detectionList.innerText   = 'Webcam stopped.';
    });


    // =========================================================================
    // RECORDING FEATURE — MediaRecorder API
    //
    // CHALLENGE: We need to record video that includes BOTH:
    //   a) The live camera feed (from <video>)
    //   b) The YOLO bounding boxes (from the overlay <canvas>)
    //
    // SOLUTION: Create a third off-screen composite canvas.
    //   Every 40ms, draw both the video frame AND the canvas overlay onto it.
    //   Capture a MediaStream from the composite canvas and record it.
    //   Result: a .webm video with detection boxes embedded!
    // =========================================================================
    recordButton.addEventListener('click', () => {
        if (!stream) return;
        recordedChunks = [];

        // Create off-screen composite canvas (same size as video)
        const compositeCanvas  = document.createElement('canvas');
        compositeCanvas.width  = canvasElement.width;
        compositeCanvas.height = canvasElement.height;
        const compCtx          = compositeCanvas.getContext('2d');

        // Draw composite frames at ~25fps (every 40ms)
        const compositeInterval = setInterval(() => {
            compCtx.drawImage(videoElement,  0, 0); // Layer 1: video frame
            compCtx.drawImage(canvasElement, 0, 0); // Layer 2: detection boxes
        }, 40);

        // Capture a live video stream from the composite canvas
        const compositeStream = compositeCanvas.captureStream(25); // 25fps

        // Choose the best available codec (vp9 preferred, fallback to basic webm)
        const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
            ? 'video/webm;codecs=vp9'
            : 'video/webm';

        mediaRecorder = new MediaRecorder(compositeStream, { mimeType });

        // Collect data chunks as recording progresses
        mediaRecorder.ondataavailable = e => {
            if (e.data.size > 0) recordedChunks.push(e.data);
        };

        // When recording stops: combine chunks into a Blob and trigger download
        mediaRecorder.onstop = () => {
            clearInterval(compositeInterval);  // Stop drawing composite frames
            const blob = new Blob(recordedChunks, { type: 'video/webm' });
            const url  = URL.createObjectURL(blob); // Create downloadable URL
            // Create a hidden <a> link and programmatically click it to download
            const a    = document.createElement('a');
            a.href     = url;
            a.download = 'webcam_detection.webm';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url); // Clean up memory
            recordButton.disabled     = false;
            stopRecordButton.disabled = true;
        };

        mediaRecorder.start(100); // Collect data in 100ms chunks for smooth output
        recordButton.disabled     = true;
        stopRecordButton.disabled = false;
        outputDiv.innerText       = '🔴 Recording…';
    });

    // Stop recording and trigger the download
    stopRecordButton.addEventListener('click', () => {
        if (mediaRecorder && mediaRecorder.state === 'recording') {
            mediaRecorder.stop();
            outputDiv.innerText = '✅ Recording saved.';
        }
    });

    // Wire up the Start button
    startButton.addEventListener('click', startWebcam);

}); // End DOMContentLoaded