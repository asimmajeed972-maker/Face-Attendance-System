/**
 * Shared Webcam Controller for Flask Face Recognition Pages.
 * Ensures clean camera start/stop, frame capture, bounding-box overlay,
 * and automatic resource release on page navigation.
 */
class WebcamController {
    constructor({ videoEl, overlayEl, placeholderEl }) {
        this.video = videoEl;
        this.overlay = overlayEl;
        this.placeholder = placeholderEl;
        this.stream = null;
        this.captureCanvas = document.createElement("canvas");
        this.isRunning = false;

        this._handleUnload = () => this.stop();
        window.addEventListener("beforeunload", this._handleUnload);
        window.addEventListener("pagehide", this._handleUnload);
    }

    async start() {
        if (this.isRunning && this.stream) {
            return true;
        }

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            throw new Error(
                "Webcam API is unavailable in this browser. Open the app using http://127.0.0.1:5000 or http://localhost:5000."
            );
        }

        try {
            this.stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: "user",
                },
                audio: false,
            });
        } catch (err) {
            let msg = "Unable to open webcam. Check camera connection and permissions.";
            if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
                msg = "Camera permission was denied. Please allow webcam access in your browser.";
            } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
                msg = "No webcam device was found on this computer.";
            } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
                msg = "Webcam is already in use by another application.";
            }
            throw new Error(msg);
        }

        this.video.srcObject = this.stream;
        await new Promise((resolve) => {
            if (this.video.readyState >= 1 && this.video.videoWidth > 0) {
                resolve();
                return;
            }
            this.video.onloadedmetadata = () => resolve();
        });

        await this.video.play();
        this.isRunning = true;

        if (this.placeholder) {
            this.placeholder.classList.add("hidden");
        }
        this.syncOverlaySize();
        return true;
    }

    stop() {
        this.isRunning = false;
        if (this.stream) {
            this.stream.getTracks().forEach((track) => track.stop());
            this.stream = null;
        }
        if (this.video) {
            this.video.pause();
            this.video.srcObject = null;
        }
        this.clearOverlay();
        if (this.placeholder) {
            this.placeholder.classList.remove("hidden");
        }
    }

    syncOverlaySize() {
        if (!this.overlay || !this.video) return;
        const w = this.video.videoWidth || 640;
        const h = this.video.videoHeight || 480;
        if (this.overlay.width !== w || this.overlay.height !== h) {
            this.overlay.width = w;
            this.overlay.height = h;
        }
    }

    clearOverlay() {
        if (!this.overlay) return;
        const ctx = this.overlay.getContext("2d");
        ctx.clearRect(0, 0, this.overlay.width, this.overlay.height);
    }

    drawDetections(detections, frameWidth, frameHeight) {
        if (!this.overlay) return;
        const w = frameWidth || this.video.videoWidth || 640;
        const h = frameHeight || this.video.videoHeight || 480;
        if (this.overlay.width !== w || this.overlay.height !== h) {
            this.overlay.width = w;
            this.overlay.height = h;
        }

        const ctx = this.overlay.getContext("2d");
        ctx.clearRect(0, 0, w, h);

        detections.forEach((item) => {
            const box = item.box || item;
            if (!box || box.w <= 0 || box.h <= 0) return;

            const strokeColor = item.color === "red" ? "#ef4444" : "#22c55e";
            ctx.lineWidth = 3;
            ctx.strokeStyle = strokeColor;
            ctx.strokeRect(box.x, box.y, box.w, box.h);

            if (item.label) {
                ctx.font = "600 16px Segoe UI, sans-serif";
                const textWidth = ctx.measureText(item.label).width;
                const labelY = Math.max(box.y - 28, 4);
                ctx.fillStyle = strokeColor;
                ctx.fillRect(box.x, labelY, textWidth + 14, 24);
                ctx.fillStyle = "#ffffff";
                ctx.fillText(item.label, box.x + 7, labelY + 17);
            }
        });
    }

    async captureJpegBlob(quality = 0.85) {
        if (!this.isRunning || !this.video.videoWidth || !this.video.videoHeight) {
            return null;
        }
        this.captureCanvas.width = this.video.videoWidth;
        this.captureCanvas.height = this.video.videoHeight;
        const ctx = this.captureCanvas.getContext("2d");
        ctx.drawImage(this.video, 0, 0, this.captureCanvas.width, this.captureCanvas.height);

        return new Promise((resolve) => {
            this.captureCanvas.toBlob((blob) => resolve(blob), "image/jpeg", quality);
        });
    }
}

window.WebcamController = WebcamController;
