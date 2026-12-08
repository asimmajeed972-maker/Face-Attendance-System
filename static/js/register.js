(function () {
    const config = window.REGISTER_CONFIG;
    const form = document.getElementById("registerForm");
    const studentIdInput = document.getElementById("studentId");
    const fullNameInput = document.getElementById("fullName");
    const emailInput = document.getElementById("email");
    const departmentInput = document.getElementById("department");
    const semesterInput = document.getElementById("semester");

    const toggleCameraBtn = document.getElementById("toggleCameraBtn");
    const captureFaceBtn = document.getElementById("captureFaceBtn");
    const cancelCaptureBtn = document.getElementById("cancelCaptureBtn");

    const alertBox = document.getElementById("registerAlert");
    const statusText = document.getElementById("captureStatusText");
    const counterBadge = document.getElementById("sampleCounterBadge");
    const progressBar = document.getElementById("captureProgressBar");

    const webcam = new window.WebcamController({
        videoEl: document.getElementById("registerVideo"),
        overlayEl: document.getElementById("registerOverlay"),
        placeholderEl: document.getElementById("registerCameraPlaceholder"),
    });

    let isCapturing = false;
    let cancelRequested = false;

    function showAlert(type, message) {
        alertBox.className = `alert alert-${type} mb-3`;
        alertBox.textContent = message;
        alertBox.classList.remove("d-none");
    }

    function hideAlert() {
        alertBox.classList.add("d-none");
    }

    function updateProgress(count, statusMessage) {
        const total = config.samplesRequired;
        const pct = Math.min(Math.round((count / total) * 100), 100);
        counterBadge.textContent = `${count} / ${total}`;
        progressBar.style.width = `${pct}%`;
        progressBar.setAttribute("aria-valuenow", String(count));
        if (statusMessage) {
            statusText.textContent = statusMessage;
        }
    }

    function updateCameraButton() {
        if (webcam.isRunning) {
            toggleCameraBtn.innerHTML = '<i class="bi bi-stop-circle me-1"></i>Stop Camera';
            toggleCameraBtn.classList.remove("btn-navy");
            toggleCameraBtn.classList.add("btn-outline-danger");
        } else {
            toggleCameraBtn.innerHTML = '<i class="bi bi-camera-video me-1"></i>Start Camera';
            toggleCameraBtn.classList.remove("btn-outline-danger");
            toggleCameraBtn.classList.add("btn-navy");
        }
    }

    function setFormLocked(locked) {
        [studentIdInput, fullNameInput, emailInput, departmentInput, semesterInput].forEach((el) => {
            el.disabled = locked;
        });
        captureFaceBtn.disabled = locked;
        toggleCameraBtn.disabled = locked;
        cancelCaptureBtn.classList.toggle("d-none", !locked);
    }

    function getFormPayload() {
        return {
            student_id: studentIdInput.value.trim(),
            name: fullNameInput.value.trim(),
            email: emailInput.value.trim(),
            department: departmentInput.value.trim(),
            semester: semesterInput.value.trim(),
        };
    }

    function sleep(ms) {
        return new Promise((resolve) => setTimeout(resolve, ms));
    }

    toggleCameraBtn.addEventListener("click", async () => {
        hideAlert();
        if (webcam.isRunning) {
            webcam.stop();
            updateCameraButton();
            return;
        }

        try {
            await webcam.start();
            updateCameraButton();
        } catch (err) {
            showAlert("danger", err.message);
            updateCameraButton();
        }
    });

    cancelCaptureBtn.addEventListener("click", () => {
        cancelRequested = true;
        statusText.textContent = "Cancelling registration...";
    });

    captureFaceBtn.addEventListener("click", async () => {
        if (isCapturing) return;
        hideAlert();

        if (!form.checkValidity()) {
            form.reportValidity();
            return;
        }

        const payload = getFormPayload();
        isCapturing = true;
        cancelRequested = false;
        setFormLocked(true);
        updateProgress(0, "Validating student information...");

        try {
            const startRes = await fetch(config.startUrl, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const startData = await startRes.json();
            if (!startRes.ok || !startData.ok) {
                throw new Error(startData.message || "Could not start registration.");
            }

            updateProgress(0, "Opening webcam...");
            await webcam.start();
            updateCameraButton();

            let capturedCount = 0;
            updateProgress(0, "Position your face clearly in front of the camera...");

            while (capturedCount < config.samplesRequired && !cancelRequested) {
                const blob = await webcam.captureJpegBlob(0.85);
                if (!blob) {
                    await sleep(120);
                    continue;
                }

                const formData = new FormData();
                formData.append("student_id", payload.student_id);
                formData.append("sample_index", String(capturedCount + 1));
                formData.append("frame", blob, "frame.jpg");

                const sampleRes = await fetch(config.sampleUrl, {
                    method: "POST",
                    body: formData,
                });
                const sampleData = await sampleRes.json();

                if (!sampleRes.ok || !sampleData.ok) {
                    throw new Error(sampleData.message || "Failed while capturing face sample.");
                }

                if (sampleData.status === "captured") {
                    capturedCount = sampleData.count;
                    const detections = (sampleData.boxes || []).map((b) => ({
                        box: b,
                        color: "green",
                        label: `Sample ${capturedCount}/${config.samplesRequired}`,
                    }));
                    webcam.drawDetections(detections, sampleData.frame_width, sampleData.frame_height);
                    updateProgress(capturedCount, `Capturing face samples (${capturedCount}/${config.samplesRequired})...`);
                    await sleep(110);
                } else if (sampleData.status === "multiple_faces") {
                    const detections = (sampleData.boxes || []).map((b) => ({
                        box: b,
                        color: "red",
                        label: "Only 1 person allowed",
                    }));
                    webcam.drawDetections(detections, sampleData.frame_width, sampleData.frame_height);
                    statusText.textContent = sampleData.message;
                    await sleep(220);
                } else {
                    webcam.clearOverlay();
                    statusText.textContent = sampleData.message || "Looking for face...";
                    await sleep(180);
                }
            }

            if (cancelRequested || capturedCount < config.samplesRequired) {
                await fetch(config.cancelUrl, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ student_id: payload.student_id }),
                });
                webcam.stop();
                updateCameraButton();
                updateProgress(0, "Registration cancelled.");
                showAlert("warning", "Face capture was cancelled. Student was not saved.");
                return;
            }

            statusText.textContent = "Saving student record & training LBPH model...";
            const completeRes = await fetch(config.completeUrl, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const completeData = await completeRes.json();
            if (!completeRes.ok || !completeData.ok) {
                throw new Error(completeData.message || "Failed to complete registration.");
            }

            webcam.stop();
            updateCameraButton();
            updateProgress(config.samplesRequired, "Registration Successful!");
            showAlert(
                "success",
                `Registration Successful! ${completeData.name} (ID: ${completeData.student_id}, Face Label #${completeData.face_label}) is now registered.`
            );
            form.reset();
        } catch (err) {
            await fetch(config.cancelUrl, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ student_id: payload.student_id }),
            }).catch(() => {});
            webcam.stop();
            updateCameraButton();
            updateProgress(0, "Registration failed.");
            showAlert("danger", err.message || "An error occurred during registration.");
        } finally {
            isCapturing = false;
            cancelRequested = false;
            setFormLocked(false);
        }
    });
})();
