(function () {
    const config = window.ATTENDANCE_CONFIG;
    const toggleBtn = document.getElementById("toggleAttendanceCameraBtn");
    const alertBox = document.getElementById("attendanceAlert");
    const scannerStatusText = document.getElementById("scannerStatusText");
    const latestResultBox = document.getElementById("latestResultBox");
    const todayList = document.getElementById("todayAttendanceList");
    const todayCountBadge = document.getElementById("todayCountBadge");

    const webcam = new window.WebcamController({
        videoEl: document.getElementById("attendanceVideo"),
        overlayEl: document.getElementById("attendanceOverlay"),
        placeholderEl: document.getElementById("attendanceCameraPlaceholder"),
    });

    let loopTimer = null;
    let isRecognizing = false;

    function showAlert(type, message) {
        alertBox.className = `alert alert-${type} mb-3`;
        alertBox.textContent = message;
        alertBox.classList.remove("d-none");
    }

    function hideAlert() {
        alertBox.classList.add("d-none");
    }

    function updateCameraButton() {
        if (webcam.isRunning) {
            toggleBtn.innerHTML = '<i class="bi bi-stop-circle me-1"></i>Stop Camera';
            toggleBtn.classList.remove("btn-navy");
            toggleBtn.classList.add("btn-outline-danger");
        } else {
            toggleBtn.innerHTML = '<i class="bi bi-camera-video me-1"></i>Start Camera';
            toggleBtn.classList.remove("btn-outline-danger");
            toggleBtn.classList.add("btn-navy");
        }
    }

    function escapeHtml(text) {
        const div = document.createElement("div");
        div.textContent = text == null ? "" : String(text);
        return div.innerHTML;
    }

    function renderLatestResult(results) {
        if (!results || results.length === 0) {
            return;
        }

        const primary = results.find((r) => r.recognized) || results[0];
        if (primary.recognized) {
            const badgeClass = primary.inserted
                ? "bg-success-subtle text-success border-success-subtle"
                : "bg-primary-subtle text-primary border-primary-subtle";

            latestResultBox.innerHTML = `
                <div class="text-start">
                    <div class="d-flex align-items-center justify-content-between mb-2">
                        <span class="badge ${badgeClass} border px-3 py-2">
                            <i class="bi bi-check-circle-fill me-1"></i>${escapeHtml(primary.status)}
                        </span>
                        <span class="small text-muted">Confidence: ${escapeHtml(primary.confidence)}</span>
                    </div>
                    <h4 class="fw-bold mb-1 text-dark">${escapeHtml(primary.name)}</h4>
                    <div class="text-muted small mb-2">Student ID: <strong class="text-dark">${escapeHtml(primary.student_id)}</strong></div>
                    <div class="small text-muted">
                        <i class="bi bi-clock me-1"></i>${escapeHtml(primary.date)} at ${escapeHtml(primary.time)}
                    </div>
                </div>
            `;

            if (primary.inserted) {
                showAlert(
                    "success",
                    `Attendance Marked Successfully for ${primary.name} (ID: ${primary.student_id}) at ${primary.time}.`
                );
            }
        } else {
            latestResultBox.innerHTML = `
                <div class="text-start">
                    <span class="badge bg-danger-subtle text-danger border border-danger-subtle px-3 py-2 mb-2">
                        <i class="bi bi-x-circle-fill me-1"></i>Unknown Face
                    </span>
                    <h5 class="fw-bold mb-1 text-danger">Unknown Face</h5>
                    <p class="small text-muted mb-0">
                        No matching registered student found (LBPH score: ${escapeHtml(primary.confidence)}). Please register first.
                    </p>
                </div>
            `;
        }
    }

    function renderTodayList(records, count) {
        if (typeof count === "number") {
            todayCountBadge.textContent = `${count} Present`;
        }
        if (!Array.isArray(records)) return;

        if (records.length === 0) {
            todayList.innerHTML = `
                <li class="list-group-item text-center py-4 text-muted" id="emptyTodayItem">
                    No students marked present yet today.
                </li>
            `;
            return;
        }

        todayList.innerHTML = records
            .map(
                (row) => `
                <li class="list-group-item d-flex justify-content-between align-items-center px-4 py-3">
                    <div>
                        <div class="fw-semibold">${escapeHtml(row.name)}</div>
                        <small class="text-muted">ID: ${escapeHtml(row.student_id)}</small>
                    </div>
                    <div class="text-end">
                        <span class="badge bg-success-subtle text-success border border-success-subtle d-block mb-1">${escapeHtml(row.status)}</span>
                        <small class="text-muted">${escapeHtml(row.attendance_time)}</small>
                    </div>
                </li>
            `
            )
            .join("");
    }

    async function scanFrame() {
        if (!webcam.isRunning || isRecognizing) return;
        isRecognizing = true;

        try {
            const blob = await webcam.captureJpegBlob(0.8);
            if (!blob) return;

            const formData = new FormData();
            formData.append("frame", blob, "frame.jpg");

            const res = await fetch(config.recognizeUrl, {
                method: "POST",
                body: formData,
            });
            const data = await res.json();

            if (data.model_missing) {
                scannerStatusText.textContent = "Model missing";
                showAlert("warning", data.message || "Face model not found. Please register a student first.");
                stopAttendanceCamera();
                return;
            }

            if (!res.ok || !data.ok) {
                scannerStatusText.textContent = "Recognition error";
                showAlert("danger", data.message || "Face recognition failed.");
                return;
            }

            const detections = (data.results || []).map((item) => ({
                box: item.box,
                color: item.color,
                label: item.recognized
                    ? `${item.name} (${item.student_id}) - ${item.short_status}`
                    : "Unknown Face",
            }));

            webcam.drawDetections(detections, data.frame_width, data.frame_height);

            if (data.results && data.results.length > 0) {
                renderLatestResult(data.results);
            }
            if (data.today_records) {
                renderTodayList(data.today_records, data.today_present);
            }
            scannerStatusText.textContent = "Active - Scanning faces";
        } catch (err) {
            scannerStatusText.textContent = "Connection error";
        } finally {
            isRecognizing = false;
        }
    }

    async function startAttendanceCamera() {
        hideAlert();
        if (config.modelMissing) {
            scannerStatusText.textContent = "Model missing";
            showAlert(
                "warning",
                "Face recognition model not found. Please register at least one student before marking attendance."
            );
            return;
        }

        try {
            scannerStatusText.textContent = "Opening webcam...";
            await webcam.start();
            updateCameraButton();
            scannerStatusText.textContent = "Active - Scanning faces";

            if (loopTimer) clearInterval(loopTimer);
            loopTimer = setInterval(scanFrame, 380);
            scanFrame();
        } catch (err) {
            scannerStatusText.textContent = "Camera unavailable";
            showAlert("danger", err.message);
            updateCameraButton();
        }
    }

    function stopAttendanceCamera() {
        if (loopTimer) {
            clearInterval(loopTimer);
            loopTimer = null;
        }
        webcam.stop();
        updateCameraButton();
        scannerStatusText.textContent = "Camera stopped";
    }

    toggleBtn.addEventListener("click", () => {
        if (webcam.isRunning) {
            stopAttendanceCamera();
        } else {
            startAttendanceCamera();
        }
    });

    // Automatically open webcam when Mark Attendance page loads
    startAttendanceCamera();
})();
