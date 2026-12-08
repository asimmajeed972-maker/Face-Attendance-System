import csv
import io
import os
import re
import secrets
import sqlite3
from datetime import datetime

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from database import (
    add_student,
    delete_student,
    get_all_students,
    get_attendance_records,
    get_dashboard_stats,
    get_monthly_summary,
    get_next_face_label,
    get_student_by_id,
    init_db,
    student_exists,
)
from face_recognition import (
    SAMPLES_REQUIRED,
    capture_face_sample,
    cleanup_student_folder,
    count_student_samples,
    ensure_directories,
    get_student_sample_path,
    has_cv2_face_module,
    is_valid_student_id,
    model_exists,
    prepare_student_folder,
    recognize_faces_in_frame,
    train_model,
)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max frame upload

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Initialize persistent folders and database tables on startup without deleting data
ensure_directories()
init_db()


@app.context_processor
def inject_globals():
    """Inject common template variables across all pages."""
    return {
        "model_ready": model_exists(),
        "current_year": datetime.now().year,
        "today_date": datetime.now().strftime("%Y-%m-%d"),
        "current_month": datetime.now().strftime("%Y-%m"),
    }


# -------------------- PAGE ROUTES --------------------


@app.route("/")
def dashboard():
    stats = get_dashboard_stats()
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        stats=stats,
        samples_required=SAMPLES_REQUIRED,
    )


@app.route("/register")
def register_page():
    return render_template(
        "register.html",
        active_page="register",
        samples_required=SAMPLES_REQUIRED,
    )


@app.route("/attendance")
def attendance_page():
    stats = get_dashboard_stats()
    return render_template(
        "attendance.html",
        active_page="attendance",
        today_records=stats["today_records"],
        model_missing=not model_exists(),
    )


@app.route("/students")
def students_page():
    students = get_all_students()
    for student in students:
        student["sample_count"] = count_student_samples(student["student_id"])
    return render_template(
        "students.html",
        active_page="students",
        students=students,
    )


@app.route("/records")
def records_page():
    search = request.args.get("q", "").strip()
    mode = request.args.get("mode", "all").strip().lower()
    if mode not in {"all", "daily", "monthly"}:
        mode = "all"

    date_filter = request.args.get("date", "").strip()
    month_filter = request.args.get("month", "").strip()

    if mode == "daily" and not date_filter:
        date_filter = datetime.now().strftime("%Y-%m-%d")
    elif mode == "monthly" and not month_filter:
        month_filter = datetime.now().strftime("%Y-%m")

    if date_filter and mode == "all":
        mode = "daily"
    if month_filter and mode == "all":
        mode = "monthly"

    records = get_attendance_records(
        search=search,
        mode=mode,
        date_filter=date_filter,
        month_filter=month_filter,
    )
    monthly_summary = (
        get_monthly_summary(month_filter=month_filter, search=search)
        if mode == "monthly"
        else []
    )

    return render_template(
        "records.html",
        active_page="records",
        records=records,
        monthly_summary=monthly_summary,
        search=search,
        mode=mode,
        date_filter=date_filter,
        month_filter=month_filter,
    )


# -------------------- STUDENT MANAGEMENT ROUTES --------------------


@app.route("/api/students/<student_id>")
def api_student_detail(student_id):
    if not is_valid_student_id(student_id):
        return jsonify({"ok": False, "message": "Invalid Student ID."}), 400

    student = get_student_by_id(student_id)
    if not student:
        return jsonify({"ok": False, "message": "Student not found."}), 404

    student["sample_count"] = count_student_samples(student_id)
    student["has_photo"] = get_student_sample_path(student_id) is not None
    return jsonify({"ok": True, "student": student})


@app.route("/students/<student_id>/photo")
def student_photo(student_id):
    if not is_valid_student_id(student_id):
        abort(400)

    student = get_student_by_id(student_id)
    if not student:
        abort(404)

    photo_path = get_student_sample_path(student_id)
    if not photo_path:
        abort(404)

    return send_file(photo_path, mimetype="image/jpeg")


@app.route("/students/<student_id>/delete", methods=["POST"])
def delete_student_route(student_id):
    if not is_valid_student_id(student_id):
        flash("Invalid Student ID.", "danger")
        return redirect(url_for("students_page"))

    student = get_student_by_id(student_id)
    if not student:
        flash("Student record not found.", "warning")
        return redirect(url_for("students_page"))

    deleted = delete_student(student_id)
    if not deleted:
        flash("Could not delete student record.", "danger")
        return redirect(url_for("students_page"))

    cleanup_student_folder(student_id)
    trained, train_msg = train_model()

    if trained:
        flash(
            f"Student '{student['name']}' ({student_id}) deleted and face model updated.",
            "success",
        )
    else:
        flash(
            f"Student '{student['name']}' ({student_id}) deleted. {train_msg}",
            "info",
        )
    return redirect(url_for("students_page"))


# -------------------- REGISTRATION API ROUTES --------------------


def _validate_registration_payload(data):
    student_id = (data.get("student_id") or "").strip()
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip()
    department = (data.get("department") or "").strip()
    semester = (data.get("semester") or "").strip()

    if not student_id or not name or not email or not department or not semester:
        return None, "All fields (Student ID, Full Name, Email, Department, Semester) are required."

    if not is_valid_student_id(student_id):
        return (
            None,
            "Student ID must be 1-32 characters and contain only letters, numbers, '-' or '_'.",
        )

    if not EMAIL_PATTERN.match(email):
        return None, "Please enter a valid email address."

    return {
        "student_id": student_id,
        "name": name,
        "email": email,
        "department": department,
        "semester": semester,
    }, None


@app.route("/api/register/start", methods=["POST"])
def api_register_start():
    data = request.get_json(silent=True) or {}
    cleaned, error_msg = _validate_registration_payload(data)
    if error_msg:
        return jsonify({"ok": False, "message": error_msg}), 400

    student_id = cleaned["student_id"]
    if student_exists(student_id):
        return (
            jsonify(
                {
                    "ok": False,
                    "message": f"Student ID '{student_id}' is already registered.",
                }
            ),
            409,
        )

    if not has_cv2_face_module():
        return (
            jsonify(
                {
                    "ok": False,
                    "message": "OpenCV face module not found. Install opencv-contrib-python.",
                }
            ),
            500,
        )

    try:
        prepare_student_folder(student_id)
    except ValueError as exc:
        return jsonify({"ok": False, "message": str(exc)}), 400

    return jsonify(
        {
            "ok": True,
            "samples_required": SAMPLES_REQUIRED,
            "message": "Ready to capture face samples.",
        }
    )


@app.route("/api/register/sample", methods=["POST"])
def api_register_sample():
    student_id = (request.form.get("student_id") or "").strip()
    if not is_valid_student_id(student_id):
        return jsonify({"ok": False, "message": "Invalid Student ID."}), 400

    if student_exists(student_id):
        return (
            jsonify(
                {
                    "ok": False,
                    "message": f"Student ID '{student_id}' is already registered.",
                }
            ),
            409,
        )

    try:
        sample_index = int(request.form.get("sample_index", "0"))
    except ValueError:
        return jsonify({"ok": False, "message": "Invalid sample index."}), 400

    if sample_index < 1 or sample_index > SAMPLES_REQUIRED:
        return jsonify({"ok": False, "message": "Sample index out of range."}), 400

    frame_file = request.files.get("frame")
    if not frame_file:
        return jsonify({"ok": False, "message": "Camera frame is required."}), 400

    raw_bytes = frame_file.read()
    try:
        result = capture_face_sample(student_id, raw_bytes, sample_index)
    except Exception as exc:
        return jsonify({"ok": False, "message": f"Face detection error: {exc}"}), 500

    status_code = 200 if result.get("ok") else 400
    return jsonify(result), status_code


@app.route("/api/register/complete", methods=["POST"])
def api_register_complete():
    data = request.get_json(silent=True) or {}
    cleaned, error_msg = _validate_registration_payload(data)
    if error_msg:
        return jsonify({"ok": False, "message": error_msg}), 400

    student_id = cleaned["student_id"]
    if student_exists(student_id):
        return (
            jsonify(
                {
                    "ok": False,
                    "message": f"Student ID '{student_id}' is already registered.",
                }
            ),
            409,
        )

    captured_count = count_student_samples(student_id)
    if captured_count < SAMPLES_REQUIRED:
        cleanup_student_folder(student_id)
        return (
            jsonify(
                {
                    "ok": False,
                    "message": f"Only {captured_count}/{SAMPLES_REQUIRED} face samples were captured. Registration cancelled.",
                }
            ),
            400,
        )

    face_label = get_next_face_label()
    try:
        add_student(
            student_id=student_id,
            name=cleaned["name"],
            email=cleaned["email"],
            department=cleaned["department"],
            semester=cleaned["semester"],
            face_label=face_label,
        )
    except sqlite3.IntegrityError:
        cleanup_student_folder(student_id)
        return (
            jsonify(
                {
                    "ok": False,
                    "message": f"Student ID '{student_id}' is already registered.",
                }
            ),
            409,
        )
    except sqlite3.Error:
        cleanup_student_folder(student_id)
        return (
            jsonify({"ok": False, "message": "Failed to save student record to database."}),
            500,
        )

    trained, train_msg = train_model()
    if not trained:
        delete_student(student_id)
        cleanup_student_folder(student_id)
        return jsonify({"ok": False, "message": f"Model training failed: {train_msg}"}), 500

    return jsonify(
        {
            "ok": True,
            "message": "Registration Successful! Student saved and LBPH face model trained.",
            "student_id": student_id,
            "name": cleaned["name"],
            "face_label": face_label,
        }
    )


@app.route("/api/register/cancel", methods=["POST"])
def api_register_cancel():
    data = request.get_json(silent=True) or {}
    student_id = (data.get("student_id") or "").strip()
    if is_valid_student_id(student_id) and not student_exists(student_id):
        cleanup_student_folder(student_id)
    return jsonify({"ok": True})


# -------------------- ATTENDANCE API ROUTES --------------------


@app.route("/api/attendance/recognize", methods=["POST"])
def api_attendance_recognize():
    frame_file = request.files.get("frame")
    if not frame_file:
        return jsonify({"ok": False, "message": "Camera frame is required."}), 400

    raw_bytes = frame_file.read()
    response_data = recognize_faces_in_frame(raw_bytes)
    stats = get_dashboard_stats()
    response_data["today_records"] = stats["today_records"]
    response_data["today_present"] = stats["today_present"]

    status_code = 200 if response_data.get("ok") or response_data.get("model_missing") else 400
    return jsonify(response_data), status_code


@app.route("/api/attendance/today")
def api_attendance_today():
    stats = get_dashboard_stats()
    return jsonify(
        {
            "ok": True,
            "today_date": stats["today_date"],
            "today_present": stats["today_present"],
            "today_records": stats["today_records"],
        }
    )


# -------------------- CSV EXPORT ROUTE --------------------


@app.route("/records/export")
def export_records_csv():
    search = request.args.get("q", "").strip()
    mode = request.args.get("mode", "all").strip().lower()
    if mode not in {"all", "daily", "monthly"}:
        mode = "all"

    date_filter = request.args.get("date", "").strip()
    month_filter = request.args.get("month", "").strip()

    records = get_attendance_records(
        search=search,
        mode=mode,
        date_filter=date_filter,
        month_filter=month_filter,
    )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        ["Student ID", "Student Name", "Department", "Date", "Time", "Attendance Status"]
    )
    for row in records:
        writer.writerow(
            [
                row["student_id"],
                row["name"],
                row["department"] or "-",
                row["attendance_date"],
                row["attendance_time"],
                row["status"],
            ]
        )

    csv_bytes = output.getvalue()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"attendance_records_{timestamp}.csv"

    return Response(
        csv_bytes,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
