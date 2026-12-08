# Face Recognition Attendance System (Flask)

A modern web-based Face Recognition Attendance Management System built with **Flask**, **OpenCV (Haar Cascade + LBPH)**, **NumPy**, **SQLite**, and **Bootstrap 5**.

## Features

- **Dashboard**: Real-time summary of Total Registered Students, Today's Present Students, Today's Absent Students, and Total Attendance Records.
- **New Student Registration**: Registration form (Student ID, Full Name, Email, Department, Semester) with live webcam preview, automated capture of 30 Haar Cascade face samples into `dataset/<student_id>/`, unique face label assignment, SQLite storage, and automatic LBPH model training (`trainer/face_model.yml`). Prevents duplicate Student IDs.
- **Mark Attendance**: Live webcam face detection and LBPH recognition, matching recognized faces against SQLite, automatically recording date & time once per day (`UNIQUE(student_id, attendance_date)`), and flagging unrecognized faces as `Unknown Face`.
- **Registered Students**: View all registered students, inspect student profile & face sample in a modal, and delete students cleanly (removes dataset & retrains model).
- **Attendance Records**: Search by Student ID or Name, filter by Date, view Daily or Monthly attendance summaries, and export filtered records to CSV.

## Folder Structure

```text
faec_detection_using_flask/
├── app.py
├── database.py
├── face_recognition.py
├── requirements.txt
├── attendance.db
├── dataset/
├── trainer/
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       ├── webcam.js
│       ├── register.js
│       └── attendance.js
└── templates/
    ├── base.html
    ├── dashboard.html
    ├── register.html
    ├── attendance.html
    ├── students.html
    └── records.html
```

## Installation & Running on Windows 11 (VS Code)

1. Open the project folder (`faec_detection_using_flask`) in **VS Code**.
2. Open the VS Code integrated terminal (`Ctrl + ~`).
3. *(Optional)* Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
4. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
5. Run the Flask application:
   ```powershell
   python app.py
   ```
6. Open your browser (Chrome or Edge) and go to:
   ```text
   http://127.0.0.1:5000
   ```
   Allow webcam access when prompted by the browser.

## Security & Future Enhancements

- **Liveness Detection**: Basic LBPH compares facial texture against stored grayscale samples and does **not** verify a live person (a photo or screen could spoof it). Add blink detection, head-pose challenge, or depth/anti-spoofing before production deployment.
- **Admin Authentication**: Add session-based admin login (e.g., Flask-Login) before exposing this application beyond a local workstation.
