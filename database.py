import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "attendance.db")


def connect_db():
    """Create a SQLite connection with row access and foreign keys enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_session():
    """Context manager that commits/rolls back and always closes the connection."""
    conn = connect_db()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _get_existing_columns(cursor, table_name):
    cursor.execute(f"PRAGMA table_info({table_name})")
    return {row["name"] for row in cursor.fetchall()}


def init_db():
    """Initialize SQLite tables and safely migrate legacy schemas without data loss."""
    with db_session() as conn:
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL DEFAULT '',
                department TEXT NOT NULL DEFAULT '',
                semester TEXT NOT NULL DEFAULT '',
                face_label INTEGER UNIQUE NOT NULL,
                registration_date TEXT NOT NULL DEFAULT ''
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                attendance_date TEXT NOT NULL,
                attendance_time TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Present',
                UNIQUE(student_id, attendance_date),
                FOREIGN KEY(student_id) REFERENCES students(student_id) ON DELETE CASCADE
            )
            """
        )

        # Safely add new columns if upgrading from the CLI attendance.db schema
        student_cols = _get_existing_columns(cursor, "students")
        student_migrations = {
            "email": "TEXT NOT NULL DEFAULT ''",
            "department": "TEXT NOT NULL DEFAULT ''",
            "semester": "TEXT NOT NULL DEFAULT ''",
            "registration_date": "TEXT NOT NULL DEFAULT ''",
        }
        for col_name, col_def in student_migrations.items():
            if col_name not in student_cols:
                cursor.execute(f"ALTER TABLE students ADD COLUMN {col_name} {col_def}")

        attendance_cols = _get_existing_columns(cursor, "attendance")
        if "status" not in attendance_cols:
            cursor.execute(
                "ALTER TABLE attendance ADD COLUMN status TEXT NOT NULL DEFAULT 'Present'"
            )

        # Backfill registration_date for pre-existing legacy rows if blank
        today_str = datetime.now().strftime("%Y-%m-%d")
        cursor.execute(
            """
            UPDATE students
            SET registration_date = ?
            WHERE registration_date IS NULL OR TRIM(registration_date) = ''
            """,
            (today_str,),
        )

        conn.commit()


def student_exists(student_id):
    """Return True if a student with the given ID already exists."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT 1 FROM students WHERE student_id = ?",
            (student_id,),
        )
        return cursor.fetchone() is not None


def get_next_face_label():
    """Return the next available unique integer face label."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COALESCE(MAX(face_label), 0) + 1 FROM students")
        return cursor.fetchone()[0]


def add_student(student_id, name, email, department, semester, face_label):
    """Insert a newly registered student record into SQLite."""
    reg_date = datetime.now().strftime("%Y-%m-%d")
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO students (
                student_id, name, email, department, semester, face_label, registration_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (student_id, name, email, department, semester, face_label, reg_date),
        )
        conn.commit()


def get_all_students():
    """Return all registered students ordered by registration date and ID."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT s.student_id,
                   s.name,
                   s.email,
                   s.department,
                   s.semester,
                   s.face_label,
                   s.registration_date,
                   COUNT(a.id) AS total_attendance
            FROM students s
            LEFT JOIN attendance a ON a.student_id = s.student_id
            GROUP BY s.student_id
            ORDER BY s.face_label ASC
            """
        )
        return [dict(row) for row in cursor.fetchall()]


def get_student_by_id(student_id):
    """Fetch a single student record with attendance count, or None."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT s.student_id,
                   s.name,
                   s.email,
                   s.department,
                   s.semester,
                   s.face_label,
                   s.registration_date,
                   COUNT(a.id) AS total_attendance
            FROM students s
            LEFT JOIN attendance a ON a.student_id = s.student_id
            WHERE s.student_id = ?
            GROUP BY s.student_id
            """,
            (student_id,),
        )
        row = cursor.fetchone()
        return dict(row) if row else None


def get_student_label_map():
    """Return mapping of {face_label: (student_id, name)} for LBPH recognition."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT face_label, student_id, name FROM students")
        return {
            row["face_label"]: (row["student_id"], row["name"])
            for row in cursor.fetchall()
        }


def get_students_for_training():
    """Return list of (student_id, face_label) for model training."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT student_id, face_label FROM students")
        return [(row["student_id"], row["face_label"]) for row in cursor.fetchall()]


def delete_student(student_id):
    """Delete a student and their attendance records from SQLite."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM attendance WHERE student_id = ?",
            (student_id,),
        )
        cursor.execute(
            "DELETE FROM students WHERE student_id = ?",
            (student_id,),
        )
        deleted = cursor.rowcount > 0
        conn.commit()
        return deleted


def mark_daily_attendance(student_id):
    """Mark daily attendance once per student per day.

    Uses UNIQUE(student_id, attendance_date) with INSERT OR IGNORE to prevent
    duplicate daily entries atomically.
    """
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR IGNORE INTO attendance
                (student_id, attendance_date, attendance_time, status)
            VALUES (?, ?, ?, 'Present')
            """,
            (student_id, today, current_time),
        )
        was_inserted = cursor.rowcount == 1
        conn.commit()

    if was_inserted:
        return {
            "inserted": True,
            "status": "Attendance Marked Successfully",
            "short_status": "Attendance Marked",
            "date": today,
            "time": current_time,
        }

    # Fetch original marked time for today
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT attendance_date, attendance_time
            FROM attendance
            WHERE student_id = ? AND attendance_date = ?
            """,
            (student_id, today),
        )
        existing = cursor.fetchone()

    return {
        "inserted": False,
        "status": "Already Marked Today",
        "short_status": "Already Marked Today",
        "date": existing["attendance_date"] if existing else today,
        "time": existing["attendance_time"] if existing else current_time,
    }


def get_dashboard_stats():
    """Return dashboard KPI metrics and today's attendance list."""
    today = datetime.now().strftime("%Y-%m-%d")
    with db_session() as conn:
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) AS cnt FROM students")
        total_students = cursor.fetchone()["cnt"]

        cursor.execute(
            """
            SELECT COUNT(DISTINCT student_id) AS cnt
            FROM attendance
            WHERE attendance_date = ?
            """,
            (today,),
        )
        today_present = cursor.fetchone()["cnt"]

        cursor.execute("SELECT COUNT(*) AS cnt FROM attendance")
        total_records = cursor.fetchone()["cnt"]

        cursor.execute(
            """
            SELECT s.student_id,
                   s.name,
                   s.department,
                   a.attendance_date,
                   a.attendance_time,
                   a.status
            FROM attendance a
            JOIN students s ON s.student_id = a.student_id
            WHERE a.attendance_date = ?
            ORDER BY a.attendance_time DESC
            """,
            (today,),
        )
        today_records = [dict(row) for row in cursor.fetchall()]

    today_absent = max(total_students - today_present, 0)
    return {
        "total_students": total_students,
        "today_present": today_present,
        "today_absent": today_absent,
        "total_records": total_records,
        "today_date": today,
        "today_records": today_records,
    }


def get_attendance_records(search="", mode="all", date_filter="", month_filter=""):
    """Query attendance records with optional search, daily, or monthly filters."""
    query = """
        SELECT a.id,
               s.student_id,
               s.name,
               s.department,
               a.attendance_date,
               a.attendance_time,
               a.status
        FROM attendance a
        JOIN students s ON s.student_id = a.student_id
        WHERE 1=1
    """
    params = []

    search = (search or "").strip()
    if search:
        like_term = f"%{search}%"
        query += " AND (s.student_id LIKE ? OR s.name LIKE ?)"
        params.extend([like_term, like_term])

    if mode == "daily" or date_filter:
        target_date = date_filter.strip() if date_filter else datetime.now().strftime("%Y-%m-%d")
        query += " AND a.attendance_date = ?"
        params.append(target_date)
    elif mode == "monthly" or month_filter:
        target_month = month_filter.strip() if month_filter else datetime.now().strftime("%Y-%m")
        query += " AND a.attendance_date LIKE ?"
        params.append(f"{target_month}-%")

    query += " ORDER BY a.attendance_date DESC, a.attendance_time DESC"

    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]


def get_monthly_summary(month_filter="", search=""):
    """Return per-student attendance day counts for a given YYYY-MM month."""
    target_month = month_filter.strip() if month_filter else datetime.now().strftime("%Y-%m")
    query = """
        SELECT s.student_id,
               s.name,
               s.department,
               s.semester,
               COUNT(a.id) AS days_present
        FROM students s
        LEFT JOIN attendance a
          ON a.student_id = s.student_id
         AND a.attendance_date LIKE ?
        WHERE 1=1
    """
    params = [f"{target_month}-%"]

    search = (search or "").strip()
    if search:
        like_term = f"%{search}%"
        query += " AND (s.student_id LIKE ? OR s.name LIKE ?)"
        params.extend([like_term, like_term])

    query += " GROUP BY s.student_id ORDER BY days_present DESC, s.student_id ASC"

    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]
