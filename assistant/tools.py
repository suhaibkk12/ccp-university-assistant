"""Actions that the agent can carry out on its own."""
import sqlite3
from datetime import datetime

from .config import DB_PATH

TUITION = {"BS Computer Science": 6500, "BBA": 5800,
           "BS Mathematics": 4900, "MS Computer Science": 8200}
FIXED_CHARGES = 8000
DEPARTMENTS = ["Accounts Office", "Admissions Office", "Examination Office",
               "Financial Aid Office", "Hostel Office", "IT Help Desk",
               "Library", "Registrar Office"]


def _database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute("CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY, created TEXT,"
               " department TEXT, subject TEXT, details TEXT, status TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS email_drafts (id INTEGER PRIMARY KEY,"
               " created TEXT, recipient TEXT, subject TEXT, body TEXT)")
    return db


def _insert(table, columns, values):
    db = _database()
    try:
        with db:
            marks = ", ".join("?" * (len(values) + 1))
            cur = db.execute(f"INSERT INTO {table} (created, {columns}) VALUES ({marks})",
                             (datetime.now().isoformat(" ", "seconds"), *values))
            return cur.lastrowid
    finally:
        db.close()


def _text(value, name, limit=1000):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be text")
    return value.strip()[:limit]


def _department(value):
    for name in DEPARTMENTS:
        if str(value).strip().lower() == name.lower():
            return name
    raise ValueError("department must be one of: " + ", ".join(DEPARTMENTS))


def calculate_fee(program, credit_hours, scholarship_percent=0):
    match = [p for p in TUITION if p.lower() == str(program).strip().lower()]
    if not match:
        raise ValueError("program must be one of: " + ", ".join(TUITION))
    hours, percent = int(credit_hours), float(scholarship_percent)
    if not 1 <= hours <= 21 or not 0 <= percent <= 100:
        raise ValueError("credit_hours must be 1-21 and scholarship_percent 0-100")
    tuition = TUITION[match[0]] * hours
    discount = round(tuition * percent / 100)
    return (f"Tuition Rs. {tuition:,}. Scholarship Rs. {discount:,}. Fixed charges "
            f"Rs. {FIXED_CHARGES:,}. Total Rs. {tuition - discount + FIXED_CHARGES:,}.")


def create_ticket(department, subject, details):
    department = _department(department)
    number = _insert("tickets", "department, subject, details, status",
                     (department, _text(subject, "subject", 120),
                      _text(details, "details"), "open"))
    return f"Ticket T-{number} created for the {department}."


def draft_email(recipient, subject, body):
    recipient = _department(recipient)
    number = _insert("email_drafts", "recipient, subject, body",
                     (recipient, _text(subject, "subject", 120), _text(body, "body", 3000)))
    return f"Email draft D-{number} to the {recipient} saved. It has not been sent."


def recent(table, limit=20):
    """Rows for the 'Agent actions' tab of the app."""
    if table not in ("tickets", "email_drafts"):
        raise ValueError("Unknown table")
    db = _database()
    try:
        cur = db.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (limit,))
        return [c[0] for c in cur.description], [list(r) for r in cur.fetchall()]
    finally:
        db.close()
