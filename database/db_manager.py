import sqlite3
import os
import hashlib
import secrets
from datetime import datetime

# Define database path
DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DB_DIR, "chatbot.db")

def get_connection():
    """Returns a SQLite connection with dict-like row formatting."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    # Enable Foreign Keys
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    """Initializes SQLite schema for the PDF Chatbot application."""
    os.makedirs(DB_DIR, exist_ok=True)
    conn = get_connection()
    cursor = conn.cursor()

    # 1. Users Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 2. PDFs Metadata Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS pdfs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        filename TEXT NOT NULL,
        file_path TEXT NOT NULL,
        file_size INTEGER NOT NULL,
        upload_date TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    """)

    # 3. Chats History Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        pdf_id INTEGER,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
        FOREIGN KEY (pdf_id) REFERENCES pdfs(id) ON DELETE SET NULL
    );
    """)

    conn.commit()
    conn.close()

# --- PASSWORD HASHING UTILITIES (PBKDF2 Standard Library) ---

def hash_password(password: str) -> str:
    """Hashes a password securely using PBKDF2-HMAC-SHA256 from standard library."""
    salt = secrets.token_hex(16)
    iterations = 100000
    key = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt.encode('utf-8'),
        iterations
    )
    return f"pbkdf2_sha256${iterations}${salt}${key.hex()}"

def verify_password(password: str, stored_hash: str) -> bool:
    """Verifies a plain password matches the securely stored hash."""
    try:
        parts = stored_hash.split('$')
        if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
            return False
        iterations = int(parts[1])
        salt = parts[2]
        stored_key = parts[3]
        
        key = hashlib.pbkdf2_hmac(
            'sha256',
            password.encode('utf-8'),
            salt.encode('utf-8'),
            iterations
        )
        return secrets.compare_digest(key.hex(), stored_key)
    except Exception:
        return False

# --- AUTHENTICATION MODULE ---

def register_user(username: str, password: str) -> tuple[bool, str]:
    """Registers a new user in the database. Returns (success, message)."""
    username = username.strip()
    if not username or not password:
        return False, "Username and password cannot be empty."
    
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        pwd_hash = hash_password(password)
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?);",
            (username, pwd_hash)
        )
        conn.commit()
        return True, "User successfully registered!"
    except sqlite3.IntegrityError:
        return False, "Username already exists. Please choose another."
    except Exception as e:
        return False, f"Registration failed: {str(e)}"
    finally:
        conn.close()

def login_user(username: str, password: str) -> tuple[dict | None, str]:
    """Validates login credentials. Returns (user_dict, message) or (None, message)."""
    username = username.strip()
    if not username or not password:
        return None, "Please fill out both username and password."
    
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT * FROM users WHERE username = ?;", (username,))
        row = cursor.fetchone()
        if not row:
            return None, "Invalid username or password."
            
        user_dict = dict(row)
        if verify_password(password, user_dict["password_hash"]):
            # Do not return the hashed password in session state
            del user_dict["password_hash"]
            return user_dict, "Login successful!"
        else:
            return None, "Invalid username or password."
    except Exception as e:
        return None, f"Database error: {str(e)}"
    finally:
        conn.close()

# --- PDF METADATA TRACKING ---

def add_pdf(user_id: int, filename: str, file_path: str, file_size: int) -> int | None:
    """Logs a newly uploaded PDF into database and returns its primary key ID."""
    conn = get_connection()
    cursor = conn.cursor()
    pdf_id = None
    try:
        cursor.execute(
            "INSERT INTO pdfs (user_id, filename, file_path, file_size) VALUES (?, ?, ?, ?);",
            (user_id, filename, file_path, file_size)
        )
        conn.commit()
        pdf_id = cursor.lastrowid
    except Exception as e:
        print(f"[DB ERROR] add_pdf: {e}")
    finally:
        conn.close()
    return pdf_id

def get_user_pdfs(user_id: int) -> list[dict]:
    """Retrieves all registered PDFs uploaded by a specific user."""
    conn = get_connection()
    cursor = conn.cursor()
    pdfs = []
    try:
        cursor.execute("SELECT * FROM pdfs WHERE user_id = ? ORDER BY upload_date DESC;", (user_id,))
        pdfs = [dict(row) for row in cursor.fetchall()]
    except Exception as e:
        print(f"[DB ERROR] get_user_pdfs: {e}")
    finally:
        conn.close()
    return pdfs

def get_pdf_by_id(pdf_id: int) -> dict | None:
    """Retrieves a specific PDF details by database ID."""
    conn = get_connection()
    cursor = conn.cursor()
    pdf = None
    try:
        cursor.execute("SELECT * FROM pdfs WHERE id = ?;", (pdf_id,))
        row = cursor.fetchone()
        if row:
            pdf = dict(row)
    except Exception as e:
        print(f"[DB ERROR] get_pdf_by_id: {e}")
    finally:
        conn.close()
    return pdf

# --- CHAT HISTORY STORAGE ---

def add_chat(user_id: int, pdf_id: int | None, question: str, answer: str) -> bool:
    """Appends a user QA interaction to the chat history database."""
    conn = get_connection()
    cursor = conn.cursor()
    success = False
    try:
        cursor.execute(
            "INSERT INTO chats (user_id, pdf_id, question, answer) VALUES (?, ?, ?, ?);",
            (user_id, pdf_id, question, answer)
        )
        conn.commit()
        success = True
    except Exception as e:
        print(f"[DB ERROR] add_chat: {e}")
    finally:
        conn.close()
    return success

def get_chat_history(user_id: int, pdf_id: int | None = None) -> list[dict]:
    """
    Fetches the conversation log. 
    If pdf_id is specified, gets the history scoped to that document.
    Otherwise, returns general conversation history.
    """
    conn = get_connection()
    cursor = conn.cursor()
    chats = []
    try:
        if pdf_id is not None:
            cursor.execute(
                "SELECT * FROM chats WHERE user_id = ? AND pdf_id = ? ORDER BY timestamp ASC;",
                (user_id, pdf_id)
            )
        else:
            cursor.execute(
                "SELECT * FROM chats WHERE user_id = ? AND pdf_id IS NULL ORDER BY timestamp ASC;",
                (user_id,)
            )
        chats = [dict(row) for row in cursor.fetchall()]
    except Exception as e:
        print(f"[DB ERROR] get_chat_history: {e}")
    finally:
        conn.close()
    return chats

def clear_chat_history(user_id: int, pdf_id: int | None = None) -> bool:
    """Deletes conversation history scoped to a PDF or general chat."""
    conn = get_connection()
    cursor = conn.cursor()
    success = False
    try:
        if pdf_id is not None:
            cursor.execute(
                "DELETE FROM chats WHERE user_id = ? AND pdf_id = ?;",
                (user_id, pdf_id)
            )
        else:
            cursor.execute(
                "DELETE FROM chats WHERE user_id = ? AND pdf_id IS NULL;",
                (user_id,)
            )
        conn.commit()
        success = True
    except Exception as e:
        print(f"[DB ERROR] clear_chat_history: {e}")
    finally:
        conn.close()
    return success

# Initialize database schema immediately when imported or executed
init_db()
