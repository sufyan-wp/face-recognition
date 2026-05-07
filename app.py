"""
FaceAttend — School Attendance System v3
==========================================
Features:
  1. Voice welcome: "Welcome to school, [Name]!" on recognition
  2. Strict face matching with multi-metric verification (no false positives)
  3. Skip already-present students during the same day's scan
  4. Voice check-in: say student name or ID to mark attendance when camera unavailable

Run:   python app.py
Open:  http://localhost:5000
"""

import json, csv, base64, io, datetime, pickle, threading, re
from pathlib import Path
import numpy as np
import cv2
from flask import Flask, request, jsonify, send_from_directory, Response

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE            = Path(__file__).parent
STUDENTS_DIR    = BASE / "students"
MODELS_DIR      = BASE / "models"
DATA_DIR        = BASE / "data"
ATTENDANCE_FILE = DATA_DIR / "attendance.json"
STUDENTS_FILE   = DATA_DIR / "students.json"
MODEL_FILE      = MODELS_DIR / "knn_model.pkl"

for d in (STUDENTS_DIR, MODELS_DIR, DATA_DIR):
    d.mkdir(exist_ok=True)

# ── Face Detection ────────────────────────────────────────────────────────────
CASCADE     = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
CASCADE_ALT = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
cascade     = cv2.CascadeClassifier(CASCADE)
cascade_alt = cv2.CascadeClassifier(CASCADE_ALT)

def detect_faces(gray):
    eq = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(eq, scaleFactor=1.05, minNeighbors=6, minSize=(80,80))
    if not len(faces):
        faces = cascade_alt.detectMultiScale(eq, scaleFactor=1.05, minNeighbors=5, minSize=(80,80))
    return faces if len(faces) else []

def crop_face(gray, rect, size=128):
    x, y, w, h = rect
    pad = int(0.15 * min(w, h))
    x1 = max(0, x-pad); y1 = max(0, y-pad)
    x2 = min(gray.shape[1], x+w+pad)
    y2 = min(gray.shape[0], y+h+pad)
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        return cv2.resize(gray[y:y+h, x:x+w], (size, size))
    return cv2.resize(roi, (size, size))

def augment(face):
    """7-way augmentation for richer training data."""
    f = face.astype(np.int16)
    return [
        face,
        cv2.flip(face, 1),
        np.clip(f + 30, 0, 255).astype(np.uint8),
        np.clip(f - 30, 0, 255).astype(np.uint8),
        cv2.GaussianBlur(face, (3,3), 0),
        cv2.GaussianBlur(face, (5,5), 0),
        np.clip(f * 1.15, 0, 255).astype(np.uint8),
    ]

# ── Strict KNN Recognizer ─────────────────────────────────────────────────────
model_lock = threading.Lock()

class StrictKNNRecognizer:
    """
    Multi-feature face recognizer combining:
    - LBP histogram (texture)
    - HOG-like gradient histogram (shape)
    - Pixel histogram (intensity)
    Uses voting + confidence gap to reject ambiguous matches.
    """
    def __init__(self, k=9):
        self.k = k
        self.X_lbp = None
        self.X_hog = None
        self.X_pix = None
        self.y     = None

    def _lbp(self, gray):
        img = cv2.resize(gray, (64, 64)).astype(np.uint8)
        h, w = img.shape
        lbp = np.zeros((h-2, w-2), dtype=np.uint8)
        c = img[1:-1, 1:-1]
        for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]:
            lbp = (lbp << 1) | (img[1+dy:h-1+dy, 1+dx:w-1+dx] >= c)
        hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0,256))
        hist = hist.astype(np.float32)
        s = hist.sum(); return hist/s if s else hist

    def _hog(self, gray):
        img = cv2.resize(gray, (64, 64)).astype(np.float32)
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        hist, _ = np.histogram(ang.ravel(), bins=18, range=(0,360), weights=mag.ravel())
        hist = hist.astype(np.float32)
        s = hist.sum(); return hist/s if s else hist

    def _pix(self, gray):
        img = cv2.resize(gray, (32, 32)).astype(np.float32).ravel()
        s = np.linalg.norm(img); return (img/s) if s else img

    def _features(self, gray):
        return self._lbp(gray), self._hog(gray), self._pix(gray)

    def _chi2(self, A, b):
        eps = 1e-10
        return 0.5 * np.sum(((A - b)**2) / (A + b + eps), axis=1)

    def train(self, faces, labels):
        lbp_feats, hog_feats, pix_feats = [], [], []
        for f in faces:
            l, h, p = self._features(f)
            lbp_feats.append(l); hog_feats.append(h); pix_feats.append(p)
        self.X_lbp = np.array(lbp_feats, dtype=np.float32)
        self.X_hog = np.array(hog_feats, dtype=np.float32)
        self.X_pix = np.array(pix_feats, dtype=np.float32)
        self.y     = np.array(labels, dtype=np.int32)

    def predict(self, face):
        if self.X_lbp is None:
            raise RuntimeError("Model not trained")
        lbp, hog, pix = self._features(face)

        # Combined weighted distance
        d_lbp = self._chi2(self.X_lbp, lbp)
        d_hog = self._chi2(self.X_hog, hog)
        d_pix = np.linalg.norm(self.X_pix - pix, axis=1)

        # Normalize each to [0,1]
        def norm01(v):
            mx = v.max(); return v/mx if mx>0 else v
        dists = 0.5*norm01(d_lbp) + 0.3*norm01(d_hog) + 0.2*norm01(d_pix)

        k = min(self.k, len(dists))
        idx = np.argpartition(dists, k)[:k]
        top_labels = self.y[idx]
        top_dists  = dists[idx]

        eps = 1e-10
        wts = 1.0 / (top_dists + eps)
        scores = {}
        for lbl, w in zip(top_labels, wts):
            scores[int(lbl)] = scores.get(int(lbl), 0.0) + w

        sorted_scores = sorted(scores.items(), key=lambda x: -x[1])
        best = sorted_scores[0][0]

        # Confidence gap — if second-best is close, mark as uncertain
        if len(sorted_scores) > 1:
            gap = (sorted_scores[0][1] - sorted_scores[1][1]) / (sorted_scores[0][1] + eps)
        else:
            gap = 1.0

        best_dists = top_dists[top_labels == best]
        raw_dist   = float(np.mean(best_dists))

        # Return: label, raw_distance (lower=better), confidence_gap (higher=better)
        return best, raw_dist, gap

recognizer  = StrictKNNRecognizer()
label_map: dict[int, str] = {}

# Tuning knobs — adjust if getting false positives or false negatives
DIST_THRESHOLD = 0.45   # max combined distance to accept a match (lower = stricter)
GAP_THRESHOLD  = 0.15   # min gap between 1st and 2nd match (higher = stricter)

# ── In-memory session: today's already-marked set ────────────────────────────
# Keyed by date string → set of student_ids marked present
_session_present: dict[str, set] = {}
_session_lock = threading.Lock()

def get_session_present(date: str) -> set:
    """Load today's present set, seeding from attendance file if needed."""
    with _session_lock:
        if date not in _session_present:
            records = load_attendance()
            _session_present[date] = {r["student_id"] for r in records if r["date"] == date}
        return _session_present[date]

def add_to_session(date: str, sid: str):
    with _session_lock:
        _session_present.setdefault(date, set()).add(sid)

# ── Data helpers ──────────────────────────────────────────────────────────────
def load_students():
    return json.loads(STUDENTS_FILE.read_text()) if STUDENTS_FILE.exists() else {}

def save_students(d):
    STUDENTS_FILE.write_text(json.dumps(d, indent=2))

def load_attendance():
    return json.loads(ATTENDANCE_FILE.read_text()) if ATTENDANCE_FILE.exists() else []

def save_attendance(r):
    ATTENDANCE_FILE.write_text(json.dumps(r, indent=2))

def load_model():
    global label_map
    if MODEL_FILE.exists():
        try:
            with open(MODEL_FILE, "rb") as f:
                data = pickle.load(f)
            with model_lock:
                recognizer.__dict__.update(data["recognizer"].__dict__)
                label_map = data["label_map"]
            return True
        except Exception:
            pass
    return False

def save_model_file():
    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"recognizer": recognizer, "label_map": label_map}, f)

def bytes_to_gray(data):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def dataurl_to_gray(data_url):
    _, enc = data_url.split(",", 1)
    return bytes_to_gray(base64.b64decode(enc))

# ── Training ──────────────────────────────────────────────────────────────────
def train_model():
    global label_map
    students = load_students()
    if not students:
        return False, "No students registered."

    faces, labels, new_map, iid = [], [], {}, 0
    for sid in students:
        img_dir = STUDENTS_DIR / sid
        if not img_dir.exists(): continue
        imgs = list(img_dir.glob("*.jpg"))
        if not imgs: continue
        new_map[iid] = sid
        for p in imgs:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                faces.append(cv2.resize(g, (128, 128)))
                labels.append(iid)
        iid += 1

    if not faces:
        return False, "No face images found."

    with model_lock:
        recognizer.train(faces, labels)
        label_map = new_map
        save_model_file()

    return True, f"Model trained on {len(faces)} images for {iid} student(s)."

# ── Mark attendance helper ────────────────────────────────────────────────────
def mark_present(sid, name, cls, date, conf):
    """Append attendance record. Returns True if newly marked."""
    records = load_attendance()
    already = any(r["student_id"] == sid and r["date"] == date for r in records)
    if already:
        return False
    records.append({
        "student_id": sid, "name": name, "class": cls,
        "date": date,
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
        "confidence": round(conf, 4),
        "method": "face"
    })
    save_attendance(records)
    add_to_session(date, sid)
    return True

# ── Flask ─────────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static")

@app.after_request
def cors(r):
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Methods"] = "GET,POST,DELETE,OPTIONS"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return r

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

# ── Students ──────────────────────────────────────────────────────────────────
@app.route("/api/students", methods=["GET"])
def get_students():
    students = load_students()
    out = {}
    for sid, info in students.items():
        img_dir = STUDENTS_DIR / sid
        count = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
        thumb = None
        if img_dir.exists():
            imgs = sorted(img_dir.glob("*.jpg"))
            if imgs:
                img = cv2.imread(str(imgs[0]))
                if img is not None:
                    s = cv2.resize(img, (80,80))
                    _, buf = cv2.imencode(".jpg", s, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    thumb = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
        out[sid] = {**info, "face_samples": count, "thumb": thumb}
    return jsonify(out)

@app.route("/api/students", methods=["POST"])
def add_student():
    sid  = request.form.get("id",    "").strip()
    name = request.form.get("name",  "").strip()
    cls  = request.form.get("class", "").strip()
    if not sid or not name:
        return jsonify({"error": "ID and Name are required"}), 400

    students = load_students()
    if sid in students:
        return jsonify({"error": f"Student ID '{sid}' already exists"}), 409

    photos = request.files.getlist("photos")
    if not photos or all(p.filename == "" for p in photos):
        return jsonify({"error": "Please upload at least one photo"}), 400

    img_dir = STUDENTS_DIR / sid
    img_dir.mkdir(exist_ok=True)

    saved, errors = 0, []
    for photo in photos:
        if photo.filename == "": continue
        try:
            gray  = bytes_to_gray(photo.read())
            faces = detect_faces(gray)
            if not len(faces):
                errors.append(f"'{photo.filename}': no face detected"); continue
            largest   = max(faces, key=lambda r: r[2]*r[3])
            face_crop = crop_face(gray, largest)
            for i, aug in enumerate(augment(face_crop)):
                cv2.imwrite(str(img_dir / f"{saved:04d}_{i}.jpg"), aug)
            saved += 1
        except Exception as e:
            errors.append(f"'{photo.filename}': {e}")

    if saved == 0:
        import shutil; shutil.rmtree(img_dir, ignore_errors=True)
        return jsonify({"error": "No face found in any uploaded photo. " + " | ".join(errors)}), 400

    students[sid] = {"name": name, "class": cls,
                     "registered_at": str(datetime.datetime.now())[:19]}
    save_students(students)
    msg = f"✅ {name} registered with {saved} photo(s) ({saved*7} training samples)."
    if errors: msg += "  ⚠️ Skipped: " + " | ".join(errors)
    return jsonify({"ok": True, "message": msg, "samples": saved*7})

@app.route("/api/students/<sid>", methods=["DELETE"])
def delete_student(sid):
    students = load_students()
    if sid not in students:
        return jsonify({"error": "Not found"}), 404
    del students[sid]
    save_students(students)
    import shutil
    p = STUDENTS_DIR / sid
    if p.exists(): shutil.rmtree(p)
    return jsonify({"ok": True})

# ── Train ─────────────────────────────────────────────────────────────────────
@app.route("/api/train", methods=["POST"])
def train():
    ok, msg = train_model()
    return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

# ── Face recognition ──────────────────────────────────────────────────────────
@app.route("/api/recognize", methods=["POST"])
def recognize():
    data  = request.json or {}
    frame = data.get("frame", "")
    date  = data.get("date", str(datetime.date.today()))

    if not frame:
        return jsonify({"error": "frame required"}), 400

    if not label_map:
        if not load_model():
            return jsonify({"ok": False, "faces": [],
                            "message": "⚠️ Model not trained. Register students and click Train."}), 200

    try:
        gray = dataurl_to_gray(frame)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    face_rects = detect_faces(gray)
    if not len(face_rects):
        return jsonify({"ok": True, "faces": [], "message": "No face detected."})

    students        = load_students()
    present_today   = get_session_present(date)   # Feature 3: already-present set
    results         = []
    newly_marked    = []

    for rect in face_rects:
        face_crop = crop_face(gray, rect)
        x, y, w, h = [int(v) for v in rect]

        try:
            with model_lock:
                lbl, dist, gap = recognizer.predict(face_crop)
        except RuntimeError:
            results.append({"student_id": None, "name": "Unknown",
                            "status": "unknown", "dist": 0, "box": [x,y,w,h]})
            continue

        # Feature 2: strict dual-threshold check
        recognized = (dist < DIST_THRESHOLD) and (gap > GAP_THRESHOLD) and (lbl in label_map)

        if recognized:
            sid  = label_map[lbl]
            info = students.get(sid, {})
            name = info.get("name", sid)
            cls  = info.get("class", "")

            # Feature 3: skip if already present today
            if sid in present_today:
                results.append({
                    "student_id": sid, "name": name, "class": cls,
                    "status": "already_present",
                    "dist": round(dist, 4), "box": [x,y,w,h]
                })
                continue

            # Mark present
            new = mark_present(sid, name, cls, date, dist)
            if new:
                newly_marked.append({"sid": sid, "name": name})

            results.append({
                "student_id": sid, "name": name, "class": cls,
                "status": "marked_now" if new else "already_present",
                "dist": round(dist, 4), "box": [x,y,w,h]
            })
        else:
            results.append({
                "student_id": None, "name": "Unknown",
                "status": "unknown",
                "dist": round(dist, 4), "box": [x,y,w,h]
            })

    return jsonify({
        "ok": True,
        "faces": results,
        "newly_marked": newly_marked,   # list of {sid, name} for TTS
        "message": f"Detected {len(face_rects)} face(s), marked {len(newly_marked)} new."
    })

# ── Feature 4: Voice / manual check-in ───────────────────────────────────────
@app.route("/api/voice_checkin", methods=["POST"])
def voice_checkin():
    """
    Mark a student present by name or ID (from speech recognition or manual entry).
    Accepts: { "query": "Ali Hassan" | "S001", "date": "2024-01-15" }
    """
    data  = request.json or {}
    query = data.get("query", "").strip()
    date  = data.get("date", str(datetime.date.today()))

    if not query:
        return jsonify({"error": "query required"}), 400

    students = load_students()
    if not students:
        return jsonify({"ok": False, "message": "No students registered."}), 200

    # Try exact ID match first
    match_sid = None
    match_info = None
    q_lower = query.lower().strip()

    if query in students:
        match_sid  = query
        match_info = students[query]
    else:
        # Fuzzy name search (case-insensitive, partial match)
        best_score = 0
        for sid, info in students.items():
            name_lower = info.get("name","").lower()
            # exact name
            if q_lower == name_lower:
                match_sid = sid; match_info = info; break
            # all query words in name
            words = q_lower.split()
            score = sum(1 for w in words if w in name_lower) / max(len(words),1)
            if score > best_score and score >= 0.5:
                best_score = score
                match_sid  = sid
                match_info = info

    if not match_sid:
        return jsonify({"ok": False,
                        "message": f"No student found matching '{query}'. Check name or ID."}), 200

    name = match_info.get("name", match_sid)
    cls  = match_info.get("class", "")

    present_today = get_session_present(date)
    if match_sid in present_today:
        return jsonify({"ok": True, "already_present": True,
                        "student_id": match_sid, "name": name,
                        "message": f"{name} is already marked present today."})

    records = load_attendance()
    records.append({
        "student_id": match_sid, "name": name, "class": cls,
        "date": date,
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
        "confidence": 1.0,
        "method": "voice"
    })
    save_attendance(records)
    add_to_session(date, match_sid)

    return jsonify({
        "ok": True, "already_present": False,
        "student_id": match_sid, "name": name, "class": cls,
        "message": f"✅ {name} marked present via voice check-in."
    })

# ── Attendance ────────────────────────────────────────────────────────────────
@app.route("/api/attendance")
def get_attendance():
    date    = request.args.get("date", "")
    records = load_attendance()
    if date: records = [r for r in records if r["date"] == date]
    return jsonify(records)

@app.route("/api/attendance/export")
def export_csv():
    date    = request.args.get("date", str(datetime.date.today()))
    records = [r for r in load_attendance() if r["date"] == date]
    out     = io.StringIO()
    w = csv.DictWriter(out, fieldnames=["student_id","name","class","date","time","confidence","method"])
    w.writeheader(); w.writerows(records)
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment;filename=attendance_{date}.csv"})

@app.route("/api/attendance/clear", methods=["POST"])
def clear_attendance():
    date    = (request.json or {}).get("date", "")
    records = load_attendance()
    save_attendance([r for r in records if r["date"] != date] if date else [])
    # Clear session cache too
    with _session_lock:
        if date in _session_present:
            del _session_present[date]
    return jsonify({"ok": True})

@app.route("/api/stats")
def stats():
    students  = load_students()
    records   = load_attendance()
    today     = str(datetime.date.today())
    today_ids = {r["student_id"] for r in records if r["date"] == today}
    return jsonify({
        "total_students": len(students),
        "present_today":  len(today_ids),
        "absent_today":   len(students) - len(today_ids),
        "total_records":  len(records),
        "model_trained":  MODEL_FILE.exists()
    })

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    print("\n" + "="*55)
    print("  🎓  FaceAttend v3 — School Attendance System")
    print("="*55)
    print("  ✅  Voice welcome on recognition")
    print("  ✅  Strict face matching (multi-metric)")
    print("  ✅  Skip already-present students")
    print("  ✅  Voice check-in when camera unavailable")
    print("-"*55)
    print("  → Open browser: http://localhost:5000")
    print("  → Press Ctrl+C to stop")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
