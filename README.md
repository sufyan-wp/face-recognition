# 🎓 FaceAttend — School Attendance System

A **local** face detection & recognition attendance system using:
- **Flask** (Python web server)
- **OpenCV** (Haar Cascade face detection + LBPH recognition)
- **No cloud required** — everything runs on your machine

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install flask numpy opencv-python Pillow
```

### 2. Start the server
```bash
python app.py
```

### 3. Open your browser
```
http://localhost:5000
```

---

## 📋 Workflow

### Step 1 — Register Students
- Go to **Register Student**
- Enter student ID, name, and class
- Click **Add Student**
- Camera opens automatically — capture **20+ face samples** per student
  - Use Auto capture for speed
  - Vary angles slightly for better accuracy

### Step 2 — Train the Model
- Go to **Train Model**
- Click **Train Now**
- Wait for confirmation (usually takes a few seconds)
- Re-train anytime you add new students

### Step 3 — Take Attendance
- Go to **Take Attendance**
- Set the date (defaults to today)
- Click **Start Camera**
- Enable **Auto-scan** to mark attendance automatically every 3 seconds
- Or click **Scan Now** manually
- Green box = recognized student, Red box = unknown face

### Step 4 — View & Export Records
- Go to **Records**
- Filter by date
- Export as **CSV** for reporting

---

## 🛠 Configuration

In `app.py`, adjust:
```python
CONFIDENCE_THRESHOLD = 80  # lower = stricter matching (default 80)
```

---

## 📁 File Structure
```
attendance_system/
├── app.py              ← Flask server (run this)
├── requirements.txt    ← Dependencies
├── README.md
├── static/
│   └── index.html      ← Web UI
├── students/           ← Face images per student
│   └── S001/
│       ├── 000.jpg
│       └── 001.jpg ...
├── models/
│   ├── lbph_model.xml  ← Trained model
│   └── labels.pkl      ← Label map
└── data/
    ├── students.json   ← Student registry
    └── attendance.json ← Attendance records
```

---

## 💡 Tips for Accuracy
- **20–30 samples** per student is ideal
- Good **lighting** dramatically improves recognition
- Capture samples from slightly **different angles**
- Re-train after adding new students
- Lower `CONFIDENCE_THRESHOLD` if getting false positives

---

## 🔧 Troubleshooting

| Issue | Fix |
|-------|-----|
| Camera not opening | Allow camera access in browser |
| "No face detected" | Improve lighting, move closer |
| Wrong student recognized | Add more samples, re-train |
| "Model not trained" | Register students then click Train |
