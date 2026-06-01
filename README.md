# BeForma Exercise Recognition API

API-ready version of the BeForma exercise recognition feature for Flutter/mobile integration and Railway deployment.

## What changed from the desktop version

- Removed dependency on desktop webcam UI for backend use.
- Added FastAPI service.
- Added session-based rep counting.
- Added guided mobile mode to reduce confusion between similar exercises.
- Added top-score/margin guard for auto mode.
- Added Dockerfile and railway.json.
- Kept the original MediaPipe + rules engine as the core logic.

## Recommended mobile flow

Use **guided mode** from Flutter:

1. User opens a workout screen and chooses an exercise, e.g. `squat`.
2. Flutter sends camera frames to `/api/v1/analyze-frame` with `selected_exercise: "squat"`.
3. API locks counting to the selected exercise and uses auto-classifier scores only for confidence and warnings.

This reduces exercise mixing much more than pure auto-detection.

## Supported exercises

- squat
- push_up
- bicep_curl
- shoulder_press
- jumping_jack
- lateral_raise
- plank
- lunges
- sit_up
- tricep_dip

## Run locally

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/health
```

## API endpoints

### Health

```http
GET /health
```

### Supported exercises

```http
GET /api/v1/exercises
```

### Analyze one frame

```http
POST /api/v1/analyze-frame
```

Request:

```json
{
  "session_id": "user-123-workout-1",
  "image_base64": "<base64 jpg/png>",
  "selected_exercise": "squat",
  "mode": "guided",
  "return_annotated": false
}
```

Response:

```json
{
  "session_id": "user-123-workout-1",
  "ok": true,
  "message": "Frame analyzed successfully.",
  "mode": "guided",
  "exercise": "squat",
  "display_name": "Squat",
  "reps": 3,
  "hold_seconds": 0.0,
  "quality": 82,
  "confidence": 0.71,
  "view": "front",
  "side": "right",
  "tips": ["Keep your core tight and balance your weight through the mid-foot."],
  "counted": true,
  "pose_detected": true,
  "confusion_warning": null,
  "top_scores": {"squat": 0.71, "lunges": 0.49},
  "annotated_image_base64": null
}
```

### Reset session

```http
POST /api/v1/reset-session
```

```json
{
  "session_id": "user-123-workout-1"
}
```

## Flutter integration notes

- Send frames at 3-8 FPS, not 30 FPS, to reduce server load.
- Resize frames before upload, e.g. width 480-640 px.
- Use `mode: "guided"` and always send `selected_exercise`.
- Keep one `session_id` during the workout set.
- Call `/api/v1/reset-session` when the user starts a new set.
- Use `return_annotated: false` in production unless you need visual debugging.

## Deploy on Railway

The repo includes:

- `Dockerfile`
- `railway.json`
- `/health` health check
- `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

Suggested Git flow:

```bash
git init
git add .
git commit -m "Add BeForma exercise recognition FastAPI service"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Then connect the GitHub repo to Railway and deploy using the included Dockerfile.

## Accuracy improvement plan

This package improves confusion at API/runtime level, but real accuracy still needs labeled data.

Recommended next step:

1. Collect frame/sequence JSON per exercise.
2. Manually label samples into `dataset/<exercise_name>/*.json`.
3. Run:

```bash
python scripts/evaluate_exercise_accuracy.py --dataset dataset
```

4. Use the report to tune thresholds and eventually train a lightweight sequence model.

## Important limitation

This is not a neural network classifier yet. It is a MediaPipe pose + handcrafted scoring + temporal gating system. It can be shipped as a prototype/MVP API, but production-level accuracy requires a labeled dataset and evaluation report.
