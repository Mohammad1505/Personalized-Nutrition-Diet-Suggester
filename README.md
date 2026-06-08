# NutriPlan — Personalised Nutrition & Diet Suggester
## Complete Project Setup Guide for VS Code

---

## 📁 Project Folder Structure

```
nutriplan/
│
├── app.py                          ← Flask backend (main server)
├── requirements.txt                ← Python dependencies
├── test_api.py                     ← API test script
├── README.md                       ← This file
│
├── data/
│   ├── INDB_2024_Complete.xlsx     ← Original enhanced dataset
│   └── INDB_2024_ML_Labelled.csv  ← ML-labelled dataset (from Colab)
│
├── models/
│   ├── best_model.pkl              ← Trained ML model (from Colab)
│   ├── scaler.pkl                  ← Feature scaler (from Colab)
│   └── config.pkl                  ← Feature/label config (from Colab)
│
└── static/
    └── index.html                  ← Frontend UI
```

---

## 🔧 Step-by-Step Setup in VS Code

### STEP 1 — Install Python & VS Code Extensions

1. Install Python 3.10+ from https://python.org
2. Open VS Code
3. Install these VS Code Extensions (Ctrl+Shift+X):
   - **Python** (by Microsoft) — required
   - **Pylance** — code intelligence
   - **REST Client** — test APIs inside VS Code (optional)
   - **Thunder Client** — GUI API testing (optional)

---

### STEP 2 — Create Project Folder

Open VS Code Terminal (Ctrl+` ) and run:

```bash
# Create project folder
mkdir nutriplan
cd nutriplan

# Create subfolders
mkdir data models static

# Open in VS Code
code .
```

---

### STEP 3 — Copy Your Files

Put each file in the correct folder:

| File | Where to put it |
|------|----------------|
| `app.py` | `nutriplan/` (root) |
| `requirements.txt` | `nutriplan/` (root) |
| `test_api.py` | `nutriplan/` (root) |
| `index.html` | `nutriplan/static/` |
| `INDB_2024_Complete.xlsx` | `nutriplan/data/` |
| `INDB_2024_ML_Labelled.csv` | `nutriplan/data/` |
| `best_model.pkl` | `nutriplan/models/` |
| `scaler.pkl` | `nutriplan/models/` |
| `config.pkl` | `nutriplan/models/` |

> 📌 **The .pkl files come from Google Colab** — after running the ML pipeline,
> download them from Colab using the files.download() calls in Step 8.

---

### STEP 4 — Create Virtual Environment

In VS Code Terminal:

```bash
# Create virtual environment
python -m venv venv

# Activate it:
# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate

# You should see (venv) in your terminal prompt
```

---

### STEP 5 — Install Dependencies

```bash
pip install -r requirements.txt
```

Wait for all packages to install. This installs Flask, pandas, scikit-learn, XGBoost, LightGBM etc.

---

### STEP 6 — Export ML Dataset from Colab

After running all 10 steps in Google Colab, download these files:

```python
# Run this in Colab after Step 8:
from google.colab import files
files.download('models/best_model.pkl')
files.download('models/scaler.pkl')
files.download('models/config.pkl')
files.download('INDB_2024_ML_Labelled.csv')
```

Place them in `nutriplan/models/` and `nutriplan/data/` respectively.

---

### STEP 7 — Run the Flask Server

```bash
# Make sure venv is active, then:
python app.py
```

You should see:

```
=======================================================
  NutriPlan Backend Starting...
=======================================================
  Dataset : 1014 foods loaded
  Model   : ✅ Random Forest (or whichever was best)
  URL     : http://127.0.0.1:5000
=======================================================
```

---

### STEP 8 — Open the Frontend

**Option A (Recommended) — Through Flask:**
Open your browser and go to:
```
http://127.0.0.1:5000
```

**Option B — Standalone HTML (no backend needed):**
Open `nutrition_diet.html` directly in any browser. This uses the built-in JS logic and works without Flask.

---

### STEP 9 — Test the Backend API

Open a **new terminal tab** (keep Flask running in the first one):

```bash
# Activate venv
venv\Scripts\activate    # Windows
source venv/bin/activate # Mac/Linux

# Run tests
python test_api.py
```

Or test manually with curl:

```bash
# Health check
curl http://127.0.0.1:5000/api/health

# Recommend diet
curl -X POST http://127.0.0.1:5000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{"weight":65,"height":165,"age":28,"gender":"female","goal":"loss","type":"veg","disease":"diabetes","activity":3,"meals":5,"salt":"low","sugar":"low","allergies":[],"dislikes":[]}'

# Search food
curl "http://127.0.0.1:5000/api/search?q=dal"
```

---

## 🌐 API Reference

### GET /api/health
Returns server status.

```json
{
  "status": "ok",
  "model_loaded": true,
  "dataset_size": 1014,
  "mode": "ML"
}
```

### POST /api/recommend
Main diet plan endpoint.

**Request Body:**
```json
{
  "weight":    65,
  "height":    165,
  "age":       28,
  "gender":    "female",
  "goal":      "loss",
  "type":      "veg",
  "disease":   "diabetes",
  "disease2":  "none",
  "activity":  3,
  "meals":     5,
  "salt":      "low",
  "sugar":     "low",
  "oil":       "olive",
  "allergies": ["dairy"],
  "dislikes":  ["bitter gourd"]
}
```

**Response:**
```json
{
  "bmi": 23.9,
  "bmi_category": "Normal Weight",
  "kcal_target": 1650,
  "water_l": 2.1,
  "macros": { "protein_g": 78, "fat_g": 51, "carb_g": 186, "fibre_g": 35 },
  "week_plan": {
    "Monday": {
      "Breakfast": [
        {
          "name": "Oatmeal Porridge",
          "serving": 280,
          "unit": "bowl",
          "nutrients": {
            "kcal": 190.4,
            "protein": 6.7,
            "fat": 3.4,
            "carbs": 33.6,
            "per1g": { "kcal": 0.0680, "protein": 0.0240 }
          }
        }
      ]
    }
  },
  "dos":   ["Eat low GI foods", "..."],
  "donts": ["Avoid white rice", "..."],
  "tips":  ["Walk after meals", "..."],
  "model_used": "Random Forest"
}
```

### GET /api/search?q=dal
Search food by name.

---

## ⚠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: flask` | Run `pip install -r requirements.txt` with venv active |
| `Model not found — running rule-based` | Download .pkl files from Colab and place in `models/` |
| `Port 5000 already in use` | Change port in app.py: `app.run(port=5001)` |
| Frontend shows blank page | Check browser console (F12), ensure Flask is running |
| CORS error in browser | flask-cors is installed — check requirements.txt install succeeded |
| `Dataset error` | Ensure `INDB_2024_ML_Labelled.csv` is in `data/` folder |

---

## 🧪 How ML Model is Used

```
User fills form
      ↓
Frontend sends POST /api/recommend
      ↓
Flask receives JSON, validates inputs
      ↓
Calculates BMI, TDEE, calorie target, macros
      ↓
filter_foods() → filters dataset by:
  - food type (veg/nonveg/vegan)
  - disease label column (rule-based)
  - ML model prediction (if model loaded)
  - salt/sugar limits
  - allergy exclusions
  - dislikes exclusion
      ↓
build_week_plan() → randomly picks foods per meal per day
      ↓
Returns JSON with 7-day plan + nutrients + dos/donts
      ↓
Frontend renders result with charts, timetable, download buttons
```

---

## 📊 For Project Presentation

Show these 3 things in order:

1. **Google Colab** — Open the notebook, show Step 3 (labels), Step 6 (model training), Step 7 (accuracy charts)
2. **VS Code** — Open `app.py`, explain the `/api/recommend` route, run `python app.py`
3. **Browser** — Open `http://127.0.0.1:5000`, fill the form, show the 7-day plan, expand a dish for nutrients, download PDF

---

*NutriPlan | INDB 2024 | RCPIT College*
