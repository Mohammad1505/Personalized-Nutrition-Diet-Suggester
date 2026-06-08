# ============================================================
#  NutriPlan — Flask Backend
#  Personalised Nutrition & Diet Suggester
#  Uses INDB 2024 dataset + trained ML model
# ============================================================

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
import random
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
#  App Setup
# ─────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder='static', template_folder='static')
CORS(app)   # Allow frontend to call API from any origin

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR  = os.path.join(BASE_DIR, 'data')

# ─────────────────────────────────────────────────────────────
#  Load ML Artifacts  (loaded once at startup)
# ─────────────────────────────────────────────────────────────
print("Loading ML model and dataset...")

try:
    model   = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
    scaler  = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    config  = joblib.load(os.path.join(MODEL_DIR, 'config.pkl'))

    FEATURE_COLS = config['feature_cols']
    LABEL_COLS   = config['label_cols']
    LABEL_NAMES  = config['label_names']
    le_cat       = config['category_encoder']
    print(f"  ✅ Model loaded  : {config['best_model_name']}")
except Exception as e:
    print(f"  ⚠️  Model not found ({e}). Running in RULE-BASED mode.")
    model = None

# Load the labelled INDB dataset
try:
    df = pd.read_csv(os.path.join(DATA_DIR, 'INDB_2024_ML_Labelled.csv'))
    # Ensure serving_size_g fallback
    if 'serving_size_g' not in df.columns:
        df['serving_size_g'] = 150.0
    df['serving_size_g'] = df['serving_size_g'].fillna(150.0)
    print(f"  ✅ Dataset loaded : {len(df)} foods")
except Exception as e:
    print(f"  ❌ Dataset error  : {e}")
    df = pd.DataFrame()

# ─────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────
DAYS = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

LABEL_MAP = {
    'diabetes':     'suitable_diabetes',
    'diabetes1':    'suitable_diabetes',
    'bp':           'suitable_hypertension',
    'cholesterol':  'suitable_heart',
    'kidney':       'suitable_kidney',
    'anaemia':      'suitable_anaemia',
    'thyroid':      'suitable_diabetes',   # Low GI also suits thyroid
    'pcos':         'suitable_diabetes',
    'ibs':          'suitable_kidney',
    'gout':         'suitable_heart',
    'none':         None,
}

ACTIVITY_MUL = {1: 1.2, 2: 1.375, 3: 1.55, 4: 1.725, 5: 1.9}

CONDITION_GUIDE = {
    'none': {
        'dos': [
            "Eat a variety of colourful vegetables daily",
            "Include whole grains: brown rice, oats, ragi",
            "Drink 8–10 glasses of water per day",
            "Include lean protein with every meal",
            "Eat fruits with their skin when possible",
            "Get 7–8 hours of quality sleep",
            "Exercise at least 30 min, 5 days a week",
        ],
        'donts': [
            "Skip meals, especially breakfast",
            "Eat processed and ultra-packaged foods frequently",
            "Drink more than 2 cups of tea/coffee daily",
            "Eat within 2 hours of bedtime",
            "Rely on packaged snacks instead of whole foods",
            "Over-cook vegetables — destroys nutrients",
            "Ignore portion sizes even with healthy foods",
        ]
    },
    'diabetes': {
        'dos': [
            "Choose low glycaemic index foods (GI < 55)",
            "Eat small frequent meals every 2–3 hours",
            "Include high-fibre vegetables: bitter gourd, okra, spinach",
            "Use whole grains: ragi, oats, barley, brown rice",
            "Drink fenugreek (methi) seed water on empty stomach",
            "Include cinnamon — improves insulin sensitivity",
            "Monitor blood sugar 2 hours after every meal",
            "Choose lean proteins: dal, paneer, egg whites, fish",
        ],
        'donts': [
            "Eat white rice, maida, white bread in large amounts",
            "Consume sweets, mithai, gulab jamun, jalebi",
            "Drink sweetened beverages, packaged juices, cold drinks",
            "Skip meals — causes dangerous blood sugar crashes",
            "Eat large portions at once — use smaller plates",
            "Eat high-sugar fruits in excess: mango, grapes, chikoo",
            "Use refined oils in excess",
        ]
    },
    'bp': {
        'dos': [
            "Follow the DASH diet — fruits, vegetables, whole grains",
            "Eat potassium-rich foods: banana, sweet potato, spinach",
            "Include omega-3 rich foods: flaxseed, walnuts, fish",
            "Eat garlic daily — shown to lower blood pressure naturally",
            "Choose calcium-rich foods: low-fat dairy, ragi",
            "Stay physically active — yoga, brisk walking",
            "Monitor blood pressure regularly at home",
        ],
        'donts': [
            "Add extra salt to already cooked food",
            "Eat pickles, papad, namkeen, salted chips regularly",
            "Consume processed or canned foods high in sodium",
            "Drink alcohol or smoke",
            "Eat red meat more than once per week",
            "Drink excessive caffeine (more than 2 cups/day)",
            "Stop BP medications without doctor advice",
        ]
    },
    'cholesterol': {
        'dos': [
            "Include soluble fibre: oats, barley, psyllium husk daily",
            "Eat omega-3 rich foods: flaxseed, walnuts, fatty fish",
            "Cook in olive oil or mustard oil",
            "Include garlic, onions, amla daily",
            "Eat plant sterols: whole grains, nuts, seeds",
            "Include legumes every day: dal, rajma, chana",
            "Consume green tea — reduces LDL cholesterol",
        ],
        'donts': [
            "Eat fried foods: samosa, pakora, bhatura frequently",
            "Use full-fat dairy: cream, butter, ghee in excess",
            "Eat red meat and organ meats frequently",
            "Use refined oils: sunflower, palm, vanaspati",
            "Eat bakery products: cakes, biscuits, pastries",
            "Consume trans fats (dalda, vanaspati)",
            "Drink alcohol",
        ]
    },
    'kidney': {
        'dos': [
            "Choose low-potassium vegetables: bottle gourd, cauliflower",
            "Eat low-phosphorus foods: white rice, bread",
            "Control protein intake as advised by nephrologist",
            "Choose low-potassium fruits: apple, pear, cranberry",
            "Boil vegetables and discard water to reduce potassium",
            "Monitor fluid intake as per doctor's advice",
            "Stay consistent with medication timing",
        ],
        'donts': [
            "Eat high-potassium foods: banana, potato, tomato in excess",
            "Consume high-phosphorus foods: nuts, dark colas, dairy excess",
            "Add extra salt or use salty condiments",
            "Eat processed or canned food with preservatives",
            "Take OTC supplements without nephrologist approval",
            "Follow high-protein diets without guidance",
            "Drink sports drinks high in sodium/potassium",
        ]
    },
    'anaemia': {
        'dos': [
            "Eat iron-rich foods: leafy greens, ragi, dal, rajma",
            "Pair iron foods with Vitamin C for better absorption",
            "Include amla, lemon, oranges with iron-rich meals",
            "Cook in an iron kadhai — adds dietary iron",
            "Consume Vitamin B12 sources: eggs, dairy, fish",
            "Soak and sprout legumes — increases iron bioavailability",
            "Take prescribed iron supplements regularly",
        ],
        'donts': [
            "Drink tea or coffee with meals — tannins block iron",
            "Eat calcium-rich foods with iron-rich foods at same time",
            "Skip meals — worsens iron deficiency",
            "Consume excess raw spinach — oxalates reduce absorption",
            "Drink alcohol",
            "Ignore fatigue or dizziness — check haemoglobin regularly",
            "Eat junk food that lacks nutrients",
        ]
    },
    'thyroid': {
        'dos': [
            "Eat selenium-rich foods: Brazil nuts, eggs, sunflower seeds",
            "Include zinc: pumpkin seeds, chickpeas, lentils",
            "Use iodised salt (for hypothyroidism)",
            "Eat anti-inflammatory foods: turmeric, ginger, berries",
            "Keep meal timing consistent every day",
            "Include adequate protein for hormone production",
            "Exercise regularly — helps regulate thyroid function",
        ],
        'donts': [
            "Eat raw cruciferous vegetables in excess: cabbage, broccoli",
            "Take thyroid medication with calcium/iron (separate by 4 hours)",
            "Consume soy in very large amounts",
            "Eat excess refined sugar",
            "Skip thyroid medication",
            "Eat large amounts of gluten if Hashimoto's suspected",
            "Consume excess iodine if hyperthyroid",
        ]
    },
    'pcos': {
        'dos': [
            "Follow a low-glycaemic diet: whole grains, legumes",
            "Eat anti-inflammatory foods: turmeric, omega-3 foods",
            "Include magnesium-rich foods: dark leafy greens, almonds",
            "Eat adequate fibre — 25–30g per day",
            "Exercise regularly — improves insulin sensitivity significantly",
            "Include spearmint tea — may reduce androgens",
            "Eat small, frequent meals",
        ],
        'donts': [
            "Eat high-sugar and refined carbohydrate foods",
            "Consume processed / ultra-processed snacks",
            "Drink sweetened beverages of any kind",
            "Skip meals or crash diet",
            "Lead a sedentary lifestyle",
            "Consume excess caffeine",
            "Ignore stress — cortisol worsens PCOS symptoms",
        ]
    },
    'ibs': {
        'dos': [
            "Follow Low-FODMAP approach: oats, rice, eggs, carrots",
            "Eat slowly and chew food thoroughly",
            "Stay well hydrated throughout the day",
            "Keep a food and symptom diary",
            "Include probiotic foods: curd, buttermilk, fermented foods",
            "Cook vegetables well instead of eating raw",
            "Eat smaller, regular meals every 3–4 hours",
        ],
        'donts': [
            "Eat high-FODMAP foods: onion, garlic, wheat in large amounts",
            "Consume carbonated drinks or alcohol",
            "Eat fatty, greasy foods",
            "Eat very large meals — stick to small frequent ones",
            "Drink excess caffeine",
            "Eat raw vegetables in large amounts during flare-ups",
            "Eat spicy food when symptoms are active",
        ]
    },
    'gout': {
        'dos': [
            "Drink 8–10 glasses of water daily to flush uric acid",
            "Eat low-purine vegetables: cucumber, carrot, capsicum",
            "Include cherries — shown to reduce gout attacks",
            "Choose low-fat dairy — may reduce uric acid levels",
            "Eat complex carbohydrates: oats, brown rice",
            "Consume Vitamin C rich foods: amla, lemon, oranges",
            "Maintain healthy body weight",
        ],
        'donts': [
            "Eat high-purine foods: organ meats, sardines, anchovies",
            "Drink alcohol, especially beer",
            "Consume sweetened beverages with fructose",
            "Eat red meat more than once per week",
            "Gain excess weight",
            "Eat shellfish and seafood in excess",
            "Take aspirin — raises uric acid",
        ]
    },
}

TIPS_BY_GOAL = {
    'loss': [
        "Eat dinner before 7:30 PM — late meals increase fat storage.",
        "A 15-min walk after each meal boosts metabolism & controls blood sugar.",
        "Fill half your plate with vegetables before adding carbs.",
        "Use smaller plates — reduces portion size without feeling deprived.",
        "Chew each bite 20 times — improves satiety signals.",
    ],
    'gain': [
        "Eat protein within 30 min of strength training for muscle synthesis.",
        "Pre-workout snack: banana + peanut butter provides energy and protein.",
        "Sleep 8–9 hours — growth hormone is released during deep sleep.",
        "Progressive overload in training + good diet gives best muscle results.",
        "Never skip post-workout nutrition — it's your muscle repair window.",
    ],
    'maintain': [
        "Weigh yourself weekly, same time daily, for accurate tracking.",
        "Manage stress — cortisol causes weight gain around the belly.",
        "Practice mindful eating — no screens or distractions during meals.",
        "Vary your diet weekly to ensure micronutrient diversity.",
        "Stay consistent rather than perfect — long-term habits beat short bursts.",
    ],
    'heart': [
        "Eat a handful of walnuts daily — rich in heart-healthy omega-3.",
        "1 raw garlic clove daily significantly reduces LDL cholesterol.",
        "30 min of cardio 5x a week is the best medicine for your heart.",
        "Limit red meat to once a week maximum.",
        "Mediterranean-style eating is the most evidence-backed for heart health.",
    ],
    'energy': [
        "Get morning sunlight — sets your circadian rhythm and energy levels.",
        "Avoid energy drinks — they cause crashes. Try coconut water instead.",
        "Even mild dehydration causes 20% drop in energy and focus.",
        "Lemon water in the morning alkalises the body and boosts energy.",
        "Iron-rich breakfasts dramatically improve energy for anaemia-prone individuals.",
    ],
}

# ─────────────────────────────────────────────────────────────
#  Helper Functions
# ─────────────────────────────────────────────────────────────
def calc_bmr(weight, height_cm, age, gender):
    """Harris-Benedict BMR formula."""
    if gender == 'male':
        return 88.36 + (13.4 * weight) + (4.8 * height_cm) - (5.7 * age)
    return 447.6 + (9.2 * weight) + (3.1 * height_cm) - (4.3 * age)

def get_bmi_category(bmi):
    if bmi < 18.5: return "Underweight"
    if bmi < 25:   return "Normal Weight"
    if bmi < 30:   return "Overweight"
    return "Obese"

def filter_foods(user):
    """Return filtered DataFrame of suitable foods based on user profile."""
    if df.empty:
        return pd.DataFrame()

    filtered = df.copy()

    # ── Food type filter ─────────────────────────────────────
    food_type = user.get('type', 'veg')
    if food_type == 'veg':
        # Keep only vegetarian (no nonveg tag)
        # Since we don't have explicit tag col, use food_name heuristics
        nonveg_keywords = ['chicken','mutton','fish','prawn','egg','meat','beef','pork','lamb','shrimp','crab']
        pattern = '|'.join(nonveg_keywords)
        filtered = filtered[~filtered['food_name'].str.lower().str.contains(pattern, na=False)]
    elif food_type == 'vegan':
        exclude = ['chicken','mutton','fish','prawn','egg','meat','beef','pork','lamb','paneer','curd','dahi','milk','cream','butter','ghee','cheese','raita','lassi','kheer']
        pattern = '|'.join(exclude)
        filtered = filtered[~filtered['food_name'].str.lower().str.contains(pattern, na=False)]
    elif food_type == 'eggetarian':
        exclude = ['chicken','mutton','fish','prawn','meat','beef','pork','lamb','shrimp','crab']
        pattern = '|'.join(exclude)
        filtered = filtered[~filtered['food_name'].str.lower().str.contains(pattern, na=False)]

    # ── Disease label filter ─────────────────────────────────
    disease = user.get('disease', 'none')
    label_col = LABEL_MAP.get(disease)
    if label_col and label_col in filtered.columns:
        suitable = filtered[filtered[label_col] == 1]
        # If less than 20 suitable found, fall back to all
        filtered = suitable if len(suitable) >= 20 else filtered

    # ── ML model prediction filter ───────────────────────────
    if model is not None and not filtered.empty:
        try:
            nutrient_features = [c for c in FEATURE_COLS if c in filtered.columns]
            X = filtered[nutrient_features].fillna(0)
            # Pad missing features with 0
            for fc in FEATURE_COLS:
                if fc not in X.columns:
                    X[fc] = 0
            X = X[FEATURE_COLS]
            X_sc = scaler.transform(X)
            preds = model.predict(X_sc)
            pred_df = pd.DataFrame(preds, columns=LABEL_COLS, index=filtered.index)

            if label_col and label_col in LABEL_COLS:
                ml_suitable = filtered[pred_df[label_col] == 1]
                if len(ml_suitable) >= 20:
                    filtered = ml_suitable
        except Exception as e:
            print(f"  ML prediction error: {e} — using rule-based filter")

    # ── Salt filter ───────────────────────────────────────────
    if user.get('salt') in ('low', 'none') and 'sodium_mg' in filtered.columns:
        limit = 150 if user['salt'] == 'none' else 300
        filtered = filtered[filtered['sodium_mg'] <= limit]
        if len(filtered) < 15:
            filtered = df.copy()

    # ── Sugar filter ──────────────────────────────────────────
    if user.get('sugar') in ('low', 'none') and 'freesugar_g' in filtered.columns:
        limit = 2.0 if user['sugar'] == 'none' else 5.0
        filtered = filtered[filtered['freesugar_g'] <= limit]
        if len(filtered) < 15:
            filtered = df.copy()

    # ── Allergy exclusion ─────────────────────────────────────
    allergies = user.get('allergies', [])
    allergy_keywords = {
        'peanut':    ['peanut','groundnut','mungfali'],
        'dairy':     ['paneer','curd','dahi','milk','cream','butter','cheese','raita','lassi','kheer','ghee'],
        'gluten':    ['wheat','chapati','roti','bread','upma','naan','paratha','maida','atta'],
        'egg':       ['egg','omelette','omlette'],
        'soy':       ['soy','tofu','soya'],
        'fish':      ['fish','salmon','tuna','rohu','catla','mackerel','sardine'],
        'shellfish': ['prawn','shrimp','crab','lobster','shellfish'],
        'tree-nuts': ['almond','cashew','walnut','pistachio','pecan'],
        'lactose':   ['milk','curd','dahi','paneer','cheese','lassi','whey'],
        'nightshade':['tomato','potato','brinjal','capsicum','pepper'],
    }
    for allergy in allergies:
        keywords = allergy_keywords.get(allergy, [allergy])
        for kw in keywords:
            filtered = filtered[~filtered['food_name'].str.lower().str.contains(kw, na=False)]

    # ── Dislikes exclusion ────────────────────────────────────
    dislikes = user.get('dislikes', [])
    for d in dislikes:
        if d:
            filtered = filtered[~filtered['food_name'].str.lower().str.contains(d.lower(), na=False)]

    return filtered.reset_index(drop=True)


def pick_random_food(pool, n=1):
    """Pick n random foods from pool, return list of dicts."""
    if pool.empty:
        return []
    sample = pool.sample(min(n, len(pool)))
    results = []
    for _, row in sample.iterrows():
        serving = float(row.get('serving_size_g', 150))
        r = serving / 100
        results.append({
            'name':    row['food_name'],
            'serving': round(serving, 0),
            'unit':    str(row.get('servings_unit', 'serving')),
            'nutrients': {
                'kcal':    round(float(row.get('energy_kcal', 0)) * r, 1),
                'protein': round(float(row.get('protein_g',  0)) * r, 1),
                'fat':     round(float(row.get('fat_g',      0)) * r, 1),
                'carbs':   round(float(row.get('carb_g',     0)) * r, 1),
                'fibre':   round(float(row.get('fibre_g',    0)) * r, 1),
                'sugar':   round(float(row.get('freesugar_g',0)) * r, 1),
                'sodium':  round(float(row.get('sodium_mg',  0)) * r, 0),
                'calcium': round(float(row.get('calcium_mg', 0)) * r, 0),
                'iron':    round(float(row.get('iron_mg',    0)) * r, 1),
                'vitC':    round(float(row.get('vitc_mg',    0)) * r, 0),
                'vitA':    round(float(row.get('vita_ug',    0)) * r, 0),
                'per1g': {
                    'kcal':    round(float(row.get('energy_kcal', 0)) / 100, 4),
                    'protein': round(float(row.get('protein_g',   0)) / 100, 4),
                    'fat':     round(float(row.get('fat_g',       0)) / 100, 4),
                    'carbs':   round(float(row.get('carb_g',      0)) / 100, 4),
                    'fibre':   round(float(row.get('fibre_g',     0)) / 100, 4),
                    'sodium':  round(float(row.get('sodium_mg',   0)) / 100, 4),
                    'calcium': round(float(row.get('calcium_mg',  0)) / 100, 4),
                    'iron':    round(float(row.get('iron_mg',     0)) / 100, 4),
                    'vitC':    round(float(row.get('vitc_mg',     0)) / 100, 4),
                    'vitA':    round(float(row.get('vita_ug',     0)) / 100, 4),
                }
            }
        })
    return results


def build_week_plan(pool, meal_count):
    """Build a 7-day meal plan from the filtered food pool."""
    meal_count = int(meal_count)
    if meal_count == 3:
        meal_names = ['Breakfast', 'Lunch', 'Dinner']
        dishes_per = [2, 3, 2]
    elif meal_count == 4:
        meal_names = ['Breakfast', 'Lunch', 'Evening Snack', 'Dinner']
        dishes_per = [2, 3, 1, 2]
    elif meal_count == 5:
        meal_names = ['Breakfast', 'Mid-Morning Snack', 'Lunch', 'Evening Snack', 'Dinner']
        dishes_per = [2, 1, 3, 1, 2]
    else:
        meal_names = ['Breakfast', 'Mid-Morning Snack', 'Lunch', 'Afternoon Snack', 'Evening Snack', 'Dinner']
        dishes_per = [2, 1, 3, 1, 1, 2]

    week = {}
    for day in DAYS:
        week[day] = {}
        for meal, n_dishes in zip(meal_names, dishes_per):
            week[day][meal] = pick_random_food(pool, n_dishes)
    return week


# ─────────────────────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the frontend HTML."""
    return send_from_directory('static', 'index.html')


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'dataset_size': len(df),
        'mode': 'ML' if model is not None else 'Rule-Based'
    })


@app.route('/api/recommend', methods=['POST'])
def recommend():
    """
    Main recommendation endpoint.

    Expects JSON body:
    {
        "weight":   65,         # kg
        "height":   170,        # cm
        "age":      28,
        "gender":   "male",     # male | female | other
        "goal":     "loss",     # loss | gain | maintain | heart | energy
        "type":     "veg",      # veg | vegan | nonveg | eggetarian
        "disease":  "diabetes", # none | diabetes | bp | cholesterol | ...
        "disease2": "none",
        "activity": 3,          # 1-5
        "meals":    5,          # 3 | 4 | 5 | 6
        "salt":     "low",      # normal | low | none
        "sugar":    "normal",   # normal | low | none
        "oil":      "any",      # any | olive | mustard | coconut | lowfat
        "allergies": ["dairy"], # list of allergy strings
        "dislikes":  ["bitter gourd"]
    }

    Returns full 7-day plan with nutrients, dos/donts, tips, macros.
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON body received'}), 400

        # ── Validate required fields ──────────────────────────
        weight   = float(data.get('weight', 0))
        height   = float(data.get('height', 0))
        age      = int(data.get('age', 0))
        if weight < 20 or height < 100 or age < 5:
            return jsonify({'error': 'Invalid weight, height, or age'}), 400

        gender   = data.get('gender', 'male')
        goal     = data.get('goal', 'maintain')
        food_type= data.get('type', 'veg')
        disease  = data.get('disease', 'none')
        disease2 = data.get('disease2', 'none')
        activity = int(data.get('activity', 3))
        meals    = int(data.get('meals', 5))
        salt     = data.get('salt', 'normal')
        sugar    = data.get('sugar', 'normal')
        allergies= data.get('allergies', [])
        dislikes = data.get('dislikes', [])

        # ── Calculations ──────────────────────────────────────
        height_m = height / 100
        bmi      = round(weight / (height_m ** 2), 1)
        bmi_cat  = get_bmi_category(bmi)

        bmr  = calc_bmr(weight, height, age, gender)
        tdee = bmr * ACTIVITY_MUL.get(activity, 1.55)

        if goal == 'loss':
            kcal_target = max(1200, round(tdee - 400))
        elif goal == 'gain':
            kcal_target = round(tdee + 350)
        else:
            kcal_target = round(tdee)

        # Protein: 1.2g/kg normal, 1.8g/kg for gain, 1.0g/kg for loss
        prot_mul  = 1.8 if goal == 'gain' else (1.0 if goal == 'loss' else 1.2)
        protein_g = round(weight * prot_mul)
        fat_g     = round(kcal_target * 0.28 / 9)
        carb_g    = round((kcal_target - protein_g * 4 - fat_g * 9) / 4)
        fibre_g   = 35 if (goal == 'loss' or disease in ('diabetes','diabetes1','ibs')) else 28
        water_l   = round(weight * 0.033, 1)

        # ── Build food pool ───────────────────────────────────
        user_profile = {
            'type': food_type, 'disease': disease, 'disease2': disease2,
            'salt': salt, 'sugar': sugar, 'allergies': allergies, 'dislikes': dislikes,
            'goal': goal,
        }
        pool = filter_foods(user_profile)

        # Fallback if pool too small
        if len(pool) < 15 and not df.empty:
            pool = df.sample(min(80, len(df)))

        # ── Build 7-day plan ──────────────────────────────────
        week_plan = build_week_plan(pool, meals)

        # ── Do's & Don'ts ─────────────────────────────────────
        cond_key   = disease if disease in CONDITION_GUIDE else 'none'
        dos_donts  = CONDITION_GUIDE[cond_key]

        # Also add disease2 tips if present
        if disease2 != 'none' and disease2 in CONDITION_GUIDE:
            guide2 = CONDITION_GUIDE[disease2]
            dos_donts = {
                'dos':   dos_donts['dos'][:5]   + guide2['dos'][:3],
                'donts': dos_donts['donts'][:5] + guide2['donts'][:3],
            }

        # ── Tips ─────────────────────────────────────────────
        tips = TIPS_BY_GOAL.get(goal, TIPS_BY_GOAL['maintain'])
        generic_tips = [
            "Start every morning with 2 glasses of warm water.",
            "Eat meals at the same time every day — regulates your body clock.",
            "10 min of deep breathing after meals improves digestion.",
            "Never eat while watching TV — leads to overeating.",
        ]
        all_tips = list(set(tips + generic_tips))
        random.shuffle(all_tips)

        # ── Response ──────────────────────────────────────────
        response = {
            # User stats
            'bmi':          bmi,
            'bmi_category': bmi_cat,
            'kcal_target':  kcal_target,
            'water_l':      water_l,
            'macros': {
                'protein_g': protein_g,
                'fat_g':     fat_g,
                'carb_g':    carb_g,
                'fibre_g':   fibre_g,
            },
            'diet_type': {
                'loss':     'Calorie Deficit',
                'gain':     'Calorie Surplus',
                'maintain': 'Maintenance',
                'heart':    'Heart-Healthy',
                'energy':   'Energy-Boosting',
            }.get(goal, 'Balanced'),

            # 7-day plan
            'week_plan': week_plan,

            # Do's & Don'ts
            'dos':   dos_donts['dos'],
            'donts': dos_donts['donts'],

            # Tips
            'tips': all_tips[:6],

            # Meta
            'model_used': config['best_model_name'] if model else 'Rule-Based',
            'foods_in_pool': len(pool),
        }
        return jsonify(response)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/search', methods=['GET'])
def search_food():
    """Search for a food item and return its nutrients."""
    query = request.args.get('q', '').strip().lower()
    if not query or df.empty:
        return jsonify({'results': []})

    matches = df[df['food_name'].str.lower().str.contains(query, na=False)]
    results = []
    for _, row in matches.head(10).iterrows():
        serving = float(row.get('serving_size_g', 150))
        r = serving / 100
        results.append({
            'food_name': row['food_name'],
            'serving_size_g': serving,
            'servings_unit': str(row.get('servings_unit', 'serving')),
            'per_serving': {
                'kcal':    round(float(row.get('energy_kcal', 0)) * r, 1),
                'protein': round(float(row.get('protein_g',  0)) * r, 1),
                'fat':     round(float(row.get('fat_g',      0)) * r, 1),
                'carbs':   round(float(row.get('carb_g',     0)) * r, 1),
                'fibre':   round(float(row.get('fibre_g',    0)) * r, 1),
                'sodium':  round(float(row.get('sodium_mg',  0)) * r, 0),
                'calcium': round(float(row.get('calcium_mg', 0)) * r, 0),
                'iron':    round(float(row.get('iron_mg',    0)) * r, 1),
                'vitC':    round(float(row.get('vitc_mg',    0)) * r, 0),
            },
            'per_100g': {
                'kcal':    round(float(row.get('energy_kcal', 0)), 1),
                'protein': round(float(row.get('protein_g',  0)), 1),
                'fat':     round(float(row.get('fat_g',      0)), 1),
                'carbs':   round(float(row.get('carb_g',     0)), 1),
                'fibre':   round(float(row.get('fibre_g',    0)), 1),
            },
            'labels': {
                'diabetes':    int(row.get('suitable_diabetes',    0)),
                'heart':       int(row.get('suitable_heart',       0)),
                'hypertension':int(row.get('suitable_hypertension',0)),
                'obesity':     int(row.get('suitable_obesity',     0)),
                'kidney':      int(row.get('suitable_kidney',      0)),
                'anaemia':     int(row.get('suitable_anaemia',     0)),
                'bone_health': int(row.get('suitable_bone_health', 0)),
            }
        })
    return jsonify({'results': results})


# ─────────────────────────────────────────────────────────────
#  Also support old /recommend route (from original frontend)
# ─────────────────────────────────────────────────────────────
@app.route('/recommend', methods=['POST'])
def recommend_old():
    """Legacy route — redirects to new API."""
    return recommend()


# ─────────────────────────────────────────────────────────────
#  Run
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*55)
    print("  NutriPlan Backend Starting...")
    print("="*55)
    print(f"  Dataset : {len(df)} foods loaded")
    print(f"  Model   : {'✅ ' + config['best_model_name'] if model else '⚠️  Rule-Based Mode'}")
    print(f"  URL     : http://127.0.0.1:5000")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)
