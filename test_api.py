# ============================================================
#  test_api.py — Test NutriPlan Backend API
#  Run:  python test_api.py
# ============================================================

import requests
import json

BASE = "http://127.0.0.1:5000"

# ── Test 1: Health check ──────────────────────────────────────
print("\n" + "="*50)
print("TEST 1: Health Check")
print("="*50)
r = requests.get(f"{BASE}/api/health")
print(json.dumps(r.json(), indent=2))

# ── Test 2: Diabetic vegetarian user ─────────────────────────
print("\n" + "="*50)
print("TEST 2: Diabetic Vegetarian — Weight Loss")
print("="*50)
payload = {
    "weight":   72,
    "height":   165,
    "age":      45,
    "gender":   "female",
    "goal":     "loss",
    "type":     "veg",
    "disease":  "diabetes",
    "disease2": "bp",
    "activity": 2,
    "meals":    5,
    "salt":     "low",
    "sugar":    "none",
    "oil":      "olive",
    "allergies": ["dairy"],
    "dislikes":  ["bitter gourd"]
}
r = requests.post(f"{BASE}/api/recommend", json=payload)
data = r.json()
print(f"BMI          : {data['bmi']} ({data['bmi_category']})")
print(f"kcal target  : {data['kcal_target']}")
print(f"Protein      : {data['macros']['protein_g']}g")
print(f"Model used   : {data['model_used']}")
print(f"Foods in pool: {data['foods_in_pool']}")
print(f"\nMonday meals:")
for meal, dishes in data['week_plan']['Monday'].items():
    print(f"  {meal}:")
    for d in dishes:
        print(f"    • {d['name']} ({d['serving']}g) — {d['nutrients']['kcal']} kcal, P:{d['nutrients']['protein']}g")
print(f"\nDo's (first 3): {data['dos'][:3]}")
print(f"Don'ts (first 3): {data['donts'][:3]}")

# ── Test 3: Search API ────────────────────────────────────────
print("\n" + "="*50)
print("TEST 3: Food Search — 'dal'")
print("="*50)
r = requests.get(f"{BASE}/api/search?q=dal")
results = r.json()['results']
print(f"Found {len(results)} results")
for item in results[:3]:
    print(f"  • {item['food_name']} — {item['per_serving']['kcal']} kcal/serving")
    print(f"    Labels: {item['labels']}")

# ── Test 4: Non-veg with kidney disease ───────────────────────
print("\n" + "="*50)
print("TEST 4: Non-veg — Kidney Disease")
print("="*50)
payload2 = {
    "weight": 80, "height": 175, "age": 52, "gender": "male",
    "goal": "maintain", "type": "nonveg", "disease": "kidney",
    "activity": 2, "meals": 3, "salt": "none", "sugar": "normal",
    "allergies": [], "dislikes": []
}
r2 = requests.post(f"{BASE}/api/recommend", json=payload2)
d2 = r2.json()
print(f"Status: {r2.status_code}")
print(f"BMI: {d2['bmi']} | kcal: {d2['kcal_target']} | Pool: {d2['foods_in_pool']}")

print("\n✅ All tests passed!")
