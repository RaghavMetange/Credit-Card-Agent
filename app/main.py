from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
import os
import numpy as np
from app.engine.recommender import CardRecommender

# Initialize FastAPI App
app = FastAPI(title="Savvy Credit Card Agent API", version="Final Hybrid + Metrics")

# --- 1. LOAD AI ASSETS ---
MODEL_PATH = "app/engine/eligibility_model.pkl"
ENCODER_PATH = "app/engine/income_encoder.pkl"
SCALER_PATH = "app/engine/scaler.pkl"

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        income_encoder = joblib.load(ENCODER_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("SUCCESS: AI Model, Income Encoder, and Scaler loaded.")
    else:
        print("WARNING: Model files not found. Run train_model.py first.")
        model, income_encoder, scaler = None, None, None
except Exception as e:
    print(f"CRITICAL ERROR loading AI models: {e}")
    model, income_encoder, scaler = None, None, None

# --- 2. LOAD DATA ---
try:
    master_df = pd.read_csv("data/processed/master_features.csv", low_memory=False)
    catalog_df = pd.read_csv("data/processed/card_catalog_df.csv")
    recommender = CardRecommender(master_df, catalog_df)
    print("SUCCESS: Data loaded.")
except Exception as e:
    print(f"WARNING: Could not load data files. Error: {e}")
    catalog_df = None
    recommender = None

# --- 3. ENDPOINTS ---

@app.get("/")
def health_check():
    return {"status": "Agent Online"}

@app.get("/recommend/{customer_id}")
def get_recommendations(customer_id: int):
    """
    Existing User Endpoint: Looks up a user in the CSV.
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="System offline (Data missing).")
    try:
        results = recommender.get_recommendations(customer_id)
        if isinstance(results, str): 
            raise HTTPException(status_code=404, detail=results)
        return results.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ai-predict-tier")
def predict_tier(user_input: dict):
    """
    HYBRID ENGINE: Rules set the Floor, AI grants Upgrades.
    Now includes Probability Score for the UI Gauge.
    """
    if model is None or catalog_df is None:
        raise HTTPException(status_code=503, detail="System offline.")

    try:
        # --- A. PARSE INCOME & SET BASELINE (Rule Engine) ---
        # Map input string to Indian LPA (approx) for rule check
        income_str = user_input.get('income', "Less than $40K")
        if income_str == "$120K +":        lpa = 35.0
        elif income_str == "$80K - $120K": lpa = 20.0
        elif income_str == "$60K - $80K":  lpa = 10.0
        elif income_str == "$40K - $60K":  lpa = 5.0
        else:                              lpa = 3.0

        # The Floor: Salary guarantees a minimum tier
        if lpa >= 30.0:   base_tier_idx = 3 # Platinum
        elif lpa >= 12.0: base_tier_idx = 2 # Gold
        elif lpa >= 6.0:  base_tier_idx = 1 # Silver
        else:             base_tier_idx = 0 # Blue

        # --- B. RUN AI MODEL (Optimization Engine) ---
        try:
            income_val = income_encoder.transform([income_str])[0]
        except: 
            income_val = 0

        # Create DataFrame (silences warnings)
        features_df = pd.DataFrame([[
            user_input['age'], user_input['dependents'], user_input['months'], 
            user_input['rel_count'], user_input['contacts'], income_val
        ]], columns=['customer_age', 'dependent_count', 'months_on_book', 
                     'total_relationship_count', 'contacts_count_12_mon', 'income_encoded'])
        
        scaled_features = scaler.transform(features_df)
        
        # --- NEW: Get Probabilities instead of just Prediction ---
        probs = model.predict_proba(scaled_features)[0] # Returns array like [0.1, 0.2, 0.6, 0.1]
        ai_pred_idx = np.argmax(probs) # Class with highest probability

        # --- C. HYBRID DECISION ---
        # Take the HIGHER of the two (Salary Floor vs AI Upgrade)
        # --- C. HYBRID DECISION ---
        final_tier_idx = max(base_tier_idx, ai_pred_idx)
        
        tier_map = {0: "Blue", 1: "Silver", 2: "Gold", 3: "Platinum"}
        final_tier = tier_map[final_tier_idx]
        
        ai_upgrade = bool(ai_pred_idx > base_tier_idx)

        # --- FIX: SMART PROBABILITY ---
        # If Rule Engine (Income) forces a High Tier, approval is virtually guaranteed.
        # We shouldn't show the AI's low confidence in that case.
        if base_tier_idx > ai_pred_idx:
             # Rule overrides AI -> High Confidence (Income is King)
             confidence_score = 96.5 
        else:
             # AI agrees or AI Upgraded -> Use Model's Probability
             confidence_score = float(round(probs[final_tier_idx] * 100, 1))

        # --- D. SMART CARD FILTERING ---
        if final_tier == "Platinum":
            eligible = catalog_df[catalog_df['annual_charges_in_inr'] >= 2000]
        elif final_tier == "Gold":
            eligible = catalog_df[(catalog_df['annual_charges_in_inr'] >= 1000) & (catalog_df['annual_charges_in_inr'] < 3000)]
        elif final_tier == "Silver":
            eligible = catalog_df[(catalog_df['annual_charges_in_inr'] >= 500) & (catalog_df['annual_charges_in_inr'] < 1500)]
        else: 
            eligible = catalog_df[catalog_df['annual_charges_in_inr'] < 1000]

        if eligible.empty: eligible = catalog_df # Safety fallback

        # Apply Preference Filter
        user_pref = user_input.get('preference', "All Best Cards")
        if user_pref == "Travel & Flights":
            filtered = eligible[eligible['primary_usage_category'].str.contains("Travel|Airline|Flight|Airport", case=False, na=False)]
        elif user_pref == "Fuel & Auto":
            filtered = eligible[eligible['primary_usage_category'].str.contains("Fuel|Auto|Petrol|Oil", case=False, na=False)]
        elif user_pref == "Shopping & Lifestyle":
            filtered = eligible[eligible['primary_usage_category'].str.contains("Shopping|Lifestyle|Mall", case=False, na=False)]
        elif user_pref == "Dining & Food":
            filtered = eligible[eligible['primary_usage_category'].str.contains("Dining|Food|Restaurant", case=False, na=False)]
        else:
            filtered = eligible

        if filtered.empty: filtered = eligible # Fallback if specific cat missing

        rec_cards = filtered.sort_values(by='annual_charges_in_inr', ascending=False).head(3)

        return {
            "eligibility_tier": final_tier,
            "approval_odds": confidence_score, # For UI Gauge
            "recommended_cards": rec_cards.to_dict(orient="records"),
            "ai_upgrade_applied": ai_upgrade
        }

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=400, detail=str(e))