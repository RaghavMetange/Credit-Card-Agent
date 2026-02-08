import streamlit as st
import requests
import pandas as pd
from streamlit_lottie import st_lottie 
import base64

# --- ASSET LOADER ---
def load_lottieurl(url: str):
    try:
        r = requests.get(url)
        if r.status_code != 200: return None
        return r.json()
    except: return None

def get_base64_of_bin_file(bin_file):
    try:
        with open(bin_file, 'rb') as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except: return None

# --- PAGE CONFIG ---
st.set_page_config(page_title="Savvy | Elite Financial Agent", layout="wide", page_icon="💳")

# Load Assets
lottie_card = load_lottieurl("https://lottie.host/0a025684-569d-4340-9844-48618e470876/H4l7pQ5i6h.json") 
img_base64 = get_base64_of_bin_file("app/background.jpg")

# --- CUSTOM CSS ---
st.markdown(f"""
<style>
    /* DYNAMIC BACKGROUND */
    .stApp {{
        background-image: linear-gradient(rgba(0, 0, 0, 0.85), rgba(0, 0, 0, 0.95)), url("data:image/jpg;base64,{img_base64}");
        background-size: cover; background-position: center; background-attachment: fixed;
    }}
    
    /* SIDEBAR */
    section[data-testid="stSidebar"] {{ background-color: rgba(15, 17, 22, 0.9); border-right: 1px solid #333; }}
    
    /* --- COLOR FIXES FOR VISIBILITY --- */
    
    /* 1. Widget Labels (Income, Age, Priority) */
    .stNumberInput label, .stSlider label, .stSelectbox label {{
        color: #FFD700 !important; /* Golden Yellow */
        font-weight: 600;
        font-size: 1rem;
    }}
    
    /* 2. Headers (Target Tier, Recommended, ROI Calculator) */
    h1, h2, h3, h4 {{
        color: #d4af37 !important; /* Slightly Darker Gold for Headers */
        font-family: 'Helvetica Neue', sans-serif;
    }}
    
    /* 3. Metric Labels (Estimated Yearly Spend) */
    [data-testid="stMetricLabel"] {{
        color: #FFD700 !important;
    }}
    
    /* 4. Metric Values (The big numbers) */
    [data-testid="stMetricValue"] {{
        color: #fff !important;
    }}
    
    /* 5. General Text Logic */
    p {{
        color: #ccc; /* Light Grey for body text */
    }}
    
    /* CARDS STYLING */
    .card-container {{
        background: rgba(255, 255, 255, 0.05); backdrop-filter: blur(10px);
        border-radius: 16px; padding: 24px; margin-bottom: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: transform 0.3s ease;
    }}
    .card-container:hover {{ transform: translateY(-5px); border-color: #d4af37; }}
    
    .card-title {{ color: #ffffff !important; font-size: 1.4rem; font-weight: 700; margin-bottom: 5px; }}
    
    .card-badge {{ 
        background: linear-gradient(90deg, #d4af37, #f2d06b); color: #1a1a1a; 
        padding: 4px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 800;
    }}
    
    .upgrade-badge {{
        background: linear-gradient(90deg, #FFD700, #FFA500); color: #000; padding: 8px 20px;
        border-radius: 8px; font-weight: bold; margin-bottom: 20px; display: inline-block;
    }}
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    if lottie_card: st_lottie(lottie_card, height=150, key="sidebar_anim")
    st.markdown("<h1 style='text-align: center; color: #FFD700;'>SAVVY AGENT</h1>", unsafe_allow_html=True)
    st.markdown("---")
    
    salary_lpa = st.number_input("Annual Income (₹ Lakhs)", 1.0, 500.0, 70.0, step=5.0)
    age = st.slider("Age", 21, 65, 30)
    preference = st.selectbox("Priority", ["All Best Cards", "Travel & Flights", "Fuel & Auto", "Shopping & Lifestyle", "Dining & Food"])
    
    if st.button("Find My Cards", use_container_width=True, type="primary"):
        # Map Income
        if salary_lpa >= 15.0:   inc_cat = "$120K +"
        elif salary_lpa >= 10.0: inc_cat = "$80K - $120K"
        elif salary_lpa >= 6.0:  inc_cat = "$60K - $80K"
        elif salary_lpa >= 4.0:  inc_cat = "$40K - $60K"
        else:                    inc_cat = "Less than $40K"
        
        payload = {
            "age": age, "dependents": 0, "months": 12, "rel_count": 0, "contacts": 0, 
            "income": inc_cat, "preference": preference
        }
        
        try:
            with st.spinner("Analyzing Credit Profile..."):
                response = requests.post("http://127.0.0.1:8000/ai-predict-tier", json=payload)
                if response.status_code == 200:
                    st.session_state.data = response.json()
                else:
                    st.error("Server Error. Check Uvicorn.")
        except:
            st.error("Connection Failed.")

# --- MAIN DISPLAY ---
if "data" in st.session_state:
    data = st.session_state.data
    tier = data['eligibility_tier']
    cards = data['recommended_cards']
    is_upgrade = data.get('ai_upgrade_applied', False)
    odds = data.get('approval_odds', 95.0)

    # HEADER
    st.title(f"Target Tier: {tier}")
    if is_upgrade:
         st.markdown(f'<div class="upgrade-badge">✨ AI UPGRADE: ELITE PROFILE DETECTED</div>', unsafe_allow_html=True)
    
    # METRICS
    col_score, col_roi = st.columns([1, 2])
    
    with col_score:
        st.markdown(f"### Approval Odds: {odds}%")
        st.progress(int(odds))
        st.markdown(f"<p style='color: #ccc;'>Based on income of ₹{salary_lpa}L and profile stability.</p>", unsafe_allow_html=True)

    with col_roi:
        st.markdown("### 💰 Value Calculator")
        monthly_spend = st.slider("Monthly Spend (₹)", 5000, 300000, 50000, step=5000)
        st.metric("Estimated Yearly Spend", f"₹{monthly_spend * 12:,}")

    # CARD GRID
    st.markdown("### Recommended Instruments")
    cols = st.columns(3)
    
    reward_rate = 0.033 if tier == "Platinum" else (0.02 if tier == "Gold" else 0.01)

    for idx, card in enumerate(cards):
        yearly_rewards = monthly_spend * 12 * reward_rate
        net_value = yearly_rewards - card['annual_charges_in_inr']
        val_color = "#4CAF50" if net_value > 0 else "#FF5252"
        
        with cols[idx % 3]:
            st.markdown(f"""
            <div class="card-container">
                <div style="display: flex; justify-content: space-between; margin-bottom: 15px;">
                    <span class="card-badge">SAVVY PICK</span>
                    <div style="text-align: right; color: {val_color}; font-weight: bold;">₹{int(net_value):,} Val</div>
                </div>
                <div class="card-title">{card['credit_card_name']}</div>
                <div style="color: #aaa; font-size: 0.85rem; margin-bottom: 20px; height: 40px;">
                    Optimized for {card['primary_usage_category']}
                </div>
                <div style="border-top: 1px solid rgba(255,255,255,0.1); padding-top: 15px; display: flex; justify-content: space-between;">
                    <div><div style="color: #ccc; font-size: 0.8rem;">FEE</div><div style="color: #fff;">₹{card['annual_charges_in_inr']:,}</div></div>
                    <div style="text-align: right;"><div style="color: #ccc; font-size: 0.8rem;">REWARDS</div><div style="color: #d4af37;">₹{int(yearly_rewards):,}</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
else:
    st.markdown("<br><br><h3 style='text-align: center; color: #888;'>Enter your details to begin.</h3>", unsafe_allow_html=True)