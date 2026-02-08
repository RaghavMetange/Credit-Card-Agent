# 💳 Savvy - AI Financial Agent

Savvy is an intelligent financial assistant that helps users discover the perfect credit cards based on their income, spending habits, and lifestyle.

![Savvy UI](https://via.placeholder.com/800x400?text=App+Screenshot+Here)

## 🚀 Features
* **Hybrid AI Engine:** Combines Rule-based filtering (for eligibility) with XGBoost ML (for optimization).
* **Smart Upgrades:** Identifies high-potential users for premium tier upgrades.
* **Interactive Dashboard:** Built with Streamlit, featuring real-time ROI calculators and approval odds.

## 🛠️ Tech Stack
* **Frontend:** Streamlit, Plotly (removed in V1), HTML/CSS
* **Backend:** FastAPI, Python
* **AI/ML:** Scikit-Learn, XGBoost, Pandas

## 📦 How to Run
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Run Backend: `uvicorn app.main:app --reload`
4. Run Frontend: `streamlit run app/ui.py`
