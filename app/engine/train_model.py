import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE 
from xgboost import XGBClassifier # Professional upgrade

def train_professional_model(data_path="data/processed/master_features.csv"):
    df = pd.read_csv(data_path, low_memory=False)
    valid_categories = {'Blue': 0, 'Silver': 1, 'Gold': 2, 'Platinum': 3}
    df = df[df['card_category'].isin(valid_categories.keys())]
    
    # 1. Feature Engineering: Indian Salary Normalization
    numeric_features = ['customer_age', 'dependent_count', 'months_on_book', 
                        'total_relationship_count', 'contacts_count_12_mon']
    for col in numeric_features:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Target encoding for XGBoost (needs 0, 1, 2, 3)
    df['target'] = df['card_category'].map(valid_categories)
    
    le_income = LabelEncoder()
    df['income_encoded'] = le_income.fit_transform(df['income_category'].astype(str))
    
    X = df[numeric_features + ['income_encoded']].dropna()
    y = df.loc[X.index, 'target']

    # 2. SMOTE & Scaling
    smote = SMOTE(random_state=42, k_neighbors=1) 
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_resampled)

    # 3. XGBoost Training
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_resampled, test_size=0.2, random_state=42)
    
    # XGBoost handles imbalanced data and complex patterns better than Random Forest
    model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, objective='multi:softmax')
    model.fit(X_train, y_train)
    
    print("\n--- XGBoost Model Evaluation ---")
    print(classification_report(y_test, model.predict(X_test)))
    
    # 4. Save Assets
    os.makedirs('app/engine', exist_ok=True)
    joblib.dump(model, 'app/engine/eligibility_model.pkl')
    joblib.dump(le_income, 'app/engine/income_encoder.pkl')
    joblib.dump(scaler, 'app/engine/scaler.pkl')
    print("\nSUCCESS: Professional Assets Saved (Model, Encoder, Scaler).")

if __name__ == "__main__":
    train_professional_model()