# Create a file named repair_data.py
import pandas as pd
import os

print("--- REPAIRING DATA CATALOG ---")

# 1. Load the catalog
df = pd.read_csv("data/processed/card_catalog_df.csv")

# 2. Clean the 'annual_charges_in_inr' column
# Remove '₹', commas, and spaces, then convert to numeric
df['annual_charges_in_inr'] = df['annual_charges_in_inr'].astype(str).str.replace(r'[₹,]', '', regex=True)
df['annual_charges_in_inr'] = pd.to_numeric(df['annual_charges_in_inr'], errors='coerce').fillna(0)

# 3. Sort by Fee (High to Low) so 'head(3)' gives expensive cards, not cheap ones
df = df.sort_values(by='annual_charges_in_inr', ascending=False)

# 4. Save it back
df.to_csv("data/processed/card_catalog_df.csv", index=False)

print(f"SUCCESS: Cleaned {len(df)} cards.")
print("Top 3 most expensive cards now:")
print(df[['credit_card_name', 'annual_charges_in_inr']].head(3))