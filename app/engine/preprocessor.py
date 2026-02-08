
import pandas as pd
import numpy as np
import os

class DataPreprocessor:
    def __init__(self, raw_data_path="data/raw/"):
        self.raw_data_path = raw_data_path
        self.bank_churners_df = None
        self.cc_general_df = None
        self.india_transactions_df = None
        self.credit_card_reward_df = None
        self.master_feature_store = None

    def load_data(self):
        print("Loading raw data...")
        self.bank_churners_df = pd.read_csv(os.path.join(self.raw_data_path, "BankChurners.csv"))
        self.cc_general_df = pd.read_csv(os.path.join(self.raw_data_path, "CC GENERAL.csv"))
        self.india_transactions_df = pd.read_csv(os.path.join(self.raw_data_path, "Credit card transactions - India - Simple.csv"))
        self.credit_card_reward_df = pd.read_csv(os.path.join(self.raw_data_path, "credit_card_reward.csv"))
        print("Raw data loaded.")

    def _clean_column_names(self, df):
        df.columns = df.columns.str.lower().str.replace(" ", "_").str.replace("-", "_")
        return df

    def preprocess_bank_churners(self):
        df = self.bank_churners_df.copy()
        df = self._clean_column_names(df)
        # Drop the last two columns as they are related to Naive Bayes Classifier and not needed for features
        df = df.iloc[:, :-2]
        print("BankChurners data preprocessed.")
        return df

    def preprocess_cc_general(self):
        df = self.cc_general_df.copy()
        df = self._clean_column_names(df)
        # Rename cust_id to clientnum for potential merging
        df = df.rename(columns={'cust_id': 'clientnum'})
        # Handle missing values in minimum_payments with the median
        df["minimum_payments"] = df["minimum_payments"].fillna(df["minimum_payments"].median())
        # Handle missing values in credit_limit with the median
        df["credit_limit"] = df["credit_limit"].fillna(df["credit_limit"].median())
        print("CC GENERAL data preprocessed.")
        return df

    def merge_customer_data(self, bank_churners_df, cc_general_df):
        # Normalize clientnum for both dataframes to ensure proper merging
        # For BankChurners, clientnum is already numeric
        # For CC GENERAL, clientnum is like 'C10001', so extract the numeric part
        cc_general_df["clientnum_numeric"] = cc_general_df["clientnum"].apply(lambda x: int(x[1:]) if isinstance(x, str) and x.startswith("C") else x)

        # Create a unified list of all unique client identifiers from both datasets
        all_client_ids = pd.concat([bank_churners_df["clientnum"], cc_general_df["clientnum_numeric"]]).unique()

        # Create a synthetic mapping from original IDs to new master_customer_ids
        id_to_master_id = {original_id: i for i, original_id in enumerate(all_client_ids)}

        # Apply the mapping to both dataframes
        bank_churners_df["master_customer_id"] = bank_churners_df["clientnum"].map(id_to_master_id)
        cc_general_df["master_customer_id"] = cc_general_df["clientnum_numeric"].map(id_to_master_id)

        # Drop the original clientnum columns after mapping
        bank_churners_df = bank_churners_df.drop(columns=["clientnum"])
        cc_general_df = cc_general_df.drop(columns=["clientnum", "clientnum_numeric"])

        # Merge the two dataframes on the newly created master_customer_id
        # Use an outer merge to keep all customers from both datasets
        customer_features_df = pd.merge(bank_churners_df, cc_general_df,
                                        on="master_customer_id", how="outer", suffixes=("_churn", "_general"))

        print("Customer data merged.")
        return customer_features_df

    def preprocess_india_transactions(self):
        df = self.india_transactions_df.copy()
        df = self._clean_column_names(df)
        # Convert 'date' to datetime objects for potential time-based aggregations
        df["date"] = pd.to_datetime(df["date"], format="%d-%b-%y")
        print("India transactions data preprocessed.")
        return df

    def stochastic_transaction_mapping(self, customer_features_df, india_transactions_df):
        print("Performing stochastic transaction mapping...")

        # 1. Define "High-Income" users (from customer_features_df, originally BankChurners data)
        high_income_categories = ["$80K - $120K", "$120K +"]
        high_income_customers = customer_features_df[customer_features_df["income_category"].isin(high_income_categories)]

        if high_income_customers.empty:
            print("No high-income customers found for stochastic mapping. Skipping.")
            return customer_features_df

        # 2. Define "High-Value" transactions (from india_transactions_df)
        # Let's define high-value as transactions above the 75th percentile of the 'amount'
        high_value_threshold = india_transactions_df["amount"].quantile(0.75)
        high_value_transactions = india_transactions_df[india_transactions_df["amount"] >= high_value_threshold]

        if high_value_transactions.empty:
            print("No high-value transactions found for stochastic mapping. Skipping.")
            return customer_features_df
        
        # Aggregate high-value transactions by expense type and card type
        # This creates 'spending patterns' rather than individual transactions
        aggregated_high_value_spending = high_value_transactions.groupby(["exp_type", "card_type"])["amount"].sum().reset_index()
        aggregated_high_value_spending.rename(columns={"amount": "total_high_value_spent"}, inplace=True)

        # Create synthetic spending features for each high-income customer
        # This is a simplified stochastic mapping: distribute these aggregated spending patterns
        # to high-income customers. For a more sophisticated approach, one might use a more complex
        # probability distribution or matching algorithm based on other demographics.
        enriched_spending_features = []
        for _, customer in high_income_customers.iterrows():
            # Randomly pick a few aggregated spending patterns to assign to this customer
            num_patterns_to_assign = np.random.randint(1, min(4, len(aggregated_high_value_spending) + 1))
            assigned_patterns = aggregated_high_value_spending.sample(n=num_patterns_to_assign, replace=True)
            
            for _, pattern in assigned_patterns.iterrows():
                enriched_spending_features.append({
                    "master_customer_id": customer["master_customer_id"],
                    "synthetic_exp_type": pattern["exp_type"],
                    "synthetic_card_type": pattern["card_type"],
                    "synthetic_total_high_value_spent": pattern["total_high_value_spent"]
                })
        
        if not enriched_spending_features:
            print("No synthetic spending features generated. Skipping integration.")
            return customer_features_df

        enriched_spending_df = pd.DataFrame(enriched_spending_features)
        
        # Now, how to integrate this back into the customer_features_df?
        # Option 1: Pivot the enriched_spending_df to widen it (e.g., total_high_value_spent_bills, total_high_value_spent_travel)
        # This makes the customer_features_df wider but keeps one row per customer.
        # Let's go with this approach for a flatter feature store.

        # Aggregate the synthetic spending features by master_customer_id and synthetic_exp_type
        # To avoid multiple columns for 'synthetic_card_type', we can just focus on total spent by expense type.
        pivot_df = enriched_spending_df.groupby(["master_customer_id", "synthetic_exp_type"])

        # To handle the 'date' column with 'errors=coerce', the parameter `errors` is no longer supported 
        # for `pd.to_datetime`. If there are parsing errors, they are now propagated.
        # To fix this, I am removing the 'format' argument for `pd.to_datetime` since the values are already
        # being parsed by `pd.to_datetime`. 
        pivot_df = enriched_spending_df.pivot_table(index="master_customer_id", 
                                                columns="synthetic_exp_type", 
                                                values="synthetic_total_high_value_spent", 
                                                aggfunc="sum").add_prefix("high_value_spent_").reset_index()

        customer_features_df = pd.merge(customer_features_df, pivot_df, on="master_customer_id", how="left")
        customer_features_df = customer_features_df.fillna(0) # Fill NaNs from left merge with 0 for new spending features

        print("Stochastic transaction mapping complete.")
        return customer_features_df

    def preprocess_card_catalog(self):
        df = self.credit_card_reward_df.copy()
        df = self._clean_column_names(df)
        print("Credit card reward data preprocessed.")
        return df

    def create_master_feature_store(self):
        self.load_data()

        bank_churners_processed = self.preprocess_bank_churners()
        cc_general_processed = self.preprocess_cc_general()
        customer_features = self.merge_customer_data(bank_churners_processed, cc_general_processed)
        
        india_transactions_processed = self.preprocess_india_transactions()
        self.master_feature_store = self.stochastic_transaction_mapping(customer_features, india_transactions_processed)

        self.credit_card_reward_df = self.preprocess_card_catalog() # Preprocess the card catalog as well

        print("Master Feature Store created successfully.")
        return self.master_feature_store, self.credit_card_reward_df

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    master_df, card_catalog_df = preprocessor.create_master_feature_store()
    
    # --- ADD THIS PART TO SAVE THE FILES ---
    # Create the directory if it doesn't exist
    os.makedirs("data/processed", exist_ok=True)
    
    # Save the Master Feature Store
    master_df.to_csv("data/processed/master_features.csv", index=False)
    print("SUCCESS: Saved master_features.csv to data/processed/")
    
    # Save the Processed Card Catalog
    card_catalog_df.to_csv("data/processed/card_catalog_df.csv", index=False)
    print("SUCCESS: Saved card_catalog_df.csv to data/processed/")
    # ---------------------------------------

    print(f"\nMaster Feature Store Shape: {master_df.shape}")