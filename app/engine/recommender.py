import pandas as pd
import numpy as np

class CardRecommender:
    def __init__(self, master_df, card_catalog_df):
        """
        Initializes with the DataFrames produced by your Preprocessor.
        """
        self.master_df = master_df
        self.card_catalog = card_catalog_df

    def get_recommendations(self, customer_id, top_n=3):
        # 1. Fetch User Data
        if customer_id not in self.master_df['master_customer_id'].values:
            return "Customer ID not found."
            
        user = self.master_df[self.master_df['master_customer_id'] == customer_id].iloc[0]
        
        # 2. Eligibility Filter: Annual Charges vs Income
        # Savvy Logic: We filter cards where the annual fee is > 5% of the user's estimated credit limit
        # This prevents recommending 'Black' cards to people who can't afford the entry fee.
        user_limit = user.get('credit_limit', 50000) # Fallback to 50k if missing
        eligible_cards = self.card_catalog[self.card_catalog['annual_charges_in_inr'] <= (user_limit * 0.05)].copy()

        # 3. The Scoring Engine
        def calculate_card_match(card):
            score = 0
            # Map spending columns to catalog usage
            # Your preprocessor created columns like: high_value_spent_Travel, high_value_spent_Food, etc.
            usage_col = f"high_value_spent_{card['primary_usage_category'].capitalize()}"
            
            # If the user has spend in the card's primary category, give a huge boost
            if usage_col in user.index:
                category_spend = user[usage_col]
                # Calculation: (Spend amount * Reward Rate) / 100
                score += (category_spend * card.get('points_accumulation_rate', 1)) / 100

            # Subtract 10% of the Annual Charge from the score (the 'Cost' penalty)
            score -= (card['annual_charges_in_inr'] * 0.1)
            return score

        eligible_cards['match_score'] = eligible_cards.apply(calculate_card_match, axis=1)
        
        # 4. Sorting & Formatting
        recommendations = eligible_cards.sort_values(by='match_score', ascending=False).head(top_n)
        
        # Add a "Savvy" Explanation string for each
        recommendations['explanation'] = recommendations.apply(
            lambda x: f"Highly recommended for your {x['primary_usage_category']} spending with a net benefit score of {round(x['match_score'], 2)}.", axis=1
        )
        
        return recommendations[['credit_card_name', 'reward_type', 'annual_charges_in_inr', 'explanation']]

# --- Local Manual Test ---
if __name__ == "__main__":
    from preprocessor import DataPreprocessor
    
    # Generate data using your script
    prep = DataPreprocessor()
    m_df, c_df = prep.create_master_feature_store()
    
    # Initialize Recommender
    engine = CardRecommender(m_df, c_df)
    
    # Test with a high-income user (who should have stochastic spending)
    # Finding a user who actually has spending data:
    test_user_id = m_df[m_df['high_value_spent_Travel'] > 0]['master_customer_id'].iloc[0]
    
    print(f"\n--- TOP RECOMMENDATIONS FOR CUSTOMER {test_user_id} ---")
    print(engine.get_recommendations(test_user_id))