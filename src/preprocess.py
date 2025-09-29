import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity


def preprocess_data(df: pd.DataFrame):
    
    mapping = {"click": 1, "save":2, "view":3}
    df["interaction_numeric"] = df["interaction"].map(mapping).fillna(0)
    user_item_matrix = df.pivot_table(
        index = "user_id",
        columns= "item_id",
        values= "interaction_numeric",
        fill_value=0,
        aggfunc="max"

    )

    return user_item_matrix