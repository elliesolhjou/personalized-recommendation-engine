import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# find similarity between items
def recommend_items(user_item_matrix: pd.DataFrame, user_id: int, top_n: int=5):
    similarity_matrix = cosine_similarity(user_item_matrix.T)
    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )
    
    # get items user has interacted with
    user_vector= user_item_matrix.loc[user_id]
    interacted_items = user_vector[user_vector > 0].index.tolist()

    # score new items based on similarity to interacted ones
    scores = similarity_df[interacted_items].sum(axis = 1)
    scores = scores.drop(interacted_items)

    top_recs = scores.sort_values(ascending=False).head(top_n)
    return list(zip(top_recs.index.tolist(), top_recs.values.tolist()))