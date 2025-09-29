import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def recommend_items_user_based(user_item_matrix: pd.DataFrame, user_id: int, top_n: int = 5):
    """
    Recommend items using user-user collaborative filtering.
    Returns a list of (item_id, score) tuples.
    """
    # similarity between users
    similarity_matrix = cosine_similarity(user_item_matrix)
    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=user_item_matrix.index,
        columns=user_item_matrix.index
    )

    # top similar users
    similar_users = similarity_df[user_id].drop(user_id).sort_values(ascending=False)

    # weighted sum of their interactions
    scores = user_item_matrix.loc[similar_users.index].T.dot(similar_users)

    # drop items the user already interacted with
    interacted_items = user_item_matrix.loc[user_id]
    scores = scores[interacted_items == 0]


    top_recs = scores.sort_values(ascending=False).head(top_n)
    return list(zip(top_recs.index.tolist(), top_recs.values.tolist()))
