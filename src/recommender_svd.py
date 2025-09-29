import pandas as pd
from sklearn.decomposition import TruncatedSVD

def train_svd(user_item_matrix: pd.DataFrame, n_components=20):

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    latent = svd.fit_transform(user_item_matrix)
    reconstructed = latent.dot(svd.components_)
    return pd.DataFrame(
        reconstructed,
        index=user_item_matrix.index,
        columns=user_item_matrix.columns
    )

def recommend_items_svd(svd_matrix: pd.DataFrame, user_id: int, top_n: int = 5):

    scores = svd_matrix.loc[user_id]
    top_recs = scores.sort_values(ascending=False).head(top_n)
    return list(zip(top_recs.index.tolist(), top_recs.values.tolist()))
