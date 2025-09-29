import pandas as pd
from sklearn.model_selection import train_test_split



def train_test_split_interactions(df: pd.DataFrame, test_size: float = 0.2):
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
    return train_df, test_df

def precision_k(recommended_items, test_items, k=5):
    # precision at k = relevant recommended items / total recommended items

    recommended_k = [item for item, _ in recommended_items[:k]]
    relevant = set(recommended_k) & set(test_items)
    return len(relevant) / k if k>0 else 0.0


def recall_k(recommended_items, test_items, k=5):
    
    # recall@K = relevant recommended items / total relevant test items
    recommended_k = [item for item, _ in recommended_items[:k]]
    relevant = set(recommended_k) & set (test_items)
    return len(relevant) / len(test_items) if len(test_items) > 0 else 0.0


def evaluate_all_users(train_matrix, test_matrix, k=5, recommender_fn=None):
    precisions = []
    recalls = []
    for user_id in set(train_matrix.index) & set(test_matrix.index):
        
        recommended = recommender_fn(train_matrix, user_id, top_n=k)

        # Ground-truth test items
        test_items = test_matrix.loc[user_id][test_matrix.loc[user_id] > 0].index.tolist()

        if len(test_items) == 0:
            continue

       
        p_at_k = precision_k(recommended, test_items, k)
        r_at_k = recall_k(recommended, test_items, k)

        precisions.append(p_at_k)
        recalls.append(r_at_k)

    avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0

    return avg_precision, avg_recall


def precision_recall_curve(train_matrix, test_matrix, recommender_fn, ks=[1, 3, 5, 10]):
    """
    Compute average Precision@K and Recall@K for multiple values of K.
    """
    results = {"k": [], "precision": [], "recall": []}

    for k in ks:
        avg_p, avg_r = evaluate_all_users(train_matrix, test_matrix, k=k, recommender_fn=recommender_fn)
        results["k"].append(k)
        results["precision"].append(avg_p)
        results["recall"].append(avg_r)

    return pd.DataFrame(results)
