from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.recommender import recommend_items
from src.recommender_user import recommend_items_user_based
from src.recommender_svd import train_svd, recommend_items_svd
from src.evaluation import train_test_split_interactions, precision_recall_curve
import matplotlib.pyplot as plt


df = load_data("data/raw/simulated_interactions.csv")
train_df, test_df = train_test_split_interactions(df)
train_matrix = preprocess_data(train_df)
test_matrix = preprocess_data(test_df)

#  Item-based
df_item = precision_recall_curve(train_matrix, test_matrix, recommender_fn=recommend_items)

#  User-based
df_user = precision_recall_curve(train_matrix, test_matrix, recommender_fn=recommend_items_user_based)

# SVD
svd_matrix = train_svd(train_matrix)
df_svd = precision_recall_curve(
    svd_matrix, 
    test_matrix, 
    recommender_fn=lambda m, u, top_n=5: recommend_items_svd(m, u, top_n=top_n)
)

plt.plot(df_item["k"], df_item["precision"], label="Item-based Precision")
plt.plot(df_user["k"], df_user["precision"], label="User-based Precision")
plt.plot(df_svd["k"], df_svd["precision"], label="SVD Precision")
plt.xlabel("K")
plt.ylabel("Precision")
plt.legend()
plt.show()

plt.plot(df_item["k"], df_item["recall"], label="Item-based Recall")
plt.plot(df_user["k"], df_user["recall"], label="User-based Recall")
plt.plot(df_svd["k"], df_svd["recall"], label="SVD Recall")
plt.xlabel("K")
plt.ylabel("Recall")
plt.legend()
plt.show()
