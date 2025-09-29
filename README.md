# Personalized Recommendation Engine

A recommendation system built on simulated user–item interactions.  
Implements **item-based collaborative filtering, user-based collaborative filtering, and matrix factorization (SVD)**, with evaluation using **Precision@K and Recall@K**.

## Features
- End-to-end ML workflow: data preprocessing → model training → recommendations → evaluation
- Algorithms:
  - Item-based Collaborative Filtering
  - User-based Collaborative Filtering
  - Matrix Factorization (SVD)
- Evaluation:
  - Precision@K and Recall@K curves
  - Visualization with Matplotlib

## Project Structure
- `data/` – contains raw data (`simulated_interactions.csv`)
- `src/` – source code (preprocessing, recommenders, evaluation)
- `images/` – plots of Precision@K and Recall@K
- `run_pipeline.py` – runs the recommendation pipeline
- `requirements.txt` – dependencies

## Example Usage

# Clone repo
git clone https://github.com/elliesolhjou/personalized-recommendation-engine.git
cd personalized-recommendation-engine

# Install dependencies
pip install -r requirements.txt

# Run pipeline
python run_pipeline.py

**Precision@K curve**  
![precision-curve](images/precision_curve.png)

**Recall@K curve**  
![recall-curve](images/recall_curve.png)

## Tech Stack

Python, Pandas, NumPy

scikit-learn

Matplotlib, Seaborn