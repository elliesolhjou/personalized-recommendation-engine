import pandas as pd

def load_data(path: str):
    df = pd.read_csv(path)
    df.columns = [col.lower().strip() for col in df.columns]

    expected_cols = {"user_id", "item_id", "interaction", "timestamp"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")
    
    return df