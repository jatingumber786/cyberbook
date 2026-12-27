"""Shared preprocessing and dataset validation utilities."""
from pathlib import Path
import pandas as pd
from scipy.io import arff


def load_dataset(path: str, target: str):
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"Dataset not found: {file}. See README.md for expected format.")
    if file.suffix.lower() == '.arff':
        raw, _ = arff.loadarff(file)
        frame = pd.DataFrame(raw)
        frame.columns = [str(c).strip() for c in frame.columns]
        for col in frame.select_dtypes(include='object').columns:
            frame[col] = frame[col].map(lambda value: value.decode('utf-8') if isinstance(value, bytes) else value)
        for col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors='raise')
    else:
        frame = pd.read_csv(file)
    if target not in frame:
        raise ValueError(f"Target column {target!r} not found. Available: {list(frame.columns)}")
    if frame.empty or frame[target].nunique() < 2:
        raise ValueError("Dataset must contain rows from at least two classes.")
    y = frame.pop(target)
    # UCI encoding: Result=-1 is phishing, Result=1 is legitimate.
    if set(pd.Series(y).dropna().unique()).issubset({-1, 1}):
        y = (y == -1).astype(int)
    if y.isna().any():
        raise ValueError("Target contains missing values; clean or document them first.")
    # Keep numeric URL-derived columns only; fail loudly to avoid silently encoding identifiers.
    non_numeric = frame.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric columns present: {non_numeric}. Remove identifiers or encode explicitly.")
    if frame.isna().all(axis=0).any():
        raise ValueError("At least one feature column is entirely missing.")
    return frame, y
