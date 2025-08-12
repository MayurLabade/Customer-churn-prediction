import os
import pandas as pd

def safe_read_csv(path):
    """
    Safely read a CSV or Excel file into a DataFrame.
    Supports:
    - UTF-8 CSV
    - Latin1/Windows encoded CSV
    - XLS/XLSX Excel files
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Put your CSV or Excel file in data/.")

    # Handle Excel files directly
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)

    # Try reading CSV with UTF-8 first
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        # Retry with latin1 encoding for Windows files
        try:
            return pd.read_csv(path, encoding="latin1")
        except pd.errors.ParserError:
            # Try common alternative delimiters like ;
            return pd.read_csv(path, encoding="latin1", sep=";")

def ensure_dir(path):
    """
    Create a directory if it doesn't exist.
    """
    os.makedirs(path, exist_ok=True)
