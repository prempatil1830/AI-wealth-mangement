"""
excel_parser_tool.py
---------------------
Parses user-uploaded Excel (.xlsx) and CSV files containing portfolio/investment data.
Handles messy real-world formats — auto-detects columns, normalizes data, validates tickers.

Libraries used:
  - pandas     : reading Excel/CSV, DataFrame manipulation
  - openpyxl   : Excel file engine used under the hood by pandas
  - yfinance   : validates that detected tickers are real
  - re         : regex for fuzzy column name matching
"""

import re
import pandas as pd
import yfinance as yf
from typing import Optional


# ─────────────────────────────────────────────
# COLUMN KEYWORD MAPS
# Maps "what the column means" → list of possible user-given column names
# This handles cases where users name columns differently
# e.g., "Stock", "Symbol", "Ticker", "Scrip" all mean the same thing
# ─────────────────────────────────────────────
COLUMN_KEYWORD_MAP = {
    "ticker":   ["ticker", "symbol", "stock", "scrip", "asset name", "company name", "asset", "security", "instrument"],
    "quantity": ["quantity", "qty", "units", "shares", "holdings", "no of shares", "num shares"],
    "avg_price":["avg price", "average price", "buy price", "cost price", "purchase price", "avg cost", "avg_price"],
    "current_price": ["current price", "ltp", "last price", "market price", "cmp", "price"],
    "current_value": ["current value", "market value", "value", "amount", "portfolio value", "mkt val"],
    "weight":   ["weight", "allocation", "%", "percentage", "proportion", "% weight"],
    "pnl":      ["pnl", "p&l", "profit", "gain", "loss", "profit & loss", "unrealized"],
}


def load_file(file_path: str) -> pd.DataFrame:
    """
    Reads .xlsx, .xls, or .csv file into a pandas DataFrame.

    Args:
        file_path: path to the uploaded file

    Returns:
        Raw DataFrame as-is from the file

    Raises:
        ValueError: if file format is not supported
    """
    ext = file_path.split(".")[-1].lower()

    if ext in ["xlsx", "xls"]:
        # engine="openpyxl" handles modern Excel formats
        df = pd.read_excel(file_path, engine="openpyxl")
    elif ext == "csv":
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported file format: .{ext}. Please upload .xlsx, .xls, or .csv")

    # Drop fully empty rows/columns that Excel files often have
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)

    return df


def detect_column_schema(df: pd.DataFrame) -> dict:
    """
    Auto-detects which column in the DataFrame maps to which financial concept.
    Uses fuzzy keyword matching — handles messy, real-world column names.

    Example:
        User's column "Scrip"     → maps to "ticker"
        User's column "Mkt Val"   → maps to "current_value"
        User's column "No. Units" → maps to "quantity"

    Args:
        df: raw DataFrame from load_file()

    Returns:
        schema dict like:
        {
          "ticker": "Scrip",
          "quantity": "No. Units",
          "current_value": "Mkt Val",
          ...
        }
        Keys are our standard names, values are actual column names in the file.
    """
    schema = {}
    # Normalize actual column names to lowercase for comparison
    actual_cols = {col.lower().strip(): col for col in df.columns}

    for concept, keywords in COLUMN_KEYWORD_MAP.items():
        for keyword in keywords:
            # Check for substring match: "no. of shares" contains "shares"
            for normalized_col, original_col in actual_cols.items():
                if keyword in normalized_col or normalized_col in keyword:
                    if concept not in schema:  # first match wins
                        schema[concept] = original_col
                        break

    return schema


def normalize_holdings(df: pd.DataFrame, schema: dict) -> list[dict]:
    """
    Converts the raw DataFrame + schema into a clean, standardized list of holdings.
    Every holding will have the same keys regardless of original file format.

    Args:
        df:     raw DataFrame
        schema: output of detect_column_schema()

    Returns:
        List of dicts, each representing one holding:
        [
          {
            "ticker": "AAPL",
            "quantity": 50,
            "avg_price": 150.0,
            "current_price": 189.5,
            "current_value": 9475.0,
            "weight": 0.35,
            "pnl": 1975.0,
            "pnl_pct": 0.263
          },
          ...
        ]
    """
    holdings = []

    for _, row in df.iterrows():
        holding = {}

        # Extract ticker — strip whitespace and uppercase
        if "ticker" in schema:
            raw_ticker = str(row[schema["ticker"]]).strip().upper()
            # Remove common suffixes like ".NS" (NSE India), ".BO" (BSE India)
            holding["ticker"] = re.sub(r"\.(NS|BO|BSE|NSE)$", "", raw_ticker)
        else:
            continue  # skip rows with no identifiable ticker

        # Skip rows where ticker looks like a header or empty
        if not holding["ticker"] or holding["ticker"] in ["NAN", "NONE", "TICKER", "SYMBOL"]:
            continue

        # Extract numeric fields safely with get_numeric()
        holding["quantity"]      = _get_numeric(row, schema, "quantity")
        holding["avg_price"]     = _get_numeric(row, schema, "avg_price")
        holding["current_price"] = _get_numeric(row, schema, "current_price")
        holding["current_value"] = _get_numeric(row, schema, "current_value")
        holding["weight"]        = _get_numeric(row, schema, "weight")
        holding["pnl"]           = _get_numeric(row, schema, "pnl")

        # Derive missing fields if possible
        # If current_price is missing but current_value + quantity exist -> calculate it
        if not holding["current_price"] and holding["current_value"] and holding["quantity"]:
            holding["current_price"] = holding["current_value"] / holding["quantity"]

        # If avg_price is missing, fallback to current_price
        if not holding["avg_price"] and holding["current_price"]:
            holding["avg_price"] = holding["current_price"]

        # If current_value is missing but quantity + current_price exist → calculate it
        if not holding["current_value"] and holding["quantity"] and holding["current_price"]:
            holding["current_value"] = holding["quantity"] * holding["current_price"]

        # If pnl is missing but avg_price + current_price exist → calculate it
        if not holding["pnl"] and holding["avg_price"] and holding["current_price"] and holding["quantity"]:
            holding["pnl"] = (holding["current_price"] - holding["avg_price"]) * holding["quantity"]

        # pnl_pct = percentage return
        if holding["pnl"] and holding["avg_price"] and holding["quantity"] and holding["avg_price"] > 0:
            cost_basis = holding["avg_price"] * holding["quantity"]
            holding["pnl_pct"] = holding["pnl"] / cost_basis
        else:
            holding["pnl_pct"] = None

        holdings.append(holding)

    return holdings


def calculate_weights(holdings: list[dict]) -> list[dict]:
    """
    If portfolio weights are missing from the file, calculates them
    from current_value of each holding.

    Weight of stock = its current_value / total portfolio value

    Args:
        holdings: list from normalize_holdings()

    Returns:
        Same list but with weight field filled in for all holdings
    """
    # Only recalculate if weights are all missing
    if all(h.get("weight") for h in holdings):
        return holdings  # weights already present

    total_value = sum(h.get("current_value") or 0 for h in holdings)

    if total_value == 0:
        return holdings  # can't calculate without values

    for h in holdings:
        val = h.get("current_value") or 0
        h["weight"] = round(val / total_value, 4)

    return holdings


def validate_tickers(holdings: list[dict]) -> tuple[list[dict], list[str]]:
    """
    Checks each ticker against yfinance to confirm it's a real, tradeable asset.
    Separates valid holdings from unrecognized ones.

    Args:
        holdings: list from normalize_holdings()

    Returns:
        Tuple of:
          - valid_holdings:   list of holdings with confirmed real tickers
          - invalid_tickers:  list of ticker strings that couldn't be verified
    """
    valid = []
    invalid = []

    for h in holdings:
        ticker = h["ticker"]
        try:
            # yfinance returns an empty dict for unknown tickers
            info = yf.Ticker(ticker).fast_info
            # fast_info has 'last_price' only for known tickers
            if hasattr(info, "last_price") and info.last_price:
                pass
            else:
                invalid.append(ticker)
        except Exception:
            invalid.append(ticker)
            
        # KEEP ALL HOLDINGS: we do not want to delete user's custom assets (like mutual funds) 
        # just because yfinance doesn't know them.
        valid.append(h)

    return valid, invalid


def parse_excel_portfolio(file_path: str) -> dict:
    """
    MAIN ENTRY POINT for this tool.
    Orchestrates the full parsing pipeline:
      load → detect schema → normalize → calculate weights → validate

    Args:
        file_path: path to uploaded .xlsx or .csv file

    Returns:
        {
          "holdings": [ ...list of clean holding dicts... ],
          "total_value": 125000.0,
          "num_holdings": 5,
          "invalid_tickers": ["XYZ123"],   ← tickers we couldn't verify
          "schema_detected": { "ticker": "Scrip", ... },
          "raw_columns": ["Scrip", "Qty", ...]
        }
    """
    # Step 1 — Load file into DataFrame
    df = load_file(file_path)

    # Step 2 — Auto-detect which column is which
    schema = detect_column_schema(df)

    # Step 3 — Normalize into standard holding format
    holdings = normalize_holdings(df, schema)

    # Step 4 — Fill in portfolio weights if missing
    holdings = calculate_weights(holdings)

    # Step 5 — Validate tickers against yfinance
    valid_holdings, invalid_tickers = validate_tickers(holdings)

    # Step 6 — Compute summary stats
    total_value = sum(h.get("current_value") or 0 for h in valid_holdings)

    # Step 7 — Detect currency
    currency = "USD"
    for col in df.columns:
        col_lower = str(col).lower()
        if "inr" in col_lower or "₹" in col_lower or "rs" in col_lower:
            currency = "INR"
            break
        elif "eur" in col_lower or "€" in col_lower:
            currency = "EUR"
            break
        elif "gbp" in col_lower or "£" in col_lower:
            currency = "GBP"
            break

    return {
        "holdings":        valid_holdings,
        "currency":        currency,
        "total_value":     round(total_value, 2),
        "num_holdings":    len(valid_holdings),
        "invalid_tickers": invalid_tickers,
        "schema_detected": schema,
        "raw_columns":     list(df.columns),
    }


# ─────────────────────────────────────────────
# PRIVATE HELPER
# ─────────────────────────────────────────────

def _get_numeric(row: pd.Series, schema: dict, concept: str) -> Optional[float]:
    """
    Safely extracts a numeric value from a DataFrame row using the schema mapping.
    Returns None (not 0) if the field is missing or not a number.
    This distinction matters: 0 could be a valid value (e.g., zero PnL).
    """
    if concept not in schema:
        return None
    val = row.get(schema[concept])
    if pd.isna(val):
        return None
    try:
        # Remove commas and currency symbols before converting
        # e.g., "₹1,23,456.78" → 123456.78
        cleaned = re.sub(r"[₹$,€£]", "", str(val)).strip()
        return float(cleaned)
    except (ValueError, TypeError):
        return None