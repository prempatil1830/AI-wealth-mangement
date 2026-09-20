"""
pdf_parser_tool.py
-------------------
Parses user-uploaded PDF files — broker statements, investment reports, mutual fund factsheets.
Two modes:
  1. STRUCTURED parsing  → extracts holdings tables from PDFs (like broker statements)
  2. UNSTRUCTURED parsing → extracts raw text for RAG Q&A (like research reports)

Libraries used:
  - pdfplumber  : best library for extracting tables + text from PDFs
  - re          : regex for cleaning and pattern matching
  - pandas      : converts extracted tables into DataFrames
"""

import re
import pdfplumber
import pandas as pd
from typing import Optional


# ─────────────────────────────────────────────
# KNOWN BROKER FORMAT SIGNATURES
# Different brokers structure their PDFs differently.
# We detect which broker's PDF it is so we can apply the right parsing logic.
# ─────────────────────────────────────────────
BROKER_SIGNATURES = {
    "zerodha":    ["zerodha", "kite", "holdings report"],
    "groww":      ["groww", "groww securities"],
    "etmoney":    ["et money", "etmoney", "timesprime"],
    "fidelity":   ["fidelity", "fidelity investments"],
    "schwab":     ["charles schwab", "schwab"],
    "robinhood":  ["robinhood"],
    "interactive":["interactive brokers", "ibkr"],
}


def load_pdf(file_path: str) -> pdfplumber.PDF:
    """
    Opens a PDF file using pdfplumber.

    Args:
        file_path: path to the uploaded .pdf file

    Returns:
        pdfplumber PDF object (iterable by pages)

    Note:
        Always use as context manager (with statement) in real usage.
        Returned here for flexible downstream use.
    """
    return pdfplumber.open(file_path)


def detect_broker(file_path: str) -> str:
    """
    Reads the first page of the PDF to detect which broker/platform generated it.
    Uses text signature matching against known broker keywords.

    Args:
        file_path: path to PDF

    Returns:
        broker name string like "zerodha", "groww", or "unknown"
    """
    with pdfplumber.open(file_path) as pdf:
        # Read first page text only — broker name always appears here
        first_page_text = pdf.pages[0].extract_text() or ""
        first_page_lower = first_page_text.lower()

    for broker, signatures in BROKER_SIGNATURES.items():
        for sig in signatures:
            if sig in first_page_lower:
                return broker

    return "unknown"


def extract_tables_from_pdf(file_path: str) -> list[pd.DataFrame]:
    """
    Scans every page of the PDF and extracts ALL tables found.
    Uses pdfplumber's built-in table detection algorithm.

    Each table is returned as a pandas DataFrame with:
    - First row as header (if it looks like a header)
    - Remaining rows as data

    Args:
        file_path: path to PDF

    Returns:
        List of DataFrames, one per table found across all pages.
        Empty list if no tables detected.
    """
    all_tables = []

    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            # extract_tables() returns list of lists (rows × columns)
            tables = page.extract_tables()

            for raw_table in tables:
                if not raw_table or len(raw_table) < 2:
                    continue  # skip empty or single-row tables

                # First row is likely the header
                header = raw_table[0]
                rows   = raw_table[1:]

                # Clean: replace None with empty string
                header = [str(h).strip() if h else "" for h in header]
                rows   = [[str(cell).strip() if cell else "" for cell in row] for row in rows]

                # Build DataFrame
                try:
                    df = pd.DataFrame(rows, columns=header)
                    # Drop columns with no header (unnamed)
                    df = df.loc[:, df.columns != ""]
                    df["_source_page"] = page_num + 1  # track which page this came from
                    all_tables.append(df)
                except Exception:
                    continue  # malformed table — skip

    return all_tables


def identify_holdings_table(tables: list[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    From multiple extracted tables, identifies which one contains
    the actual portfolio holdings / stock positions.

    Strategy: looks for tables whose columns contain investment-related keywords.

    Args:
        tables: list of DataFrames from extract_tables_from_pdf()

    Returns:
        The most likely holdings table as a DataFrame, or None if not found.
    """
    # Keywords that signal a table contains portfolio holdings
    holdings_keywords = [
        "ticker", "symbol", "stock", "scrip", "isin",
        "quantity", "shares", "units", "qty",
        "value", "amount", "price", "nav"
    ]

    best_table = None
    best_score = 0

    for df in tables:
        # Score each table by how many holdings keywords appear in its column names
        col_text = " ".join(df.columns).lower()
        score = sum(1 for kw in holdings_keywords if kw in col_text)

        # Also boost score if table has enough rows to be a real holdings list
        if len(df) > 3:
            score += 1

        if score > best_score:
            best_score = score
            best_table = df

    # Only return if score is meaningful (at least 2 keyword matches)
    return best_table if best_score >= 2 else None


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extracts ALL text content from a PDF (all pages combined).
    Used for unstructured PDFs like research reports, annual reports,
    investment newsletters — feeds into the RAG pipeline.

    Args:
        file_path: path to PDF

    Returns:
        Full text as a single string, pages separated by newlines.
    """
    full_text = []

    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text.append(text.strip())

    return "\n\n".join(full_text)


def chunk_text_for_rag(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Splits extracted text into overlapping chunks for RAG embedding.

    Why overlapping?
        If a sentence spans a chunk boundary, overlap ensures it appears
        fully in at least one chunk → no information loss at boundaries.

    Args:
        text:       full extracted text string
        chunk_size: target number of words per chunk (default 500)
        overlap:    number of words to repeat at the start of the next chunk

    Returns:
        List of text chunks ready for embedding.

    Example:
        chunk_size=500, overlap=50 →
        chunk1: words 0–499
        chunk2: words 450–949   ← 50-word overlap with chunk1
        chunk3: words 900–1399
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap  # move forward by (chunk_size - overlap)

    return chunks


def extract_key_entities_from_text(text: str) -> dict:
    """
    Uses regex patterns to extract key financial entities from unstructured text.
    This runs even on narrative PDFs (reports, letters) to surface useful data.

    Extracts:
      - Ticker mentions (uppercase 2–5 letter words like AAPL, MSFT)
      - Monetary amounts (₹10,000 / $5,000 / 1.2 Cr / 500K)
      - Percentages (12.5%, -3.2%)
      - Date mentions

    Args:
        text: raw extracted PDF text

    Returns:
        {
          "tickers":     ["AAPL", "MSFT", "RELIANCE"],
          "amounts":     ["$50,000", "₹1,23,456"],
          "percentages": ["12.5%", "-3.2%"],
          "dates":       ["March 2024", "FY 2023-24"]
        }
    """
    # Ticker pattern: 2–5 uppercase letters, standalone word
    # Excludes common English words like "AT", "BE", "IT", "OR"
    COMMON_WORDS = {"AT", "BE", "IT", "OR", "IN", "TO", "OF", "IS", "BY", "ON", "UP"}
    ticker_pattern = r'\b[A-Z]{2,5}\b'
    raw_tickers = re.findall(ticker_pattern, text)
    tickers = list(set(t for t in raw_tickers if t not in COMMON_WORDS))

    # Monetary amounts: supports $, ₹, Cr (crore), L (lakh), K (thousand)
    amount_pattern = r'[₹$€£][\d,]+(?:\.\d+)?(?:\s?(?:Cr|L|K|M|B))?|\b\d+(?:\.\d+)?\s?(?:crore|lakh|thousand|million|billion)\b'
    amounts = re.findall(amount_pattern, text, re.IGNORECASE)

    # Percentages: positive and negative
    pct_pattern = r'-?\d+(?:\.\d+)?%'
    percentages = re.findall(pct_pattern, text)

    # Date patterns: "March 2024", "FY 2023-24", "Q3 2024"
    date_pattern = r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}\b|\bFY\s?\d{2,4}[-–]\d{2,4}\b|\bQ[1-4]\s+\d{4}\b'
    dates = re.findall(date_pattern, text)

    return {
        "tickers":     tickers[:30],       # cap at 30 to avoid noise
        "amounts":     list(set(amounts)),
        "percentages": list(set(percentages)),
        "dates":       list(set(dates)),
    }


def parse_pdf_portfolio(file_path: str) -> dict:
    """
    MAIN ENTRY POINT for this tool.
    Handles both structured (broker statements) and unstructured (reports) PDFs.

    Pipeline:
      1. Detect broker type
      2. Extract all tables → find holdings table
      3. If holdings table found → parse like Excel (structured mode)
      4. Always extract full text → for RAG + key entity extraction

    Args:
        file_path: path to uploaded .pdf file

    Returns:
        {
          "mode":          "structured" | "unstructured",
          "broker":        "zerodha" | "unknown" | ...,
          "holdings_df":   DataFrame or None,
          "full_text":     str,
          "text_chunks":   [str, ...],       ← ready for RAG embedding
          "key_entities":  { tickers, amounts, percentages, dates },
          "tables_found":  int
        }
    """
    result = {}

    # Step 1 — Detect broker
    result["broker"] = detect_broker(file_path)

    # Step 2 — Extract all tables
    tables = extract_tables_from_pdf(file_path)
    result["tables_found"] = len(tables)

    # Step 3 — Try to find a holdings table
    holdings_df = identify_holdings_table(tables)

    if holdings_df is not None:
        result["mode"]        = "structured"
        result["holdings_df"] = holdings_df
    else:
        result["mode"]        = "unstructured"
        result["holdings_df"] = None

    # Step 4 — Always extract full text (for RAG + entities)
    full_text = extract_text_from_pdf(file_path)
    result["full_text"]    = full_text
    result["text_chunks"]  = chunk_text_for_rag(full_text)
    result["key_entities"] = extract_key_entities_from_text(full_text)

    return result