# 💰 Wealth Management AI

An **Agentic AI-powered** wealth management platform built with FastAPI, LangChain, and Streamlit.

## 🏗️ Architecture

- **Agents** — Multi-agent orchestration (Planner → Financial / Risk / Portfolio agents)
- **Tools** — Market data, risk calculators, portfolio optimizer, news, document loader
- **RAG** — Retrieval-Augmented Generation for document-based Q&A
- **Services** — Business logic for portfolio, risk, and market operations
- **API** — FastAPI backend with versioned REST endpoints
- **Frontend** — Streamlit-based interactive dashboard

## 🚀 Quick Start

```bash
# 1. Create & activate virtual environment
python -m venv wenv
.\wenv\Scripts\activate        # Windows
source wenv/bin/activate       # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env with your API keys

# 4. Run the backend
python run.py

# 5. Run the frontend (separate terminal)
streamlit run frontend/app.py
```

## 📁 Project Structure

```
wealth-management-ai/
├── app/
│   ├── config/          # Settings, constants, logging
│   ├── agents/          # Agentic AI logic
│   ├── tools/           # Tools used by agents
│   ├── rag/             # Retrieval-Augmented Generation
│   ├── models/          # Pydantic data models
│   ├── services/        # Business logic
│   ├── database/        # Database layer
│   ├── api/             # FastAPI backend & routes
│   └── utils/           # Utility functions
├── frontend/            # Streamlit UI
├── data/                # Static & uploaded data
├── tests/               # Unit tests
└── notebooks/           # Jupyter experimentation
```

## 📡 API Endpoints

| Method | Endpoint                  | Description              |
|--------|---------------------------|--------------------------|
| GET    | `/health`                 | Health check             |
| POST   | `/api/v1/chat/`           | Chat with AI advisor     |
| POST   | `/api/v1/portfolio/`      | Portfolio optimization   |
| POST   | `/api/v1/risk/`           | Risk assessment          |

## 🛠️ Tech Stack

- **Backend:** FastAPI, SQLAlchemy, Pydantic
- **AI/LLM:** OpenAI / Google Gemini, LangChain
- **RAG:** FAISS, Embeddings
- **Data:** yfinance, Pandas, NumPy
- **Frontend:** Streamlit, Plotly
- **Testing:** pytest

## 📄 License

MIT License
# AI-wealth-mangement
