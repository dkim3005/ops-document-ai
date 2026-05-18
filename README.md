# Ops Document AI

Document intelligence for Investment Operations. Two capabilities behind one
interface:

## 1. Trade confirmation extraction

Pulls structured fields out of free-text broker trade confirmations — broker,
account, trade/settlement dates, side, quantity, security, price, gross /
commission / net amounts, and settlement currency — each with a confidence
score. Runs an arithmetic validation (gross = quantity × price) to catch
booking errors before settlement.

## 2. SOP assistant

A retrieval assistant over an operations procedure knowledge base (settlement
fails, NAV recon, corporate actions, cash management, pricing exceptions,
month-end close, wire authorization, onboarding). Ranking is a TF-IDF cosine
match implemented in pure Python — no model download, runs anywhere.

## Stack

- Backend: FastAPI (port 16001)
- Frontend: Next.js 15 (port 16000)

## Run

```bash
python3 api.py
cd web && npm install && npm run build && npm start
```

Open http://localhost:16000

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Service health |
| GET | `/api/samples` | Sample trade confirmations |
| GET | `/api/sops` | SOP knowledge base index |
| POST | `/api/extract` | Extract fields from a confirmation `{text}` |
| POST | `/api/ask` | Retrieve SOP passages `{question}` |
