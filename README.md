# Mini AI Call Insight Agent

> **Design Choices:** This agent uses **scikit-learn TF-IDF** for local, zero-cost retrieval and **Groq's free API** (`llama-3.3-70b-versatile`) for LLM generation. Vector search is a plain **NumPy cosine similarity** over TF-IDF vectors — lightweight and perfectly sufficient for a 20-document corpus. Tool calling uses Groq's native function-calling API with a keyword-based fallback, so the agent still works even when the model does not return structured tool calls.

---

## Project Structure

```
mini_call_agent/
├── agent.py              # Main agent (RAG + Tools + Agent Loop)
├── data/
│   └── Call_Dataset.xlsx  # 20 simulated call transcripts
├── test_components.py     # Optional offline smoke test for data/tool loading
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

---

## Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Groq API key (free)

Get a free key at: https://console.groq.com/keys

**Windows (CMD):**

```cmd
set GROQ_API_KEY=your_groq_key_here
```

**Windows (PowerShell):**

```powershell
$env:GROQ_API_KEY = "your_groq_key_here"
```

**Linux / Mac:**

```bash
export GROQ_API_KEY=your_groq_key_here
```

### 3. Run the agent

```bash
python agent.py
```

The agent starts an interactive CLI loop. Type your question and press Enter. Type `exit` to quit.

### 4. Optional: run the smoke test

If you want a quick offline check that the dataset and lookup tables load correctly, run:

```bash
python test_components.py
```

This file is not required for normal use. It is a manual sanity check, not a formal test suite.

---

## Architecture Overview

```
User Query
    │
    ▼
┌──────────────────────────┐
│   1. RAG Retrieval       │  ← sentence-transformers (local)
│   Top-2 similar calls    │  ← NumPy cosine similarity
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│   2. Broad Query Check   │  ← Full dataset scan for
│   (unresolved/escalated) │    outcome-based questions
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│   3. LLM + Tool Calling  │  ← HuggingFace Inference API
│   • get_call_outcome()   │  ← Dict lookup
│   • get_sentiment_summary│  ← Keyword heuristics
└──────────┬───────────────┘
           │
           ▼
     Grounded Answer
```

### Components

| Component    | Technology                             | Purpose                                    |
| ------------ | -------------------------------------- | ------------------------------------------ |
| Retrieval    | `scikit-learn` TF-IDF                  | Local, fast keyword/phrase matching        |
| Vector Store | NumPy array + cosine similarity        | In-memory retrieal                         |
| LLM          | `llama-3.3-70b-versatile` via Groq API | Grounded answer generation                 |
| Tool 1       | `get_call_outcome(call_id)`            | Returns Resolved/Unresolved/Escalated      |
| Tool 2       | `get_sentiment_summary(call_id)`       | Returns Positive/Negative/Neutral + reason |

---

## Example Queries & Outputs

### Example 1: "What happened in CALL_003?"

```Your question: What happened in CALL_003?

 Processing ...

 Agent:
In CALL_003, the customer asked about EMI options for a ₹45,000 laptop purchase.
The agent explained that EMI is available only on select credit cards and provided
partial information. However, the customer's query was not fully resolved as the
agent could not confirm eligibility for the customer's specific card.
Outcome: Unresolved.
```

---

## 📝 LLM / API Used

- **LLM:** `llama-3.3-70b-versatile` via Groq's API (free tier)
- **Retrieval:** `scikit-learn` TF-IDF with NumPy cosine similarity
- **Cost:** $0 for local retrieval; Groq depends on your free-tier usage limits

---

## ⚙️ Notes

- No frontend required — this is a CLI application.
- No external frameworks (LangChain, LlamaIndex) used — built from scratch.
- The agent handles tool calling natively via Groq's API, with a keyword-based fallback.
- `test_components.py` is optional and only used as a quick offline sanity check.
- Broad queries (e.g., "which calls were escalated?") trigger a full dataset scan alongside RAG.
