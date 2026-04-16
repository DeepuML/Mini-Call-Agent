""" Mini AI Call Insight Agent

Design Choices:
1. Embeddings use scikit-learn's TF-IDF vectorizer — runs fully offline, requires
   no GPU, no API key, and no PyTorch installation. TF-IDF captures keyword-level
   semantics which is effective for our 20-document corpus.
2. LLM inference uses Groq's free API with Llama-3.3-70B — a powerful open model
   with native tool-calling support, available at zero cost on Groq's free tier.
3. Vector search uses NumPy cosine similarity over TF-IDF vectors — lightweight
   and perfectly adequate for 20 documents.
4. Tool calling uses Groq's native function-calling API with a keyword-based
   fallback, so the agent works reliably in all situations.
"""

# Importing Libraries

import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq



#  DATA LOADING & PREPARATION

def load_dataset(path: str = "data/Call_Dataset.xlsx") -> pd.DataFrame:
    """
    Load the call transcript dataset from an Excel file.
    Returns a cleaned DataFrame with standardised column names.
    """
    df = pd.read_excel(path, engine="openpyxl")
    df.columns = [col.strip() for col in df.columns]
    df.dropna(subset=["Call ID"], inplace=True)
    return df


def prepare_documents(df: pd.DataFrame) -> list[tuple[str, str]]:
    """
    Build one text chunk per call by concatenating complaint + agent action + outcome.
    Returns a list of (call_id, text_chunk) tuples used as RAG documents.
    """
    documents = []
    for _, row in df.iterrows():
        call_id   = str(row["Call ID"]).strip()
        complaint = str(row["Customer Complaint / Query"]).strip()
        action    = str(row["Agent Action"]).strip()
        outcome   = str(row["Outcome"]).strip()

        text_chunk = (
            f"Call ID: {call_id}. "
            f"Customer Complaint: {complaint} "
            f"Agent Action: {action} "
            f"Outcome: {outcome}"
        )
        documents.append((call_id, text_chunk))
    return documents



# RAG PIPELINE — TF-IDF Embedding & Cosine Retrieval

class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline using TF-IDF vectors.
    - Fits a TF-IDF vectorizer on all call documents at init time.
    - At query time, transforms the query and finds the top-k matches
      by cosine similarity.
    """

    def __init__(self, documents: list[tuple[str, str]]):
        """
        Args:
            documents: list of (call_id, text_chunk) tuples.
        """
        self.documents = documents
        self.texts = [doc[1] for doc in documents]

        print(f"  Building TF-IDF index over {len(self.texts)} documents ...")
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),      # unigrams + bigrams for better matching
            max_features=5000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)
        print(f"  ✓ Index ready  (vocab size: {len(self.vectorizer.vocabulary_)})")

    def retrieve(self, query: str, top_k: int = 2) -> list[dict]:
        """
        Retrieve the top-k most relevant documents for *query*.
        Returns a list of dicts with keys: call_id, text, score.
        """
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                "call_id": self.documents[idx][0],
                "text":    self.documents[idx][1],
                "score":   float(scores[idx]),
            })
        return results



#  TOOLS — get_call_outcome  &  get_sentiment_summary

# Global lookup dicts
CALL_OUTCOMES: dict[str, str] = {}
CALL_DATA: dict[str, dict] = {}


def build_tool_data(df: pd.DataFrame) -> None:
    """Populate the global lookup dictionaries from the DataFrame."""
    global CALL_OUTCOMES, CALL_DATA
    for _, row in df.iterrows():
        call_id   = str(row["Call ID"]).strip()
        complaint = str(row["Customer Complaint / Query"]).strip()
        action    = str(row["Agent Action"]).strip()
        outcome   = str(row["Outcome"]).strip()
        CALL_OUTCOMES[call_id] = outcome
        CALL_DATA[call_id] = {
            "complaint": complaint,
            "action": action,
            "outcome": outcome,
        }


def get_call_outcome(call_id: str) -> str:
    """
    Tool 1: Returns the resolution status of a call.
    Possible values: Resolved / Unresolved / Escalated.
    """
    call_id = call_id.strip().upper()
    if call_id in CALL_OUTCOMES:
        return f"The outcome of {call_id} is: {CALL_OUTCOMES[call_id]}"
    return f"Call ID '{call_id}' not found in the dataset."


def get_sentiment_summary(call_id: str) -> str:
    """
    Tool 2: Returns a one-line sentiment label — Positive, Negative,
    or Neutral — with a brief reason.  Uses keyword heuristics on the
    complaint text and the resolution outcome.
    """
    call_id = call_id.strip().upper()
    if call_id not in CALL_DATA:
        return f"Call ID '{call_id}' not found in the dataset."

    data = CALL_DATA[call_id]
    complaint = data["complaint"].lower()
    outcome   = data["outcome"].lower()

    negative_kw = [
        "upset", "angry", "frustrated", "furious", "disappointed",
        "unhappy", "annoyed", "complained", "worst", "terrible",
        "refused", "threatening", "dissatisfied", "repeated",
        "wrong", "damaged", "missing", "failed", "not received",
        "delay", "overcharged", "unauthorized", "poor", "broken",
        "misleading", "empty", "suspect", "fraud", "cracked",
    ]
    positive_kw = [
        "happy", "satisfied", "pleased", "thank", "good",
        "appreciate", "great", "helpful",
    ]

    neg = sum(1 for kw in negative_kw if kw in complaint)
    pos = sum(1 for kw in positive_kw if kw in complaint)

    if outcome == "resolved":
        pos += 1
    elif outcome in ("unresolved", "escalated"):
        neg += 1

    if neg > pos:
        sentiment, reason = "Negative", "The customer expressed dissatisfaction or frustration in their complaint."
    elif pos > neg:
        sentiment, reason = "Positive", "The customer's issue was addressed satisfactorily."
    else:
        sentiment, reason = "Neutral", "The customer's tone was informational, neither strongly positive nor negative."

    return f"Sentiment for {call_id}: {sentiment} — {reason}"


# Tool schema for Groq function calling 
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_call_outcome",
            "description": (
                "Returns the resolution status (Resolved, Unresolved, or "
                "Escalated) of a specific call. Use when the user asks "
                "about the outcome, status, or resolution of a call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "call_id": {
                        "type": "string",
                        "description": "The Call ID, e.g. 'CALL_003'",
                    }
                },
                "required": ["call_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sentiment_summary",
            "description": (
                "Returns a one-line sentiment label (Positive, Negative, "
                "or Neutral) with a brief reason for a specific call. "
                "Use when the user asks about sentiment, tone, or emotion."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "call_id": {
                        "type": "string",
                        "description": "The Call ID, e.g. 'CALL_005'",
                    }
                },
                "required": ["call_id"],
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "get_call_outcome":     get_call_outcome,
    "get_sentiment_summary": get_sentiment_summary,
}



#  AGENT

class CallInsightAgent:
    """
    Orchestrates RAG retrieval, tool calling, and LLM generation to
    answer questions about customer support call transcripts.
    """

    SYSTEM_PROMPT = (
        "You are an AI assistant that answers questions about customer support "
        "call transcripts from an e-commerce company.\n\n"
        "You have access to two tools:\n"
        "1. get_call_outcome(call_id) — returns Resolved / Unresolved / Escalated.\n"
        "2. get_sentiment_summary(call_id) — returns Positive / Negative / Neutral with reason.\n\n"
        "Rules:\n"
        "- ONLY use information from the provided context or tool results.\n"
        "- Do NOT make up or hallucinate any information.\n"
        "- When referring to specific calls, always mention the Call ID.\n"
        "- Be concise but thorough in your answers.\n"
        "- If the user asks about a call's outcome/status, use get_call_outcome.\n"
        "- If the user asks about sentiment/tone/emotion, use get_sentiment_summary.\n"
    )

    def __init__(self, rag_pipeline: RAGPipeline, groq_client: Groq,
                 model: str = "llama-3.3-70b-versatile"):
        self.rag = rag_pipeline
        self.client = groq_client
        self.model = model

    def process_query(self, query: str) -> str:
        """
        Full agent pipeline:
          1. Retrieve top-2 relevant transcripts via RAG.
          2. Supplement with full-dataset scan for broad queries.
          3. Send to LLM with tool definitions.
          4. Execute any tool calls and return final answer.
        """
        # Step 1: RAG retrieval 
        retrieved = self.rag.retrieve(query, top_k=2)
        context_parts = [
            f"[Retrieved Document {i+1} (similarity: {r['score']:.3f})]:\n{r['text']}"
            for i, r in enumerate(retrieved)
        ]

        # Step 2: Broad query supplement 
        broad = self._handle_broad_query(query)
        if broad:
            context_parts.append(broad)

        context = "\n\n".join(context_parts)

        # Step 3: LLM call with tools 
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user",   "content": f"Context from call transcripts:\n{context}\n\nUser Question: {query}"},
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
                max_tokens=1024,
            )
        except Exception as exc:
            return self._fallback_response(query, context, str(exc))

        msg = response.choices[0].message

        # Step 4: Handle tool calls
        if msg.tool_calls:
            return self._execute_tool_calls(msg, messages)

        return msg.content or "(No response from the model.)"

    def _execute_tool_calls(self, assistant_msg, messages: list) -> str:
        """Execute tool calls requested by the LLM and get a final answer."""
        tool_results = []
        for tc in assistant_msg.tool_calls:
            fname = tc.function.name
            fargs = json.loads(tc.function.arguments)
            if fname in TOOL_FUNCTIONS:
                result = TOOL_FUNCTIONS[fname](**fargs)
                tool_results.append({"tool": fname, "args": fargs, "result": result})
                print(f"  🔧 Tool called: {fname}({fargs}) → {result}")

        # Add assistant message with tool calls to conversation
        messages.append({
            "role": "assistant",
            "content": assistant_msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in assistant_msg.tool_calls
            ],
        })

        # Add tool results
        for i, tc in enumerate(assistant_msg.tool_calls):
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_results[i]["result"] if i < len(tool_results) else "Tool not found.",
            })

        # Final LLM call to synthesise answer
        try:
            final = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1024,
            )
            return final.choices[0].message.content
        except Exception:
            return "\n".join(r["result"] for r in tool_results)

    def _handle_broad_query(self, query: str) -> str:
        """Supplement RAG with full dataset scan for broad queries."""
        q = query.lower()
        matching_ids = []
        label = ""

        if any(kw in q for kw in ["unresolved", "not resolved", "pending"]):
            matching_ids = [cid for cid, out in CALL_OUTCOMES.items() if out == "Unresolved"]
            label = "Unresolved"
        elif any(kw in q for kw in ["escalated", "escalate"]):
            matching_ids = [cid for cid, out in CALL_OUTCOMES.items() if out == "Escalated"]
            label = "Escalated"
        elif "resolved" in q and "unresolved" not in q:
            matching_ids = [cid for cid, out in CALL_OUTCOMES.items() if out == "Resolved"]
            label = "Resolved"
        elif any(kw in q for kw in ["all calls", "every call", "summarize all", "summarise all"]):
            lines = [f"  {cid}: {d['complaint']} | Action: {d['action']} | Outcome: {d['outcome']}"
                     for cid, d in CALL_DATA.items()]
            return "[Full dataset scan — all 20 calls]:\n" + "\n".join(lines)
        elif any(kw in q for kw in ["frustrated", "angry", "upset", "unhappy"]):
            # Scan for calls with negative sentiment keywords
            lines = []
            for cid, d in CALL_DATA.items():
                complaint_lower = d["complaint"].lower()
                if any(kw in complaint_lower for kw in ["upset", "angry", "frustrated", "furious",
                       "disappointed", "unhappy", "annoyed", "repeated", "complained", "threatening"]):
                    lines.append(f"  {cid}: {d['complaint']} | Action: {d['action']} | Outcome: {d['outcome']}")
            if lines:
                return "[Full dataset scan — frustrated/upset customers]:\n" + "\n".join(lines)

        if matching_ids:
            lines = [f"  {cid}: {CALL_DATA[cid]['complaint']} | Action: {CALL_DATA[cid]['action']} | Outcome: {CALL_DATA[cid]['outcome']}"
                     for cid in matching_ids]
            return f"[Full dataset scan — {label} calls: {', '.join(matching_ids)}]:\n" + "\n".join(lines)
        return ""

    def _fallback_response(self, query: str, context: str, error: str = "") -> str:
        """Fallback: keyword-based tool routing + plain LLM call without tools."""
        call_id_match = re.search(r"CALL_\d{3}", query.upper())
        if call_id_match:
            cid = call_id_match.group()
            q = query.lower()
            if any(kw in q for kw in ["outcome", "status", "resolved", "result", "resolution"]):
                return get_call_outcome(cid)
            if any(kw in q for kw in ["sentiment", "tone", "feeling", "mood", "emotion"]):
                return get_sentiment_summary(cid)

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ]
        try:
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, max_tokens=1024,
            )
            return resp.choices[0].message.content
        except Exception as e2:
            return f"Error: {error}\nFallback error: {e2}"



# MAIN FUNCTION

def main():
    print("=" * 60)
    print(" Mini AI Call Insight Agent")
    print("=" * 60)

    # Load ENV variables 
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass  # If dotenv isn't installed, silently continue and use OS env

    # API Key
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("\n  GROQ_API_KEY not found in environment or .env file.")
        print("   Get a free key → https://console.groq.com/keys")
        api_key = input("   Paste your Groq API key here: ").strip()
        if not api_key:
            print("   No API key provided. Exiting.")
            return

    groq_client = Groq(api_key=api_key)

    # Load data 
    print("\n  Loading dataset ...")
    df = load_dataset()
    print(f"  Loaded {len(df)} call records")

    # Build tool lookup tables 
    build_tool_data(df)

    # Build RAG pipeline
    print("  Building RAG pipeline ...")
    documents = prepare_documents(df)
    rag = RAGPipeline(documents)

    # Initialise agent 
    print("\n  Initialising agent ...")
    agent = CallInsightAgent(rag, groq_client)
    print("  Using model: llama-3.3-70b-versatile (Groq free tier)")

    print("  Agent is ready.")
    print("  Type 'exit' or 'quit' to stop.")

    while True:
        try:
            query = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("\nGoodbye!")
            break

        print("\nProcessing ...")
        answer = agent.process_query(query)
        print(f"\nAgent:\n{answer}")


if __name__ == "__main__":
    main()
