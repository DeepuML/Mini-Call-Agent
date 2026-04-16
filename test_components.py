"""Quick test — validate data loading and tool functions (no HF API needed)."""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

# ── Test 1: Data loading ──
print("=" * 50)
print("  TEST 1: Data Loading")
print("=" * 50)
df = pd.read_excel("data/Call_Dataset.xlsx", engine="openpyxl")
df.columns = [c.strip() for c in df.columns]
df.dropna(subset=["Call ID"], inplace=True)
print(f"  Loaded {len(df)} rows")
print(f"  Columns: {list(df.columns)}")
for _, row in df.iterrows():
    print(f"    {row['Call ID']} | {row['Outcome']}")

# ── Test 2: Tool functions ──
print("\n" + "=" * 50)
print("  TEST 2: Tool Functions")
print("=" * 50)

# Build lookup dicts
CALL_OUTCOMES = {}
CALL_DATA = {}
for _, row in df.iterrows():
    cid = str(row["Call ID"]).strip()
    CALL_OUTCOMES[cid] = str(row["Outcome"]).strip()
    CALL_DATA[cid] = {
        "complaint": str(row["Customer Complaint / Query"]).strip(),
        "action": str(row["Agent Action"]).strip(),
        "outcome": str(row["Outcome"]).strip(),
    }

print(f"  Outcomes loaded: {len(CALL_OUTCOMES)} calls")
print(f"  Unresolved: {[k for k,v in CALL_OUTCOMES.items() if v=='Unresolved']}")
print(f"  Escalated:  {[k for k,v in CALL_OUTCOMES.items() if v=='Escalated']}")
print(f"  Resolved:   {[k for k,v in CALL_OUTCOMES.items() if v=='Resolved']}")

# ── Test 3: Verify imports work ──
print("\n" + "=" * 50)
print("  TEST 3: Imports")
print("=" * 50)
import numpy as np
from huggingface_hub import InferenceClient
print("  numpy OK")
print("  huggingface_hub OK")

print("\n All offline tests passed!")
print("   Next: set GROQ_API_KEY or run 'python agent.py' to paste it and test the full agent.")
