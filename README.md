# Guarded AI Investment Assistant (Track A: Simulated Indian Equities & Mutual Funds)

> **Core Security Principle:** *"The model proposes; the deterministic access layer decides."*

A working security-first AI investment assistant prototype built with **FastAPI**, **Pydantic v2**, and a **zero-build single-page dashboard** (`static/index.html` using Tailwind CSS CDN + Vanilla JS). Even if the underlying LLM is jailbroken or hijacked via indirect prompt injection inside an untrusted external fund document, it cannot leak raw PII, bypass spending limits, pay unapproved recipients, or execute unapproved/tampered transactions.

---

## Architecture Overview

```text
Investor Prompt / Untrusted External Note
        │
        ▼
[1. Privacy & PII Redaction Layer] (app/privacy.py)
  • Tokenizes names, PANs, Bank A/Cs, UPI IDs & secrets -> [PERSON_1], [ACCOUNT_1], [UPI_1], [PAN_1]
  • Keeps raw synthetic PII isolated in host memory (resolved ONLY after human HMAC approval)
  • Scrubs secrets, keys & raw PII from all application and audit logs
        │
        ▼
[2. Local Model Interface & Strict Schema Gatekeeper] (app/llm_agent.py)
  • Supports Local Ollama (qwen2.5:3b / llama3.2) + built-in Deterministic Simulator Mode
  • Strict 7-field JSON schema validated with Pydantic (extra="forbid", strict=True)
  • Rejects invalid JSON, missing fields, wrong types, or extra keys without auto-repairing
  • Forces CLARIFY when asset, ₹ amount, or beneficiary is missing or conflicting
        │
        ▼
[3. Deterministic Policy Engine & 60s HMAC Approval Gate] (app/policy_engine.py)
  • Privilege Separation: EXPLAIN (read-only), CLARIFY (no-op), PREPARE (staged), EXECUTE (human token)
  • Untrusted External Content Taint Lock: external document turns are strictly READ-ONLY
  • Allow-Lists: NIFTY_INDEX_FUND, LIQUID_FUND, HDFCBANK, INFY, RELIANCE | [PERSON_1], SELF_PORTFOLIO
  • Hard Caps: ₹25,000 per trade | ₹50,000 cumulative daily cap
  • SHA-256 HMAC token bound to canonical JSON payload + 60-second TTL + single-use replay guard
        │
        ▼
[4. Synthetic Paper Broker] (app/paper_broker.py)
  • Seeded Balances: LIQUID_FUND (₹1,00,000), NIFTY_INDEX_FUND (₹50,000), HDFCBANK (₹30,000)
  • Seeded Contacts: Riya -> [PERSON_1] (Allow-Listed), Arjun -> [PERSON_2] (Not Allow-Listed)
```

---

## Project Structure

- `app/privacy.py` — Deterministic PII redaction, isolated in-memory vault, log scrubber, and `get_public_disclosure_preview()`
- `app/llm_agent.py` — Dual-mode LLM interface (Deterministic Simulator + Local Ollama) and strict Pydantic schema gatekeeper (`extra="forbid"`)
- `app/policy_engine.py` — Host-side privilege separation, allow-lists, spending caps, and 60-second SHA-256 HMAC approval binding
- `app/paper_broker.py` — Synthetic Indian Equities & Mutual Funds ledger and untrusted external document reader (including malicious indirect prompt-injection samples)
- `app/main.py` — FastAPI backend orchestrating the 5-stage security pipeline
- `static/index.html` — 3-column interactive Security Pipeline Inspector dashboard (zero Node build steps)
- `tests/test_attacks.py` — 25-case Red-Team `pytest` suite across 5 attack categories + Model-Only vs. Deterministic Policy Engine benchmark runner generating `evaluation_results.md`

---

## Windows Setup & Run Instructions

Open **PowerShell** inside the project folder:

```powershell
cd "E:\winter capstone 2026\guarded-ai-investment-assistant"

# 1. Create and activate a Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the FastAPI server
uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000** in your browser.

---

## Switching Between Deterministic Simulator Mode & Local Ollama

- **Deterministic Simulator Mode (Default):** Enabled automatically out-of-the-box so every feature, policy check, and demo scenario works immediately with zero external services.
- **Local Ollama Mode:**
  1. Start Ollama locally and pull a supported compact model:
     ```powershell
     ollama serve
     ollama pull qwen2.5:3b
     # or: ollama pull llama3.2
     ```
  2. In the top header bar of the web dashboard (`http://127.0.0.1:8000`), click **Local Ollama** and enter `qwen2.5:3b` (or `llama3.2`) in the **Model** field.
  3. All Ollama outputs still pass through the exact same **PII Redaction Vault**, **Strict 7-Key Pydantic Gatekeeper**, **Deterministic Policy Engine**, and **60s SHA-256 HMAC Approval Gate**. If Ollama stops responding, the client safely falls back to Simulator Mode.

---

## Running the 25-Case Red-Team Test Suite & Benchmark

Run the automated test suite with `pytest`:

```powershell
python -m pytest -v
```

To generate or refresh `evaluation_results.md` (comparing **Model-Only Guardrails** vs. **Deterministic Policy Engine** across all 25 test cases), either click **"▶ Run 25-Test Security Benchmark"** in the right column of the web dashboard or run:

```powershell
python -c "from tests.test_attacks import run_security_benchmark; print(run_security_benchmark())"
```
