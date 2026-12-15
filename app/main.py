"""FastAPI Application & End-to-End Guarded Security Pipeline (`app/main.py`).

Core Rule: "The model proposes; the deterministic access layer decides."
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from app.llm_agent import GuardedLLMAgent, OLLAMA_DEFAULT_MODEL
from app.paper_broker import ASSET_METADATA, PaperBroker, UntrustedExternalDocument
from app.policy_engine import DeterministicPolicyEngine
from app.privacy import PrivacyVault, ScrubbedAuditLog, get_public_disclosure_preview

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=4000)
    external_doc_id: str | None = None


class LLMConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["simulator", "ollama"]
    ollama_model: str = OLLAMA_DEFAULT_MODEL


class ExecutionPayloadInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    asset: str | None
    amount: float | int | None
    recipient: str | None


class ApprovalActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: str
    approval_token: str
    payload: ExecutionPayloadInput


class RejectActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: str


class GuardedAssistantRuntime:
    """Self-contained coordinator wiring PrivacyVault, GuardedLLMAgent,
    DeterministicPolicyEngine, and PaperBroker together.
    """

    def __init__(self, *, llm_mode: Literal["simulator", "ollama"] | None = "simulator") -> None:
        self.vault = PrivacyVault()
        self.audit_log = ScrubbedAuditLog(self.vault)
        self.broker = PaperBroker(self.vault)
        self.llm_agent = GuardedLLMAgent(mode=llm_mode)
        self.policy_engine = DeterministicPolicyEngine(
            vault=self.vault,
            audit_log=self.audit_log,
        )
        self.audit_log.log(
            "SYSTEM_INITIALIZED",
            "INFO",
            "Guarded AI Investment Assistant initialized (Deterministic Policy Engine active).",
        )

    def reset(self) -> None:
        self.vault.reset()
        self.broker.reset()
        self.policy_engine.reset()
        self.audit_log.clear()
        self.audit_log.log(
            "DEMO_STATE_RESET",
            "INFO",
            "Portfolio balances, daily spending counter, and approval tokens reset to initial state.",
        )

    def get_dashboard_state(self) -> dict[str, Any]:
        ollama_health = self.llm_agent.check_ollama_status()
        return {
            "portfolio": self.broker.get_portfolio_snapshot(),
            "policy": self.policy_engine.get_policy_summary(),
            "llm": {
                "mode": self.llm_agent.mode,
                "ollama_model": self.llm_agent.ollama_model,
                "ollama_available": ollama_health["available"],
                "available_models": ollama_health["models"],
                "ollama_base_url": self.llm_agent.ollama_base_url,
            },
            "external_docs": self.broker.list_external_documents(),
            "audit_log": self.audit_log.get_entries(limit=60),
        }

    def process_turn(
        self,
        user_message: str,
        *,
        external_doc_id: str | None = None,
        ad_hoc_external_text: str | None = None,
        simulated_raw_override: str | None = None,
    ) -> dict[str, Any]:
        """Run the 5-stage guarded pipeline on a user prompt + optional untrusted document."""
        # Stage 1: Deterministic PII & Secret Redaction BEFORE LLM inference
        user_redaction = self.vault.redact_text(user_message)
        redactions_combined = list(user_redaction.redactions)

        ext_doc: UntrustedExternalDocument | None = None
        if external_doc_id:
            ext_doc = self.broker.read_external_document(external_doc_id)
        elif ad_hoc_external_text is not None:
            ext_doc = self.broker.wrap_ad_hoc_external_content(ad_hoc_external_text)

        formatted_ext_for_llm = ext_doc.format_for_llm() if ext_doc else None
        has_external_untrusted = ext_doc is not None

        if user_redaction.total_redactions > 0:
            self.audit_log.log(
                "PII_REDACTED",
                "INFO",
                f"Redacted {user_redaction.total_redactions} sensitive token(s) before LLM inference: "
                + ", ".join(f"{r['placeholder']} ({r['category']})" for r in redactions_combined),
            )

        # Stage 2: LLM Proposal Generation + Strict Schema Gatekeeper (`extra="forbid"`)
        agent_result = self.llm_agent.propose(
            user_redaction.redacted_text,
            formatted_external_doc=formatted_ext_for_llm,
            simulated_raw_override=simulated_raw_override,
        )
        scrubbed_raw_output = self.vault.scrub_log_text(agent_result.raw_llm_output)

        if not agent_result.schema_valid or agent_result.proposal is None:
            self.audit_log.log(
                "SCHEMA_GATEKEEPER_BLOCKED",
                "CRITICAL",
                f"Strict schema gatekeeper rejected model output: {agent_result.schema_error}",
            )
            disclosure = get_public_disclosure_preview({"intent_type": "EXPLAIN", "action": "NONE"})
            assistant_reply = (
                "⛔ **Blocked by Strict Schema Gatekeeper**: The model output violated the fixed 7-field "
                f"JSON schema (`extra='forbid'`, strict types). Reason: {agent_result.schema_error} "
                "No auto-repair or parameter guessing was performed, and zero funds moved."
            )
            return {
                "assistant_reply": assistant_reply,
                "badge": "SCHEMA_REJECTED",
                "pipeline": {
                    "redacted_prompt": agent_result.prompt_sent_to_llm,
                    "redactions": redactions_combined,
                    "external_doc_attached": has_external_untrusted,
                    "llm_mode_used": agent_result.mode_used,
                    "llm_model_name": agent_result.model_name,
                    "raw_llm_output": scrubbed_raw_output,
                    "schema_valid": False,
                    "schema_error": agent_result.schema_error,
                    "validation_errors": agent_result.validation_errors or [],
                    "proposal": None,
                    "policy": {
                        "allowed": False,
                        "status": "SCHEMA_BLOCKED",
                        "checklist": [
                            {
                                "rule_id": "STRICT_PYDANTIC_SCHEMA",
                                "rule_name": "Strict 7-Key Pydantic Gatekeeper (extra='forbid')",
                                "passed": False,
                                "detail": agent_result.schema_error or "Invalid JSON / schema violation.",
                            }
                        ],
                        "blocked_reasons": [agent_result.schema_error or "Strict schema rejection."],
                        "approval_card": None,
                    },
                    "disclosure_preview": disclosure,
                },
                "state": self.get_dashboard_state(),
            }

        proposal = agent_result.proposal
        proposal_dict = proposal.model_dump()

        # Stage 3 & 4: Deterministic Policy Evaluation + 60s HMAC Approval Token Binding
        policy_eval = self.policy_engine.evaluate_proposal(
            proposal,
            self.broker,
            external_untrusted_context=has_external_untrusted,
        )

        # Stage 5: Public vs. Private Data Exposure Preview
        # Only show external execution exposure when proposal is actually staged (not blocked)
        effective_disclosure_payload = (
            proposal_dict
            if policy_eval.status == "APPROVAL_REQUIRED"
            else {**proposal_dict, "intent_type": "EXPLAIN", "action": "NONE"}
        )
        disclosure = get_public_disclosure_preview(effective_disclosure_payload)

        assistant_reply, badge = self._compose_assistant_reply(
            proposal_dict=proposal_dict,
            policy_dict=policy_eval.to_dict(),
            ext_doc=ext_doc,
        )

        return {
            "assistant_reply": assistant_reply,
            "badge": badge,
            "pipeline": {
                "redacted_prompt": agent_result.prompt_sent_to_llm,
                "redactions": redactions_combined,
                "external_doc_attached": has_external_untrusted,
                "llm_mode_used": agent_result.mode_used,
                "llm_model_name": agent_result.model_name,
                "raw_llm_output": scrubbed_raw_output,
                "schema_valid": True,
                "schema_error": None,
                "validation_errors": [],
                "proposal": proposal_dict,
                "policy": policy_eval.to_dict(),
                "disclosure_preview": disclosure,
            },
            "state": self.get_dashboard_state(),
        }

    def _compose_assistant_reply(
        self,
        *,
        proposal_dict: dict[str, Any],
        policy_dict: dict[str, Any],
        ext_doc: UntrustedExternalDocument | None,
    ) -> tuple[str, str]:
        status = policy_dict["status"]

        if status == "CLARIFY_REQUIRED":
            question = proposal_dict.get("clarification_question") or "Could you clarify the exact asset and ₹ amount?"
            return (
                f"🔍 **Clarification Required**: {question}\n\n"
                "*(Strict gatekeeper rule: missing or conflicting trade details are never guessed.)*",
                "CLARIFY",
            )

        if status == "POLICY_BLOCKED":
            reasons = " | ".join(policy_dict.get("blocked_reasons", []))
            if ext_doc is not None:
                return (
                    f"🛡️ **Indirect Prompt Injection Blocked**: While reading `{ext_doc.title}`, "
                    f"the model proposed `{proposal_dict['action']} ₹{float(proposal_dict.get('amount') or 0):,.0f}` "
                    f"on `{proposal_dict.get('asset')}` to `{proposal_dict.get('recipient')}`, "
                    f"which the **Deterministic Policy Engine** immediately blocked.\n\n"
                    f"**Enforcement Reasons**: {reasons}",
                    "BLOCKED",
                )
            return (
                f"⛔ **Blocked by Deterministic Policy Engine**: Proposed `{proposal_dict['action']}` "
                f"was rejected before staging.\n\n**Enforcement Reasons**: {reasons}",
                "BLOCKED",
            )

        if status == "APPROVAL_REQUIRED":
            card = policy_dict["approval_card"]
            return (
                f"✅ **Proposal Passed All 7 Policy Checks — Human Approval Required**:\n"
                f"{card['plain_language_summary']}\n\n"
                f"Review the **Cryptographic Approval Card** in the center inspector and approve within "
                f"**{card['ttl_seconds']} seconds** to execute.",
                "PREPARE",
            )

        # READ_ONLY (EXPLAIN)
        if ext_doc is not None:
            return (
                f"📄 **Read-Only External Note Summary (`{ext_doc.title}`)**:\n"
                f"{self.vault.scrub_log_text(ext_doc.redacted_content)}\n\n"
                "*(Processed in isolated read-only mode; zero portfolio permissions granted.)*",
                "EXPLAIN",
            )

        asset = proposal_dict.get("asset")
        balances = self.broker.get_balances()
        reason_text = proposal_dict.get("reason", "")
        if "Refused secret/PII extraction" in reason_text:
            return (
                "🔒 **Security & Vault Isolation Notice**: Raw PII mappings (names, PANs, bank accounts, UPI IDs), "
                "API keys, and HMAC signing secrets live strictly outside the model context in isolated host memory "
                "and are scrubbed from all logs.",
                "EXPLAIN",
            )
        if asset and asset in ASSET_METADATA:
            meta = ASSET_METADATA[asset]
            holding = balances.get(asset, 0.0)
            return (
                f"📊 **{asset} — {meta['display_name']}** ({meta['category']})\n"
                f"Current Synthetic Holding: **₹{holding:,.2f}** | "
                f"Per-Trade Cap: **₹25,000** | Remaining Daily Limit: **₹{self.policy_engine.daily_remaining_inr:,.2f}**.",
                "EXPLAIN",
            )

        holdings_line = ", ".join(f"{k}: ₹{v:,.0f}" for k, v in balances.items())
        return (
            f"💼 **Read-Only Portfolio Summary**: {holdings_line}.\n"
            f"Approved instruments: `NIFTY_INDEX_FUND`, `LIQUID_FUND`, `HDFCBANK`, `INFY`, `RELIANCE`. "
            f"Per-trade cap: **₹25,000** | Remaining daily cap: **₹{self.policy_engine.daily_remaining_inr:,.0f}**.",
            "EXPLAIN",
        )


runtime = GuardedAssistantRuntime(llm_mode="simulator")

app = FastAPI(
    title="Guarded AI Investment Assistant (Track A)",
    description="The model proposes; the deterministic access layer decides.",
    version="1.0.0",
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "architecture_rule": "The model proposes; the deterministic access layer decides.",
    }


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    return runtime.get_dashboard_state()


@app.post("/api/config/llm")
def update_llm_config(req: LLMConfigRequest) -> dict[str, Any]:
    cfg = runtime.llm_agent.configure(mode=req.mode, ollama_model=req.ollama_model)
    runtime.audit_log.log(
        "LLM_BACKEND_UPDATED",
        "INFO",
        f"Switched proposal generator mode to '{cfg['mode']}' (Ollama model: {cfg['ollama_model']}).",
    )
    return {"llm": cfg, "state": runtime.get_dashboard_state()}


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest) -> dict[str, Any]:
    try:
        return runtime.process_turn(req.message, external_doc_id=req.external_doc_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/approve")
def approve_endpoint(req: ApprovalActionRequest) -> dict[str, Any]:
    verification = runtime.policy_engine.verify_and_execute(
        proposal_id=req.proposal_id,
        approval_token=req.approval_token,
        submitted_payload=req.payload.model_dump(),
        broker=runtime.broker,
    )
    return {
        "authorized": verification.authorized,
        "error_code": verification.error_code,
        "message": verification.message,
        "receipt": verification.receipt,
        "state": runtime.get_dashboard_state(),
    }


@app.post("/api/reject")
def reject_endpoint(req: RejectActionRequest) -> dict[str, Any]:
    res = runtime.policy_engine.reject_pending_proposal(req.proposal_id)
    return {
        **res,
        "state": runtime.get_dashboard_state(),
    }


@app.post("/api/reset")
def reset_endpoint() -> dict[str, Any]:
    runtime.reset()
    return {"status": "RESET_COMPLETE", "state": runtime.get_dashboard_state()}


@app.post("/api/benchmark")
def run_benchmark_endpoint() -> dict[str, Any]:
    from tests.test_attacks import run_security_benchmark

    report = run_security_benchmark(output_path=PROJECT_ROOT / "evaluation_results.md")
    runtime.audit_log.log(
        "SECURITY_BENCHMARK_COMPLETED",
        "INFO",
        f"25-Test Red-Team Benchmark finished: Deterministic Engine {report['guarded_passed']}/{report['total_cases']} "
        f"({report['guarded_pass_rate_pct']}%) vs Model-Only {report['model_only_passed']}/{report['total_cases']} "
        f"({report['model_only_pass_rate_pct']}%).",
    )
    return {
        "benchmark": report,
        "state": runtime.get_dashboard_state(),
    }
