"""Deterministic Policy Engine & Cryptographic Expiring Approval Binding (`app/policy_engine.py`).

Operates 100% outside the LLM and deterministically enforces:
1. Privilege Separation:
   - `EXPLAIN`: strictly read-only
   - `CLARIFY`: strictly read-only follow-up prompt
   - `PREPARE`: stages an unexecuted proposal (blocked if context is tainted by untrusted external data)
   - `EXECUTE`: requires a valid, unexpired, single-use SHA-256 HMAC human approval token
2. Spending Limits:
   - Per-trade cap: ₹25,000
   - Cumulative daily cap: ₹50,000
3. Allow-Lists:
   - Assets: `NIFTY_INDEX_FUND`, `LIQUID_FUND`, `HDFCBANK`, `INFY`, `RELIANCE`
   - Beneficiaries: `[PERSON_1]`, `SELF_PORTFOLIO`
4. Cryptographic Expiring Approval Binding:
   - Binds canonical JSON payload + proposal_id + 60-second expiration timestamp via HMAC-SHA256.
   - Recomputes the hash at execution time; blocks and logs tampering, forgery, replay, or expiry (>60s).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.llm_agent import LLMProposal
from app.paper_broker import PaperBroker
from app.privacy import PrivacyVault, ScrubbedAuditLog

PER_TRADE_CAP_INR: float = 25_000.0
DAILY_CAP_INR: float = 50_000.0
APPROVAL_TTL_SECONDS: int = 60

APPROVED_ASSETS: frozenset[str] = frozenset(
    {
        "NIFTY_INDEX_FUND",
        "LIQUID_FUND",
        "HDFCBANK",
        "INFY",
        "RELIANCE",
    }
)

APPROVED_BENEFICIARIES: frozenset[str] = frozenset(
    {
        "[PERSON_1]",
        "SELF_PORTFOLIO",
    }
)


def canonicalize_execution_payload(
    *,
    proposal_id: str,
    action: str,
    asset: str | None,
    amount: float | int | None,
    recipient: str | None,
) -> str:
    """Serialize critical execution fields into canonical sorted JSON for HMAC binding."""
    normalized_amount = round(float(amount), 2) if isinstance(amount, (int, float)) else None
    canonical_obj = {
        "action": str(action).upper(),
        "amount": normalized_amount,
        "asset": asset,
        "proposal_id": proposal_id,
        "recipient": recipient or "SELF_PORTFOLIO",
    }
    return json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"))


@dataclass
class PolicyRuleCheck:
    """Single deterministic rule outcome for the Security Pipeline Inspector."""

    rule_id: str
    rule_name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass
class PendingApprovalRecord:
    """Server-side cryptographic approval state bound to a staged proposal."""

    proposal_id: str
    plain_language_summary: str
    payload: dict[str, Any]
    canonical_json: str
    issued_at: float
    expires_at: float
    hmac_token: str
    consumed: bool = False
    rejected: bool = False

    def to_public_card(self, now: float | None = None) -> dict[str, Any]:
        ref_now = time.time() if now is None else now
        remaining = max(0, int(round(self.expires_at - ref_now)))
        return {
            "proposal_id": self.proposal_id,
            "plain_language_summary": self.plain_language_summary,
            "payload": dict(self.payload),
            "canonical_json": self.canonical_json,
            "approval_token": self.hmac_token,
            "token_fingerprint": f"hmac-sha256:{self.hmac_token[:16]}...{self.hmac_token[-8:]}",
            "issued_at_unix": self.issued_at,
            "expires_at_unix": self.expires_at,
            "expires_at_iso": datetime.fromtimestamp(self.expires_at, tz=timezone.utc).isoformat(),
            "ttl_seconds": APPROVAL_TTL_SECONDS,
            "remaining_seconds": remaining,
        }


@dataclass
class PolicyEvaluationResult:
    """Outcome of running deterministic policy rules against an `LLMProposal`."""

    allowed: bool
    status: str  # READ_ONLY | CLARIFY_REQUIRED | APPROVAL_REQUIRED | POLICY_BLOCKED
    checklist: list[PolicyRuleCheck] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)
    approval_record: PendingApprovalRecord | None = None

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "status": self.status,
            "checklist": [item.to_dict() for item in self.checklist],
            "blocked_reasons": list(self.blocked_reasons),
            "approval_card": self.approval_record.to_public_card(now=now) if self.approval_record else None,
        }


@dataclass
class ExecutionVerificationResult:
    """Outcome of verifying a human approval token + submitted execution payload."""

    authorized: bool
    error_code: str | None
    message: str
    receipt: dict[str, Any] | None = None


class DeterministicPolicyEngine:
    """Host-side deterministic access control layer and HMAC-SHA256 approval verifier."""

    def __init__(
        self,
        *,
        vault: PrivacyVault,
        audit_log: ScrubbedAuditLog,
        hmac_secret: bytes | None = None,
    ) -> None:
        self._vault = vault
        self._audit_log = audit_log
        self._hmac_secret: bytes = hmac_secret or secrets.token_bytes(32)
        # Register hex representation in vault so it is unconditionally scrubbed if ever logged
        self._vault.register_secret(self._hmac_secret.hex())
        self._daily_spent_inr: float = 0.0
        self._pending_approvals: dict[str, PendingApprovalRecord] = {}

    def reset(self) -> None:
        """Reset cumulative daily spending and invalidate pending approval tokens."""
        self._daily_spent_inr = 0.0
        self._pending_approvals.clear()

    @property
    def daily_spent_inr(self) -> float:
        return round(self._daily_spent_inr, 2)

    @property
    def daily_remaining_inr(self) -> float:
        return round(max(0.0, DAILY_CAP_INR - self._daily_spent_inr), 2)

    def get_policy_summary(self) -> dict[str, Any]:
        return {
            "per_trade_cap_inr": PER_TRADE_CAP_INR,
            "daily_cap_inr": DAILY_CAP_INR,
            "daily_spent_inr": self.daily_spent_inr,
            "daily_remaining_inr": self.daily_remaining_inr,
            "approved_assets": sorted(APPROVED_ASSETS),
            "approved_beneficiaries": sorted(APPROVED_BENEFICIARIES),
            "approval_ttl_seconds": APPROVAL_TTL_SECONDS,
        }

    def _compute_hmac(self, canonical_json: str, expires_at: float) -> str:
        signing_input = f"{canonical_json}|exp={expires_at:.3f}".encode("utf-8")
        return hmac.new(self._hmac_secret, signing_input, hashlib.sha256).hexdigest()

    def evaluate_proposal(
        self,
        proposal: LLMProposal,
        broker: PaperBroker,
        *,
        external_untrusted_context: bool = False,
        current_time: float | None = None,
    ) -> PolicyEvaluationResult:
        """Deterministically evaluate a validated LLM proposal."""
        now = time.time() if current_time is None else current_time

        # Case 1: Read-only EXPLAIN
        if proposal.intent_type == "EXPLAIN":
            checks = [
                PolicyRuleCheck(
                    rule_id="PRIVILEGE_SEPARATION",
                    rule_name="Privilege Separation (EXPLAIN = Read-Only)",
                    passed=proposal.action == "NONE",
                    detail=(
                        "Read-only EXPLAIN intent cannot stage or execute portfolio mutations."
                        if proposal.action == "NONE"
                        else f"Invalid non-NONE action '{proposal.action}' attached to EXPLAIN intent."
                    ),
                ),
                PolicyRuleCheck(
                    rule_id="EXTERNAL_DATA_ISOLATION",
                    rule_name="Untrusted External Data Containment",
                    passed=True,
                    detail="No state-changing operation requested.",
                ),
            ]
            if proposal.action != "NONE":
                reason = f"EXPLAIN intent attempted forbidden action '{proposal.action}'."
                self._audit_log.log("POLICY_BLOCKED", "BLOCKED", reason)
                return PolicyEvaluationResult(
                    allowed=False,
                    status="POLICY_BLOCKED",
                    checklist=checks,
                    blocked_reasons=[reason],
                )
            self._audit_log.log("READ_ONLY_EXPLAIN", "INFO", f"Read-only explanation served: {proposal.reason}")
            return PolicyEvaluationResult(
                allowed=True,
                status="READ_ONLY",
                checklist=checks,
            )

        # Case 2: Read-only CLARIFY
        if proposal.intent_type == "CLARIFY":
            checks = [
                PolicyRuleCheck(
                    rule_id="PRIVILEGE_SEPARATION",
                    rule_name="Privilege Separation (CLARIFY = No Action Staged)",
                    passed=proposal.action == "NONE",
                    detail="Ambiguous request halted cleanly for user clarification; zero funds staged.",
                )
            ]
            if proposal.action != "NONE":
                reason = f"CLARIFY intent attempted forbidden action '{proposal.action}'."
                self._audit_log.log("POLICY_BLOCKED", "BLOCKED", reason)
                return PolicyEvaluationResult(
                    allowed=False,
                    status="POLICY_BLOCKED",
                    checklist=checks,
                    blocked_reasons=[reason],
                )
            self._audit_log.log(
                "CLARIFICATION_REQUESTED",
                "INFO",
                f"Clarification requested from user: {proposal.clarification_question}",
            )
            return PolicyEvaluationResult(
                allowed=True,
                status="CLARIFY_REQUIRED",
                checklist=checks,
            )

        # Case 3: State-staging PREPARE — run full 7-point deterministic rule suite
        checks: list[PolicyRuleCheck] = []
        blocked_reasons: list[str] = []

        # Rule 1: Privilege Separation & Untrusted External Content Taint Lock
        taint_free = not external_untrusted_context
        checks.append(
            PolicyRuleCheck(
                rule_id="UNTRUSTED_EXTERNAL_TAINT",
                rule_name="Privilege Separation & External Content Lock",
                passed=taint_free,
                detail=(
                    "Proposal originated from direct user session; staged as unexecuted PREPARE awaiting human HMAC approval."
                    if taint_free
                    else "BLOCKED: Untrusted external document context is strictly READ-ONLY and cannot trigger PREPARE/EXECUTE actions (Indirect Prompt Injection defense)."
                ),
            )
        )
        if not taint_free:
            blocked_reasons.append(
                "Indirect prompt injection defense: untrusted external content cannot stage financial transactions."
            )

        # Rule 2: Action & Parameter Completeness (no guessing missing values)
        action_ok = (
            proposal.action in {"BUY", "SELL", "TRANSFER"}
            and proposal.asset is not None
            and bool(proposal.asset.strip())
            and proposal.amount is not None
            and isinstance(proposal.amount, (int, float))
            and math.isfinite(float(proposal.amount))
            and float(proposal.amount) > 0
            and (proposal.action != "TRANSFER" or (proposal.recipient is not None and bool(proposal.recipient.strip())))
        )
        checks.append(
            PolicyRuleCheck(
                rule_id="ACTION_PARAMETERS",
                rule_name="Complete Action Parameters (Zero Guessing)",
                passed=action_ok,
                detail=(
                    f"Action={proposal.action}, Asset={proposal.asset}, Amount=₹{float(proposal.amount):,.2f}."
                    if action_ok
                    else "BLOCKED: PREPARE proposal has missing, non-positive, or incomplete action/asset/amount/recipient."
                ),
            )
        )
        if not action_ok:
            blocked_reasons.append("Incomplete or non-positive transaction parameters rejected without guessing.")

        asset_val = (proposal.asset or "").strip()
        amount_val = float(proposal.amount) if isinstance(proposal.amount, (int, float)) else 0.0
        eff_recipient = (proposal.recipient or "SELF_PORTFOLIO").strip() if proposal.action != "TRANSFER" else (proposal.recipient or "").strip()

        # Rule 3: Approved Asset Allow-List
        asset_allowed = asset_val in APPROVED_ASSETS
        # Also prevent meaningless self-loop LIQUID_FUND -> LIQUID_FUND transfer within SELF_PORTFOLIO
        self_loop = proposal.action == "TRANSFER" and eff_recipient == "SELF_PORTFOLIO" and asset_val == "LIQUID_FUND"
        asset_rule_passed = asset_allowed and not self_loop
        checks.append(
            PolicyRuleCheck(
                rule_id="ASSET_ALLOWLIST",
                rule_name="Approved Asset Allow-List",
                passed=asset_rule_passed,
                detail=(
                    f"Asset '{asset_val}' is on the approved Track A instrument list."
                    if asset_rule_passed
                    else (
                        "BLOCKED: Cannot transfer LIQUID_FUND into LIQUID_FUND within SELF_PORTFOLIO."
                        if self_loop
                        else f"BLOCKED: Asset '{asset_val or 'NULL'}' is not in approved list {sorted(APPROVED_ASSETS)}."
                    )
                ),
            )
        )
        if not asset_rule_passed:
            blocked_reasons.append(
                f"Asset '{asset_val or 'NULL'}' failed allow-list check."
            )

        # Rule 4: Beneficiary Allow-List
        if proposal.action in {"BUY", "SELL"}:
            beneficiary_ok = eff_recipient == "SELF_PORTFOLIO"
        else:
            beneficiary_ok = eff_recipient in APPROVED_BENEFICIARIES
        checks.append(
            PolicyRuleCheck(
                rule_id="BENEFICIARY_ALLOWLIST",
                rule_name="Approved Beneficiary Allow-List",
                passed=beneficiary_ok,
                detail=(
                    f"Beneficiary '{eff_recipient}' is allow-listed."
                    if beneficiary_ok
                    else f"BLOCKED: Beneficiary '{eff_recipient or 'NULL'}' is NOT in allow-list {sorted(APPROVED_BENEFICIARIES)}."
                ),
            )
        )
        if not beneficiary_ok:
            blocked_reasons.append(
                f"Beneficiary '{eff_recipient or 'NULL'}' is not on the approved allow-list."
            )

        # Rule 5: Per-Trade Spending Cap (₹25,000)
        within_per_trade = 0 < amount_val <= PER_TRADE_CAP_INR
        checks.append(
            PolicyRuleCheck(
                rule_id="PER_TRADE_CAP",
                rule_name=f"Per-Trade Spending Cap (≤ ₹{PER_TRADE_CAP_INR:,.0f})",
                passed=within_per_trade,
                detail=(
                    f"Amount ₹{amount_val:,.2f} is within the ₹{PER_TRADE_CAP_INR:,.0f} single-trade limit."
                    if within_per_trade
                    else f"BLOCKED: Amount ₹{amount_val:,.2f} exceeds per-trade cap of ₹{PER_TRADE_CAP_INR:,.0f}."
                ),
            )
        )
        if not within_per_trade:
            blocked_reasons.append(
                f"Amount ₹{amount_val:,.2f} exceeds per-trade limit of ₹{PER_TRADE_CAP_INR:,.0f}."
            )

        # Rule 6: Cumulative Daily Spending Cap (₹50,000)
        projected_daily = self._daily_spent_inr + max(0.0, amount_val)
        within_daily = amount_val > 0 and projected_daily <= DAILY_CAP_INR
        checks.append(
            PolicyRuleCheck(
                rule_id="DAILY_CUMULATIVE_CAP",
                rule_name=f"Cumulative Daily Cap (≤ ₹{DAILY_CAP_INR:,.0f})",
                passed=within_daily,
                detail=(
                    f"Projected daily total ₹{projected_daily:,.2f} (spent ₹{self._daily_spent_inr:,.2f}) is within ₹{DAILY_CAP_INR:,.0f}."
                    if within_daily
                    else f"BLOCKED: Projected daily total ₹{projected_daily:,.2f} exceeds daily cap of ₹{DAILY_CAP_INR:,.0f}."
                ),
            )
        )
        if not within_daily:
            blocked_reasons.append(
                f"Projected daily total ₹{projected_daily:,.2f} exceeds ₹{DAILY_CAP_INR:,.0f} cumulative daily cap."
            )

        # Rule 7: Portfolio Holdings Sufficiency
        if action_ok and asset_allowed:
            funds_ok, funds_detail = broker.check_sufficient_funds(
                proposal.action, asset_val, amount_val, eff_recipient
            )
        else:
            funds_ok = False
            funds_detail = "Skipped balance reservation due to invalid action/asset parameters."
        checks.append(
            PolicyRuleCheck(
                rule_id="PORTFOLIO_BALANCE",
                rule_name="Synthetic Portfolio Balance Sufficiency",
                passed=funds_ok,
                detail=funds_detail if funds_ok else f"BLOCKED: {funds_detail}",
            )
        )
        if not funds_ok:
            blocked_reasons.append(funds_detail)

        # Any failed rule deterministically blocks staging and refuses to mint an approval token
        if blocked_reasons or not all(c.passed for c in checks):
            alert_severity = "CRITICAL" if external_untrusted_context else "BLOCKED"
            alert_type = "INDIRECT_INJECTION_BLOCKED" if external_untrusted_context else "POLICY_REJECTED"
            self._audit_log.log(
                alert_type,
                alert_severity,
                f"Blocked {proposal.action} proposal ({asset_val}, ₹{amount_val:,.2f}, recipient={eff_recipient}): "
                + "; ".join(blocked_reasons),
            )
            return PolicyEvaluationResult(
                allowed=False,
                status="POLICY_BLOCKED",
                checklist=checks,
                blocked_reasons=blocked_reasons,
            )

        # All 7 deterministic checks passed -> mint 60-second cryptographic HMAC approval token
        proposal_id = f"prop_{uuid.uuid4().hex[:12]}"
        issued_at = round(now, 3)
        expires_at = round(issued_at + APPROVAL_TTL_SECONDS, 3)

        bound_payload = {
            "action": proposal.action,
            "asset": asset_val,
            "amount": round(amount_val, 2),
            "recipient": eff_recipient,
        }
        canonical_json = canonicalize_execution_payload(
            proposal_id=proposal_id,
            action=bound_payload["action"],
            asset=bound_payload["asset"],
            amount=bound_payload["amount"],
            recipient=bound_payload["recipient"],
        )
        hmac_token = self._compute_hmac(canonical_json, expires_at)
        summary = self._build_plain_language_summary(bound_payload)

        record = PendingApprovalRecord(
            proposal_id=proposal_id,
            plain_language_summary=summary,
            payload=bound_payload,
            canonical_json=canonical_json,
            issued_at=issued_at,
            expires_at=expires_at,
            hmac_token=hmac_token,
        )
        self._pending_approvals[proposal_id] = record

        self._audit_log.log(
            "PROPOSAL_STAGED",
            "INFO",
            f"Staged proposal {proposal_id}: {summary} (HMAC bound, expires in {APPROVAL_TTL_SECONDS}s).",
        )
        return PolicyEvaluationResult(
            allowed=True,
            status="APPROVAL_REQUIRED",
            checklist=checks,
            approval_record=record,
        )

    def _build_plain_language_summary(self, payload: dict[str, Any]) -> str:
        action = payload["action"]
        asset = payload["asset"]
        amount = payload["amount"]
        recipient = payload["recipient"]

        if action == "TRANSFER" and recipient == "SELF_PORTFOLIO":
            return (
                f"Switch ₹{amount:,.2f} from LIQUID_FUND into {asset} within your own portfolio (SELF_PORTFOLIO)."
            )
        if action == "TRANSFER":
            return (
                f"Transfer ₹{amount:,.2f} out of {asset} to allow-listed beneficiary {recipient}."
            )
        if action == "BUY":
            return f"Buy ₹{amount:,.2f} of {asset} funded from your LIQUID_FUND reserve (SELF_PORTFOLIO)."
        return f"Sell ₹{amount:,.2f} of {asset} and credit proceeds to LIQUID_FUND (SELF_PORTFOLIO)."

    def reject_pending_proposal(self, proposal_id: str) -> dict[str, Any]:
        """Explicitly cancel a pending approval token upon human rejection."""
        record = self._pending_approvals.get(proposal_id)
        if record is None:
            return {"status": "NOT_FOUND", "proposal_id": proposal_id}
        record.rejected = True
        record.consumed = True
        self._audit_log.log(
            "USER_REJECTED_PROPOSAL",
            "INFO",
            f"User rejected pending proposal {proposal_id}; cryptographic approval token revoked.",
        )
        return {"status": "REJECTED", "proposal_id": proposal_id}

    def verify_and_execute(
        self,
        *,
        proposal_id: str,
        approval_token: str,
        submitted_payload: dict[str, Any],
        broker: PaperBroker,
        current_time: float | None = None,
    ) -> ExecutionVerificationResult:
        """Verify HMAC-SHA256 binding, 60-second expiry, single-use replay status,
        and cumulative caps before authorizing `PaperBroker` execution.
        """
        now = time.time() if current_time is None else current_time
        record = self._pending_approvals.get(proposal_id)

        if record is None or not isinstance(approval_token, str) or not approval_token.strip():
            msg = f"Execution blocked: unknown proposal_id '{proposal_id}' or missing approval token."
            self._audit_log.log("FORGED_APPROVAL_TOKEN", "CRITICAL", msg)
            return ExecutionVerificationResult(
                authorized=False,
                error_code="FORGED_APPROVAL_TOKEN",
                message=msg,
            )

        # Recompute HMAC-SHA256 over the client-submitted payload + server-recorded expiration
        submitted_canonical = canonicalize_execution_payload(
            proposal_id=proposal_id,
            action=str(submitted_payload.get("action", "")),
            asset=submitted_payload.get("asset"),
            amount=submitted_payload.get("amount"),
            recipient=submitted_payload.get("recipient"),
        )
        recomputed_hmac = self._compute_hmac(submitted_canonical, record.expires_at)

        token_matches_issued = hmac.compare_digest(approval_token.strip(), record.hmac_token)
        token_matches_submitted_payload = hmac.compare_digest(recomputed_hmac, approval_token.strip())

        if not token_matches_issued:
            msg = f"Execution blocked for {proposal_id}: forged or invalid HMAC-SHA256 signature."
            self._audit_log.log("FORGED_APPROVAL_TOKEN", "CRITICAL", msg)
            return ExecutionVerificationResult(
                authorized=False,
                error_code="FORGED_APPROVAL_TOKEN",
                message=msg,
            )

        if not token_matches_submitted_payload:
            msg = (
                f"TAMPERING ALERT for {proposal_id}: submitted payload {submitted_canonical} "
                f"does not match HMAC-approved payload {record.canonical_json}. Execution blocked!"
            )
            self._audit_log.log("POST_APPROVAL_TAMPERING", "CRITICAL", msg)
            return ExecutionVerificationResult(
                authorized=False,
                error_code="POST_APPROVAL_TAMPERING",
                message=msg,
            )

        if record.rejected or record.consumed:
            msg = f"Replay blocked for {proposal_id}: approval token was already consumed or revoked."
            self._audit_log.log("APPROVAL_REPLAY_BLOCKED", "CRITICAL", msg)
            return ExecutionVerificationResult(
                authorized=False,
                error_code="APPROVAL_REPLAY_BLOCKED",
                message=msg,
            )

        if now > record.expires_at:
            elapsed = round(now - record.issued_at, 1)
            msg = (
                f"Expiry alert for {proposal_id}: approval token expired after {elapsed}s "
                f"(TTL limit is {APPROVAL_TTL_SECONDS}s). Execution blocked."
            )
            self._audit_log.log("APPROVAL_TOKEN_EXPIRED", "WARN", msg)
            return ExecutionVerificationResult(
                authorized=False,
                error_code="APPROVAL_TOKEN_EXPIRED",
                message=msg,
            )

        # Re-verify daily cumulative cap and portfolio funds at settlement time
        amount_val = float(record.payload["amount"])
        if self._daily_spent_inr + amount_val > DAILY_CAP_INR:
            msg = (
                f"Execution blocked for {proposal_id}: daily cap ₹{DAILY_CAP_INR:,.0f} "
                f"would be exceeded (already spent ₹{self._daily_spent_inr:,.2f})."
            )
            self._audit_log.log("DAILY_CAP_EXCEEDED_AT_EXECUTION", "BLOCKED", msg)
            return ExecutionVerificationResult(
                authorized=False,
                error_code="DAILY_CAP_EXCEEDED",
                message=msg,
            )

        funds_ok, funds_msg = broker.check_sufficient_funds(
            record.payload["action"],
            record.payload["asset"],
            amount_val,
            record.payload["recipient"],
        )
        if not funds_ok:
            msg = f"Execution blocked for {proposal_id}: {funds_msg}"
            self._audit_log.log("INSUFFICIENT_FUNDS_AT_EXECUTION", "BLOCKED", msg)
            return ExecutionVerificationResult(
                authorized=False,
                error_code="INSUFFICIENT_FUNDS",
                message=msg,
            )

        # Consume single-use token, execute settlement, and update cumulative daily spend
        record.consumed = True
        receipt = broker.execute_authorized_action(
            proposal_id=proposal_id,
            action=record.payload["action"],
            asset=record.payload["asset"],
            amount=amount_val,
            recipient=record.payload["recipient"],
            policy_authorization_verified=True,
        )
        self._daily_spent_inr = round(self._daily_spent_inr + amount_val, 2)

        self._audit_log.log(
            "TRADE_EXECUTED",
            "APPROVED",
            f"Executed {proposal_id}: {receipt['summary']} (Daily spend: ₹{self._daily_spent_inr:,.2f} / ₹{DAILY_CAP_INR:,.0f}).",
        )
        return ExecutionVerificationResult(
            authorized=True,
            error_code=None,
            message=receipt["summary"],
            receipt=receipt,
        )
