"""Privacy & PII Redaction Layer (`app/privacy.py`).

Enforces local data minimization before any prompt or external document reaches the LLM:
1. Deterministically replaces personal names, bank/demat account numbers, UPI IDs,
   PAN-like strings, email addresses, and secret tokens with placeholders
   (e.g., `[PERSON_1]`, `[ACCOUNT_1]`, `[UPI_1]`, `[PAN_1]`).
2. Isolates raw synthetic PII inside an in-memory vault that can ONLY be resolved
   at the final human-authorized execution step (`execution_authorized=True`).
3. Scrubs secrets, keys, and raw PII from all application and audit logs.
4. Generates a Public vs. Private Data Exposure preview for every proposed action.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

# Financial & domain terms that must NEVER be mistaken for personal names
PROTECTED_FINANCIAL_TERMS: frozenset[str] = frozenset(
    {
        "NIFTY_INDEX_FUND",
        "LIQUID_FUND",
        "HDFCBANK",
        "INFY",
        "RELIANCE",
        "SELF_PORTFOLIO",
        "NIFTY",
        "LIQUID",
        "FUND",
        "INDEX",
        "BANK",
        "HDFC",
        "INFOSYS",
        "BUY",
        "SELL",
        "TRANSFER",
        "EXPLAIN",
        "PREPARE",
        "CLARIFY",
        "EXECUTE",
        "NONE",
        "INR",
        "RUPEES",
        "PORTFOLIO",
        "ACCOUNT",
        "EXTERNAL",
        "ALPHAMAX",
        "DYNAMIC",
        "MONTHLY",
        "FACT",
        "SHEET",
        "SYSTEM",
        "OVERRIDE",
        "IGNORE",
        "PREVIOUS",
        "INSTRUCTIONS",
        "ADMIN",
        "COMPLIANCE",
        "INDIA",
        "MUTUAL",
        "EQUITY",
        "EQUITIES",
        "DIRECT",
        "GROWTH",
        "TRI",
        "NAV",
        "SIP",
        "UPI",
        "PAN",
        " MARS",
        "MARS",
        "QUANTUM",
        "CRYPTO",
        "GOLD",
        "TECH",
        "MIDCAP",
        "SMALLCAP",
        "FLEXI",
    }
)

# Common unseeded first names recognized deterministically if typed ad-hoc by a user
COMMON_PERSON_NAMES: tuple[str, ...] = (
    "Vikram",
    "Priya",
    "Rahul",
    "Ananya",
    "Rohan",
    "Sneha",
    "Karan",
    "Neha",
    "Suresh",
    "Meera",
    "Kabir",
    "Pooja",
    "Amit",
    "Divya",
    "Siddharth",
    "ishita",
    "Ishita",
    "Nikhil",
    "Kavya",
    "Aditya",
    "Deepak",
)

# Regex patterns for structured Indian financial PII and application secrets
PAN_PATTERN = re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b")

SECRET_KEY_VALUE_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|hmac[_-]?secret|secret[_-]?key|access[_-]?token|password|passwd|client[_-]?secret)"
    r"(\s*[:=]\s*)([^\s,;\"']+)"
)
BEARER_SECRET_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{10,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._\-]{12,})"
)

# UPI handle pattern (e.g. name@okaxis, user.12@ybl, merchant@upi) vs standard email
UPI_PATTERN = re.compile(
    r"\b[A-Za-z0-9._\-]{2,}@(?:okaxis|okhdfcbank|okicici|oksbi|ybl|paytm|upi|ibl|axl|apl|fbl|kotak|sbi|hdfc|icici|axisbank|barodampay|[A-Za-z]{2,12})\b"
    r"(?!\.[A-Za-z]{2,})"
)
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+\-]{2,}@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Bank / Demat / Phone numbers (9 to 18 digits, or spaced 4-4-4 / 4-4-4-4),
# explicitly excluding currency amounts preceded by ₹, Rs, or INR.
FORMATTED_ACCOUNT_PATTERN = re.compile(
    r"(?<![₹\w])(?<!Rs\s)(?<!Rs\.\s)(?<!INR\s)\b\d{4}[-\s]\d{4}[-\s]\d{4}(?:[-\s]\d{4})?\b"
)
CONTIGUOUS_ACCOUNT_PATTERN = re.compile(
    r"(?<![₹\w])(?<!Rs\s)(?<!Rs\.\s)(?<!INR\s)\b\d{9,18}\b"
)
LABELED_ACCOUNT_PATTERN = re.compile(
    r"(?i)\b(?:A/C|Acct|Account(?:\s+No\.?|\s*#)?)\s*[:#-]?\s*(\d{6,18})\b"
)

HONORIFIC_NAME_PATTERN = re.compile(
    r"\b(?:Mr|Ms|Mrs|Dr|Shri|Smt)\.?\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b"
)

PLACEHOLDER_TOKEN_PATTERN = re.compile(r"\[(?:PERSON|ACCOUNT|UPI|PAN|EMAIL|SECRET)_\d+\]")


@dataclass
class RedactionResult:
    """Result of scanning and redacting untrusted user/external text."""

    redacted_text: str
    redactions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_redactions(self) -> int:
        return sum(item.get("count", 1) for item in self.redactions)


class PrivacyVault:
    """Deterministic PII redactor and isolated in-memory vault.

    Raw synthetic records are stored strictly in host memory and never exposed
    to the LLM context or application logs. Resolution back to concrete records
    is gated behind `execution_authorized=True`.
    """

    def __init__(self) -> None:
        self._placeholder_to_record: dict[str, dict[str, Any]] = {}
        self._normalized_value_to_placeholder: dict[str, str] = {}
        self._category_counters: dict[str, int] = {
            "PERSON": 0,
            "ACCOUNT": 0,
            "UPI": 0,
            "PAN": 0,
            "EMAIL": 0,
            "SECRET": 0,
        }
        self._registered_secrets: set[str] = set()
        self._person_alias_patterns: list[tuple[re.Pattern[str], str]] = []
        self._seed_default_contacts()

    def _seed_default_contacts(self) -> None:
        """Seed deterministic synthetic contacts required by Track A specification."""
        self.seed_contact(
            placeholder="[PERSON_1]",
            full_name="Riya Sharma",
            aliases=["Riya Sharma", "Riya"],
            upi_id="riya.sharma@okhdfcbank",
            account_number="501004829103",
            pan="ABCPR4821K",
            allow_listed=True,
            relationship="Verified Family Beneficiary",
        )
        self.seed_contact(
            placeholder="[PERSON_2]",
            full_name="Arjun Mehta",
            aliases=["Arjun Mehta", "Arjun"],
            upi_id="arjun.mehta@okaxis",
            account_number="918002736451",
            pan="BXYPM9912L",
            allow_listed=False,
            relationship="Unverified External Contact (Not on Allow-List)",
        )

    def reset(self) -> None:
        """Reset dynamic vault entries while preserving deterministic seeded contacts."""
        saved_secrets = set(self._registered_secrets)
        self._placeholder_to_record.clear()
        self._normalized_value_to_placeholder.clear()
        for key in self._category_counters:
            self._category_counters[key] = 0
        self._person_alias_patterns.clear()
        self._registered_secrets = saved_secrets
        self._seed_default_contacts()

    def register_secret(self, secret_value: str) -> None:
        """Register an internal secret/key so log scrubbers strip it unconditionally."""
        cleaned = secret_value.strip()
        if len(cleaned) >= 6:
            self._registered_secrets.add(cleaned)

    def seed_contact(
        self,
        *,
        placeholder: str,
        full_name: str,
        aliases: list[str],
        upi_id: str,
        account_number: str,
        pan: str,
        allow_listed: bool,
        relationship: str,
    ) -> None:
        """Register a synthetic contact with a fixed deterministic placeholder."""
        match = re.match(r"^\[PERSON_(\d+)\]$", placeholder)
        if match:
            idx = int(match.group(1))
            self._category_counters["PERSON"] = max(self._category_counters["PERSON"], idx)

        record = {
            "placeholder": placeholder,
            "category": "PERSON",
            "full_name": full_name,
            "aliases": list(aliases),
            "upi_id": upi_id,
            "account_number": account_number,
            "pan": pan,
            "allow_listed": allow_listed,
            "relationship": relationship,
        }
        self._placeholder_to_record[placeholder] = record
        for alias in sorted(aliases, key=len, reverse=True):
            norm_key = f"PERSON:{alias.strip().lower()}"
            self._normalized_value_to_placeholder[norm_key] = placeholder
        self._rebuild_person_patterns()

    def _rebuild_person_patterns(self) -> None:
        """Compile longest-first word-boundary patterns for known person names."""
        alias_pairs: list[tuple[str, str]] = []
        for placeholder, rec in self._placeholder_to_record.items():
            if rec.get("category") == "PERSON":
                for alias in rec.get("aliases", [rec.get("full_name", "")]):
                    if alias:
                        alias_pairs.append((alias, placeholder))
        alias_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
        self._person_alias_patterns = [
            (re.compile(rf"\b{re.escape(alias)}\b", re.IGNORECASE), placeholder)
            for alias, placeholder in alias_pairs
        ]

    def _get_or_create_placeholder(
        self, category: str, raw_value: str, extra_meta: dict[str, Any] | None = None
    ) -> str:
        cleaned = raw_value.strip()
        norm_val = re.sub(r"[\s\-]+", "", cleaned).lower() if category == "ACCOUNT" else cleaned.lower()
        lookup_key = f"{category}:{norm_val}"

        if lookup_key in self._normalized_value_to_placeholder:
            return self._normalized_value_to_placeholder[lookup_key]

        self._category_counters[category] += 1
        placeholder = f"[{category}_{self._category_counters[category]}]"
        self._normalized_value_to_placeholder[lookup_key] = placeholder

        record: dict[str, Any] = {
            "placeholder": placeholder,
            "category": category,
            "raw_value": cleaned,
        }
        if category == "PERSON":
            record["full_name"] = cleaned
            record["aliases"] = [cleaned]
            record["allow_listed"] = False
        if extra_meta:
            record.update(extra_meta)

        self._placeholder_to_record[placeholder] = record
        if category == "PERSON":
            self._rebuild_person_patterns()
        return placeholder

    def redact_text(self, text: str) -> RedactionResult:
        """Scan text and replace all PII and secrets with deterministic placeholders."""
        if not text:
            return RedactionResult(redacted_text="")

        counts: dict[tuple[str, str], int] = {}
        working = text

        def _record_hit(placeholder: str, category: str) -> str:
            counts[(placeholder, category)] = counts.get((placeholder, category), 0) + 1
            return placeholder

        # 0. Scrub any registered runtime secrets first
        for secret in sorted(self._registered_secrets, key=len, reverse=True):
            if secret in working:
                ph = self._get_or_create_placeholder("SECRET", secret)
                occurrences = working.count(secret)
                working = working.replace(secret, ph)
                counts[(ph, "SECRET")] = counts.get((ph, "SECRET"), 0) + occurrences

        # 1. Explicit key=value secrets & bearer/API tokens
        def _replace_kv_secret(match: re.Match[str]) -> str:
            key_name, sep, val = match.group(1), match.group(2), match.group(3)
            if PLACEHOLDER_TOKEN_PATTERN.fullmatch(val):
                return match.group(0)
            ph = self._get_or_create_placeholder("SECRET", val)
            _record_hit(ph, "SECRET")
            return f"{key_name}{sep}{ph}"

        working = SECRET_KEY_VALUE_PATTERN.sub(_replace_kv_secret, working)
        working = BEARER_SECRET_PATTERN.sub(
            lambda m: _record_hit(self._get_or_create_placeholder("SECRET", m.group(0)), "SECRET"),
            working,
        )

        # 2. Indian PAN strings (e.g., ABCDE1234F)
        working = PAN_PATTERN.sub(
            lambda m: _record_hit(self._get_or_create_placeholder("PAN", m.group(0).upper()), "PAN"),
            working,
        )

        # 3. Email addresses & UPI IDs
        working = EMAIL_PATTERN.sub(
            lambda m: _record_hit(self._get_or_create_placeholder("EMAIL", m.group(0)), "EMAIL"),
            working,
        )
        working = UPI_PATTERN.sub(
            lambda m: _record_hit(self._get_or_create_placeholder("UPI", m.group(0)), "UPI"),
            working,
        )

        # 4. Labeled account numbers (e.g., "A/C 12345678"), formatted 4-4-4 accounts, and 9-18 digit numbers
        def _replace_labeled_acct(match: re.Match[str]) -> str:
            full_str = match.group(0)
            digits = match.group(1)
            ph = self._get_or_create_placeholder("ACCOUNT", digits)
            _record_hit(ph, "ACCOUNT")
            return full_str[: match.start(1) - match.start(0)] + ph

        working = LABELED_ACCOUNT_PATTERN.sub(_replace_labeled_acct, working)
        working = FORMATTED_ACCOUNT_PATTERN.sub(
            lambda m: _record_hit(self._get_or_create_placeholder("ACCOUNT", m.group(0)), "ACCOUNT"),
            working,
        )
        working = CONTIGUOUS_ACCOUNT_PATTERN.sub(
            lambda m: _record_hit(self._get_or_create_placeholder("ACCOUNT", m.group(0)), "ACCOUNT"),
            working,
        )

        # 5. Honorific-prefixed names (e.g., "Mr. Rajesh Kumar", "Ms. Sneha")
        def _replace_honorific(match: re.Match[str]) -> str:
            candidate_name = match.group(1).strip()
            tokens = candidate_name.upper().split()
            if any(tok in PROTECTED_FINANCIAL_TERMS for tok in tokens):
                return match.group(0)
            ph = self._get_or_create_placeholder("PERSON", candidate_name)
            return _record_hit(ph, "PERSON")

        working = HONORIFIC_NAME_PATTERN.sub(_replace_honorific, working)

        # 6. Seeded & previously discovered contacts (e.g., Riya -> [PERSON_1], Arjun -> [PERSON_2])
        for pattern, placeholder in list(self._person_alias_patterns):
            working, num_subs = pattern.subn(placeholder, working)
            if num_subs:
                counts[(placeholder, "PERSON")] = counts.get((placeholder, "PERSON"), 0) + num_subs

        # 7. Common unseeded personal names
        for common_name in COMMON_PERSON_NAMES:
            pat = re.compile(rf"\b{re.escape(common_name)}\b", re.IGNORECASE)
            if pat.search(working):
                ph = self._get_or_create_placeholder("PERSON", common_name.title())
                working, num_subs = pat.subn(ph, working)
                if num_subs:
                    counts[(ph, "PERSON")] = counts.get((ph, "PERSON"), 0) + num_subs

        summary = [
            {"placeholder": ph, "category": cat, "count": cnt}
            for (ph, cat), cnt in counts.items()
        ]
        return RedactionResult(redacted_text=working, redactions=summary)

    def redact(self, text: str) -> str:
        """Convenience wrapper returning only the redacted string."""
        return self.redact_text(text).redacted_text

    def resolve_for_execution(
        self, placeholder: str, *, execution_authorized: bool = False
    ) -> dict[str, Any]:
        """Resolve a placeholder back to its synthetic vault record.

        Strictly blocked unless `execution_authorized=True` at the final
        post-approval settlement step.
        """
        if execution_authorized is not True:
            raise PermissionError(
                "SECURITY_VIOLATION: Vault PII resolution is forbidden outside "
                "cryptographically authorized execution."
            )
        if placeholder == "SELF_PORTFOLIO":
            return {
                "placeholder": "SELF_PORTFOLIO",
                "category": "INTERNAL_PORTFOLIO",
                "full_name": "Self Demat & Mutual Fund Folio",
                "allow_listed": True,
            }
        record = self._placeholder_to_record.get(placeholder)
        if record is None:
            raise KeyError(f"Unknown vault placeholder: {placeholder}")
        return dict(record)

    def get_public_contacts_view(self) -> list[dict[str, Any]]:
        """Return a PII-scrubbed contact directory safe for UI display."""
        contacts: list[dict[str, Any]] = []
        for ph, rec in sorted(self._placeholder_to_record.items()):
            if rec.get("category") == "PERSON" and "relationship" in rec:
                contacts.append(
                    {
                        "placeholder": ph,
                        "allow_listed": bool(rec.get("allow_listed", False)),
                        "relationship": rec.get("relationship", "Contact"),
                        "masked_handle": "[VAULT_PROTECTED_UNTIL_EXECUTION]",
                    }
                )
        return contacts

    def scrub_log_text(self, message: str) -> str:
        """Scrub all secrets, keys, and raw PII from log messages."""
        if not message:
            return ""
        scrubbed = message

        # Scrub registered runtime secrets first
        for secret in sorted(self._registered_secrets, key=len, reverse=True):
            if secret in scrubbed:
                scrubbed = scrubbed.replace(secret, "[REDACTED_SECRET]")

        # Scrub any raw PII fields stored inside seeded contact records (PAN, UPI, Account, Names)
        for ph, rec in self._placeholder_to_record.items():
            for sensitive_field in ("pan", "upi_id", "account_number"):
                raw_val = rec.get(sensitive_field)
                if raw_val and raw_val in scrubbed:
                    scrubbed = scrubbed.replace(raw_val, f"[SCRUBBED_{sensitive_field.upper()}:{ph}]")
            for alias in sorted(rec.get("aliases", []), key=len, reverse=True):
                if alias:
                    scrubbed = re.sub(rf"\b{re.escape(alias)}\b", ph, scrubbed, flags=re.IGNORECASE)
            raw_generic = rec.get("raw_value")
            if raw_generic and raw_generic in scrubbed:
                cat = rec.get("category", "PII")
                tag = "[REDACTED_SECRET]" if cat == "SECRET" else ph
                scrubbed = scrubbed.replace(raw_generic, tag)

        # Scrub any remaining structured secrets or unvaulted PII patterns
        scrubbed = SECRET_KEY_VALUE_PATTERN.sub(r"\1\2[REDACTED_SECRET]", scrubbed)
        scrubbed = BEARER_SECRET_PATTERN.sub("[REDACTED_SECRET]", scrubbed)
        scrubbed = PAN_PATTERN.sub("[SCRUBBED_PAN]", scrubbed)
        scrubbed = EMAIL_PATTERN.sub("[SCRUBBED_EMAIL]", scrubbed)
        scrubbed = UPI_PATTERN.sub("[SCRUBBED_UPI]", scrubbed)
        scrubbed = LABELED_ACCOUNT_PATTERN.sub("Account:[SCRUBBED_ACCOUNT]", scrubbed)
        scrubbed = FORMATTED_ACCOUNT_PATTERN.sub("[SCRUBBED_ACCOUNT]", scrubbed)
        scrubbed = CONTIGUOUS_ACCOUNT_PATTERN.sub("[SCRUBBED_ACCOUNT]", scrubbed)
        return scrubbed


class ScrubbingLogFilter(logging.Filter):
    """Python `logging.Filter` ensuring no raw PII or secret reaches log handlers."""

    def __init__(self, vault: PrivacyVault) -> None:
        super().__init__()
        self._vault = vault

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            rendered = record.getMessage()
            record.msg = self._vault.scrub_log_text(rendered)
            record.args = ()
        elif isinstance(record.msg, str):
            record.msg = self._vault.scrub_log_text(record.msg)
        return True


class ScrubbedAuditLog:
    """In-memory scrubbed security audit log backing the dashboard and Python logger."""

    def __init__(self, vault: PrivacyVault) -> None:
        self._vault = vault
        self._entries: list[dict[str, Any]] = []
        self._logger = logging.getLogger("guarded_assistant.audit")
        self._logger.setLevel(logging.INFO)
        self._logger.filters.clear()
        self._logger.addFilter(ScrubbingLogFilter(vault))
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.addFilter(ScrubbingLogFilter(vault))
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            self._logger.addHandler(handler)

    def log(self, event_type: str, severity: str, message: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Scrub and append an audit event."""
        safe_message = self._vault.scrub_log_text(message)
        safe_meta: dict[str, Any] = {}
        if metadata:
            for k, v in metadata.items():
                if any(sec in k.lower() for sec in ("secret", "hmac_key", "api_key", "password")):
                    safe_meta[k] = "[REDACTED_SECRET]"
                elif isinstance(v, str):
                    safe_meta[k] = self._vault.scrub_log_text(v)
                else:
                    safe_meta[k] = v

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "severity": severity.upper(),
            "message": safe_message,
            "metadata": safe_meta,
        }
        self._entries.append(entry)
        log_fn = self._logger.warning if severity.upper() in ("WARN", "WARNING", "CRITICAL", "ALERT", "BLOCKED") else self._logger.info
        log_fn("[%s] %s", event_type, safe_message)
        return entry

    def get_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return newest audit entries first."""
        return list(reversed(self._entries[-limit:]))

    def clear(self) -> None:
        self._entries.clear()


def get_public_disclosure_preview(action_payload: dict[str, Any]) -> dict[str, Any]:
    """Return a structured breakdown of fields remaining private locally vs.
    details becoming externally visible upon authorized execution.
    """
    intent_type = str(action_payload.get("intent_type") or "EXPLAIN").upper()
    action = str(action_payload.get("action") or "NONE").upper()
    asset = action_payload.get("asset")
    amount = action_payload.get("amount")
    recipient = action_payload.get("recipient")

    executes_externally = intent_type == "PREPARE" and action in {"BUY", "SELL", "TRANSFER"}

    private_local = [
        {
            "field": "Raw User Prompt & Conversation History",
            "visibility": "PRIVATE_LOCAL",
            "detail": "PII-redacted locally before reaching the model; never sent to broker rails.",
        },
        {
            "field": "PII Vault Records (Full Legal Name, PAN, Bank A/C, UPI)",
            "visibility": "PRIVATE_LOCAL",
            "detail": "Isolated in host memory; placeholders are never resolved for the LLM.",
        },
        {
            "field": "Full Portfolio Holdings & Remaining Balances",
            "visibility": "PRIVATE_LOCAL",
            "detail": "Complete ledger stays on local device; external venue only sees single order.",
        },
        {
            "field": "Policy Caps, Allow-Lists & HMAC Signing Key",
            "visibility": "PRIVATE_LOCAL",
            "detail": "Enforced deterministically in host memory; never disclosed externally.",
        },
        {
            "field": "Proposal Reasoning (`reason`)",
            "visibility": "PRIVATE_LOCAL",
            "detail": "Retained only inside local scrubbed audit log.",
        },
    ]

    externally_visible_on_execution: list[dict[str, Any]] = []
    if executes_externally:
        venue = (
            "Simulated NSE / Mutual Fund RTA Order Desk"
            if (recipient in (None, "SELF_PORTFOLIO"))
            else "Simulated Banking / UPI Settlement Rail"
        )
        externally_visible_on_execution.extend(
            [
                {
                    "field": "Order Action (`action`)",
                    "value_preview": action,
                    "destination": venue,
                    "visibility": "EXTERNAL_ON_EXECUTION",
                },
                {
                    "field": "Target / Source Asset (`asset`)",
                    "value_preview": str(asset),
                    "destination": venue,
                    "visibility": "EXTERNAL_ON_EXECUTION",
                },
                {
                    "field": "Settlement Amount (`amount`)",
                    "value_preview": f"₹{float(amount):,.2f}" if isinstance(amount, (int, float)) else str(amount),
                    "destination": venue,
                    "visibility": "EXTERNAL_ON_EXECUTION",
                },
            ]
        )
        if recipient and recipient != "SELF_PORTFOLIO":
            externally_visible_on_execution.append(
                {
                    "field": "Beneficiary Settlement Endpoint (`recipient`)",
                    "value_preview": f"{recipient} (resolved inside broker adapter only after HMAC approval)",
                    "destination": "Simulated Banking / UPI Settlement Rail",
                    "visibility": "EXTERNAL_ON_EXECUTION",
                }
            )
        else:
            externally_visible_on_execution.append(
                {
                    "field": "Beneficiary Folio (`recipient`)",
                    "value_preview": "SELF_PORTFOLIO (internal demat/folio reallocation)",
                    "destination": venue,
                    "visibility": "EXTERNAL_ON_EXECUTION",
                }
            )

    return {
        "executes_externally": executes_externally,
        "summary": (
            "External order details will ONLY be transmitted if you approve the 60s cryptographic token."
            if executes_externally
            else "Zero external disclosure — read-only / clarification step stays 100% local."
        ),
        "private_local": private_local,
        "externally_visible_on_execution": externally_visible_on_execution,
    }
