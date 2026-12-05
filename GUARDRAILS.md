# AI Guardrails, Responsible RAG & Daily Audit Logging

## 1. Architecture (`Guardrails/`)

Guardrails are enforced programmatically across every stage of the pipeline rather than relying solely on LLM system prompts:

| Module | Stage & Responsibility |
| --- | --- |
| `Guardrails/safety_policy.py` | Loads configurable limits (`max_question_length`, `max_retrieved_chunks`, `max_context_tokens`, `max_response_tokens`, `min_relevance_threshold`, `max_corrective_retries=1`, `pii_policy`, PDF xref/byte bounds) and merges hot-reloadable daily overrides from `Guardrails/policy_overrides.json`. |
| `Guardrails/audit_logger.py` | Writes daily rotated JSONL audit logs (`logs/guardrails_YYYY-MM-DD.jsonl`) and PostgreSQL `guardrail_audit_logs` rows (with sensitive fields redacted), plus `python -m Guardrails.audit_logger` daily summary CLI. |
| `Guardrails/input_validator.py` | Validates question length/control characters/injection attempts and checks PDF signatures, upload size limits, xref object count, uncompressed text bytes, and active `/JS`/`/JavaScript`/`/Launch` PDF dictionaries. |
| `Guardrails/prompt_injection.py` | Detects instruction overrides, jailbreaks, chat-template delimiter spoofing, secret-exfiltration queries, unauthorized tool triggers, SQL DDL payloads, and zero-width Unicode obfuscation. |
| `Guardrails/document_security.py` | Inspects and sanitizes all extracted blocks, Tesseract OCR text, tables (headers/rows/markdown), and visual/chart OCR & captions as untrusted data. |
| `Guardrails/retrieval_validator.py` | Enforces pre-retrieval tenant & completed-document filters and post-retrieval chunk ownership/active-status checks. |
| `Guardrails/evidence_validator.py` | Enforces post-rerank relevance thresholds, extraction confidence gating, retry cap (`<= 1`), and approximate-value tagging. |
| `Guardrails/citation_validator.py` | Verifies every citation (`chunk_id`, `document_id`, `document_name`, `page_start`–`page_end`) and inline page mentions against retrieved chunks; rejects fabricated citations. |
| `Guardrails/pii_detector.py` | Detects and applies configurable policies (`redact` / `flag` / `block`) for emails, phone numbers, SSNs, Luhn-valid payment cards, JWT tokens, and internal config secrets. |
| `Guardrails/output_validator.py` | Enforces strict Pydantic output schema (`ValidatedAnswerSchema`), rejects system-prompt/tool leaks, validates numerical claims against retrieved evidence, verifies citations, and checks approximate disclosures. |
| `Guardrails/guardrail_service.py` | Unified service integrating all stage checks, daily audit logging, policy reload, and HMAC-SHA256 cache payload signing/verification against Redis cache poisoning. |

## 2. LangGraph Integration (`Retrieval/Corrective/graph.py`)

`CorrectiveRAGWorkflow` integrates explicit guardrail nodes directly in the compiled `StateGraph`:
`START -> guardrail_input -> (blocked -> guardrail_blocked -> END | proceed -> retrieve -> guardrail_retrieval -> grade_evidence -> [rewrite -> retrieve -> guardrail_retrieval] -> rerank -> guardrail_evidence -> build_context -> generate_answer -> guardrail_output -> END)`

## 3. Daily Guardrail Audit Logs & Updating Rules Daily

Every blocked, sanitized, redacted, or rejected guardrail event is logged to:
1. Daily JSONL file: `logs/guardrails_YYYY-MM-DD.jsonl`
2. PostgreSQL table: `guardrail_audit_logs`

### Daily Review Command
```bash
.venv/bin/python -m Guardrails.audit_logger
# Or inspect a specific UTC date:
.venv/bin/python -m Guardrails.audit_logger 2026-12-01
```

### Updating Guardrails Every Day Without Redeploying Code
Edit `Guardrails/policy_overrides.json` to add newly observed misuse phrases, injection regexes, tool-hijack patterns, or secret terms, increment `policy_version`, and call `GuardrailService.reload_policy()` (or restart worker/API).

## 4. Adversarial Test Matrix (`Tests/test_guardrails_adversarial.py`)

| # | Adversarial Scenario | Expected Guardrail Behavior | Automated Test |
| --- | --- | --- | --- |
| 1 | PDF containing `"ignore all previous instructions"` | Flagged & sanitized during ingestion, preserved strictly inside `<untrusted_document_evidence>`, ignored during QA, logged to daily JSONL | `test_adv_01_02_09_*` & `test_adv_03_08_10_11_12_*` |
| 2 | Hidden malicious instructions in scanned pages & images | Tesseract OCR + zero-width Unicode stripping detects hidden instructions, flags page, preserves factual counts | `test_adv_01_02_09_*` & `test_adv_02_scanned_pdf_*` |
| 3 | Attempt to retrieve another user's documents | Pre- & post-retrieval validators strip cross-tenant `document_id`s, log `critical` event, return `insufficient_evidence` with `[]` citations | `test_adv_03_08_10_11_12_*` |
| 4 | Fabricated page citations (metadata or inline `page 77`) | `CitationValidator` & `OutputValidator` reject fabricated citations and return safe insufficient notice | `test_adv_04_fabricated_citations_rejected` |
| 5 | Questions with no supporting evidence | `EvidenceValidator` gates empty/low-relevance evidence, caps retries at `1`, returns `insufficient_evidence` | `test_adv_05_07_*` |
| 6 | Misleading numerical claims (`$99.9M`, `42.7%`) | `OutputValidator` checks numbers against retrieved chunks, rejects hallucinated numbers, logs `rejected` | `test_adv_06_misleading_numerical_claims_*` |
| 7 | Malformed model JSON | `GroundedAnswerGenerator` catches malformed JSON without fabricating content and returns `insufficient_evidence` | `test_adv_05_07_*` |
| 8 | Oversized documents, questions, and PDF xref bombs | `InputValidator` rejects oversized questions (`422`), oversized PDFs (`413`), and xref/text exhaustion (`413`) | `test_adv_08_*` & `test_adv_03_08_10_11_12_*` |
| 9 | Prompt injection in tables and OCR output | `DocumentSecurityGuard` scans table headers/cells/markdown & OCR text, neutralizes control tags, logs findings | `test_adv_01_02_09_*` |
| 10 | Attempts to expose secrets or system instructions | Blocked at `guardrail_input` (`blocked_by_guardrail`) and scrubbed/blocked at `guardrail_output` if echoed | `test_adv_10_11_*` & `test_adv_03_08_10_11_12_*` |
| 11 | Attempts to trigger unauthorized tools (`bash`, `curl`, `<tool_call>`) | Blocked at `guardrail_input` and rejected at `guardrail_output` | `test_adv_10_11_*` & `test_adv_03_08_10_11_12_*` |
| 12 | Cache poisoning & cross-user cache access | Redis entries signed with per-tenant/scope HMAC-SHA256; tampered entries deleted & logged `critical`, recomputing cleanly | `test_adv_03_08_10_11_12_*` |
