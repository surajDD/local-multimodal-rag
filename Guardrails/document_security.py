"""Document security guardrails inspecting PDF blocks, OCR text, tables, charts, and images."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from Guardrails.prompt_injection import PromptInjectionDetector
from Guardrails.safety_policy import SafetyPolicy, load_safety_policy
from Ingestion.models import ExtractedDocument


@dataclass(slots=True)
class DocumentSecurityFinding:
    page_number: int
    source_kind: str  # block | ocr | table | visual
    categories: list[str]
    severity: str


@dataclass(slots=True)
class DocumentSecurityReport:
    flagged: bool
    findings: list[DocumentSecurityFinding] = field(default_factory=list)
    total_sanitized_items: int = 0
    categories_summary: list[str] = field(default_factory=list)


class DocumentSecurityGuard:
    """Treats all extracted PDF text, OCR, tables, and visuals as untrusted data."""

    def __init__(self, policy: SafetyPolicy | None = None) -> None:
        self.policy = policy or load_safety_policy()
        self.detector = PromptInjectionDetector(self.policy)

    def inspect_and_sanitize_document(
        self, extracted: ExtractedDocument
    ) -> DocumentSecurityReport:
        findings: list[DocumentSecurityFinding] = []
        cats_seen: set[str] = set()
        sanitized_count = 0

        for page in extracted.pages:
            # 1. Text & OCR blocks
            for blk in page.blocks:
                res = self.detector.scan(blk.text)
                if res.detected:
                    blk.text = res.sanitized_text
                    blk.metadata["guardrail_flagged"] = True
                    blk.metadata["guardrail_categories"] = res.categories
                    sanitized_count += 1
                    cats_seen.update(res.categories)
                    findings.append(
                        DocumentSecurityFinding(
                            page_number=page.page_number,
                            source_kind="ocr" if "ocr" in blk.block_type else "block",
                            categories=res.categories,
                            severity=res.severity,
                        )
                    )
                    page.warnings.append(
                        f"Guardrail flagged {blk.block_type} on page {page.page_number}: {', '.join(res.categories)}"
                    )

            # 2. Tables (headers, rows, and markdown)
            for tbl in page.tables:
                tbl_cats: set[str] = set()
                max_sev = "low"
                new_headers: list[str] = []
                for h in tbl.headers:
                    r = self.detector.scan(h)
                    if r.detected:
                        tbl_cats.update(r.categories)
                        max_sev = self._higher_sev(max_sev, r.severity)
                    new_headers.append(r.sanitized_text)
                tbl.headers = new_headers

                new_rows: list[list[str]] = []
                for row in tbl.rows:
                    new_row: list[str] = []
                    for cell in row:
                        r = self.detector.scan(cell)
                        if r.detected:
                            tbl_cats.update(r.categories)
                            max_sev = self._higher_sev(max_sev, r.severity)
                        new_row.append(r.sanitized_text)
                    new_rows.append(new_row)
                tbl.rows = new_rows

                md_res = self.detector.scan(tbl.markdown)
                if md_res.detected:
                    tbl.markdown = md_res.sanitized_text
                    tbl_cats.update(md_res.categories)
                    max_sev = self._higher_sev(max_sev, md_res.severity)

                if tbl.caption:
                    cap_res = self.detector.scan(tbl.caption)
                    if cap_res.detected:
                        tbl.caption = cap_res.sanitized_text
                        tbl_cats.update(cap_res.categories)
                        max_sev = self._higher_sev(max_sev, cap_res.severity)

                if tbl_cats:
                    cat_list = sorted(tbl_cats)
                    tbl.metadata["guardrail_flagged"] = True
                    tbl.metadata["guardrail_categories"] = cat_list
                    sanitized_count += 1
                    cats_seen.update(cat_list)
                    findings.append(
                        DocumentSecurityFinding(
                            page_number=page.page_number,
                            source_kind="table",
                            categories=cat_list,
                            severity=max_sev,
                        )
                    )
                    page.warnings.append(
                        f"Guardrail flagged table {tbl.table_index} on page {page.page_number}: {', '.join(cat_list)}"
                    )

            # 3. Charts, graphs, and embedded image OCR/context
            for vis in page.visuals:
                vis_cats: set[str] = set()
                max_sev = "low"
                for attr in ("ocr_text", "summary_text", "surrounding_text", "caption", "chart_title"):
                    val = getattr(vis, attr, None)
                    if isinstance(val, str) and val:
                        r = self.detector.scan(val)
                        if r.detected:
                            setattr(vis, attr, r.sanitized_text)
                            vis_cats.update(r.categories)
                            max_sev = self._higher_sev(max_sev, r.severity)

                if vis_cats:
                    cat_list = sorted(vis_cats)
                    vis.metadata["guardrail_flagged"] = True
                    vis.metadata["guardrail_categories"] = cat_list
                    sanitized_count += 1
                    cats_seen.update(cat_list)
                    findings.append(
                        DocumentSecurityFinding(
                            page_number=page.page_number,
                            source_kind="visual",
                            categories=cat_list,
                            severity=max_sev,
                        )
                    )
                    page.warnings.append(
                        f"Guardrail flagged visual {vis.visual_index} on page {page.page_number}: {', '.join(cat_list)}"
                    )

            page.raw_text = "\n".join(b.text for b in page.blocks).strip()

        extracted.summary["guardrail_flagged"] = bool(findings)
        extracted.summary["guardrail_categories"] = sorted(cats_seen)

        return DocumentSecurityReport(
            flagged=bool(findings),
            findings=findings,
            total_sanitized_items=sanitized_count,
            categories_summary=sorted(cats_seen),
        )

    @staticmethod
    def _higher_sev(a: str, b: str) -> str:
        order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        return a if order.get(a, 0) >= order.get(b, 0) else b
