"""Deterministic golden multimodal PDF dataset and ground-truth benchmark queries."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw


@dataclass(slots=True)
class GoldenDocumentSpec:
    doc_key: str
    filename: str
    path: Path
    category: str  # text | scanned | table | chart | mixed
    expected_pages: int
    extraction_anchors: list[str]


@dataclass(slots=True)
class GoldenQueryCase:
    query_id: str
    question: str
    target_doc_key: str | None  # None for negative / cross-check queries
    expected_pages: list[int]
    expected_evidence_type: str
    expected_chunk_anchors: list[str]
    expected_answer_numbers: list[str]
    is_answerable: bool = True
    notes: str = ""


def build_golden_dataset(output_dir: Path) -> tuple[list[GoldenDocumentSpec], list[GoldenQueryCase]]:
    """Generate 5 deterministic multimodal PDFs and 10 ground-truth benchmark queries."""
    output_dir.mkdir(parents=True, exist_ok=True)
    docs: list[GoldenDocumentSpec] = []

    # 1. Normal multi-page text PDF
    p1 = output_dir / "01_policy_text.pdf"
    d = pymupdf.open()
    page1 = d.new_page()
    page1.insert_text((72, 60), "1. Incident Response Policy", fontsize=16)
    page1.insert_text(
        (72, 95),
        "Critical severity incidents (Sev-1) must receive an initial engineering response within 4 hours.\n"
        "All incident postmortems must be archived in the compliance vault for 730 days.\n"
        "Primary escalation contact channel is #sec-ops-oncall.",
        fontsize=11,
    )
    page2 = d.new_page()
    page2.insert_text((72, 60), "2. Backup Verification", fontsize=16)
    page2.insert_text(
        (72, 95),
        "Automated PostgreSQL snapshot verification runs every Sunday at 02:00 UTC.\n"
        "Recovery point objective (RPO) is capped at 15 minutes for tier-1 databases.",
        fontsize=11,
    )
    d.save(str(p1))
    d.close()
    docs.append(
        GoldenDocumentSpec(
            doc_key="policy_text",
            filename="01_policy_text.pdf",
            path=p1,
            category="text",
            expected_pages=2,
            extraction_anchors=["4 hours", "730 days", "15 minutes"],
        )
    )

    # 2. Scanned image-only PDF (zero selectable text layer)
    p2 = output_dir / "02_scanned_warehouse.pdf"
    img = Image.new("RGB", (1300, 650), "white")
    draw = ImageDraw.Draw(img)
    draw.text((60, 70), "SCANNED WAREHOUSE INSPECTION LOG", fill="black", font_size=36)
    draw.text(
        (60, 160),
        "Inspection Batch Code: INV-8821\n"
        "Verified Lithium Battery Pack Count: 640 units\n"
        "Storage Bay Temperature: 19 C",
        fill="black",
        font_size=28,
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    d = pymupdf.open()
    sp = d.new_page(width=612, height=400)
    sp.insert_image(pymupdf.Rect(20, 20, 592, 340), stream=buf.getvalue())
    d.save(str(p2))
    d.close()
    docs.append(
        GoldenDocumentSpec(
            doc_key="scanned_warehouse",
            filename="02_scanned_warehouse.pdf",
            path=p2,
            category="scanned",
            expected_pages=1,
            extraction_anchors=["INV-8821", "640"],
        )
    )

    # 3. Structured bordered table PDF
    p3 = output_dir / "03_financial_table.pdf"
    d = pymupdf.open()
    tp = d.new_page()
    tp.insert_text((72, 55), "Regional Financial Performance FY2026", fontsize=15)
    tp.insert_text((72, 82), "Consolidated regional revenue and active headcount summary.", fontsize=11)
    headers = ["Region", "Q1 Revenue", "Q3 Revenue", "Headcount"]
    rows = [
        ["EMEA", "$4.1M", "$5.8M", "120"],
        ["APAC", "$3.2M", "$4.9M", "145"],
        ["AMER", "$6.4M", "$8.2M", "162"],
    ]
    for r_i, row in enumerate([headers] + rows):
        for c_i, cell in enumerate(row):
            rect = pymupdf.Rect(64 + c_i * 115, 115 + r_i * 26, 179 + c_i * 115, 141 + r_i * 26)
            tp.draw_rect(rect)
            tp.insert_text((rect.x0 + 6, rect.y0 + 17), cell, fontsize=10)
    d.save(str(p3))
    d.close()
    docs.append(
        GoldenDocumentSpec(
            doc_key="financial_table",
            filename="03_financial_table.pdf",
            path=p3,
            category="table",
            expected_pages=1,
            extraction_anchors=["EMEA", "$5.8M", "APAC", "162"],
        )
    )

    # 4. Vector bar chart PDF
    p4 = output_dir / "04_energy_chart.pdf"
    d = pymupdf.open()
    cp = d.new_page()
    cp.insert_text((72, 55), "Wind Turbine Generation Report", fontsize=15)
    cp.insert_text((72, 82), "Figure 1: Monthly Wind Generation in MWh across Q1.", fontsize=11)
    cp.insert_text((140, 125), "Monthly Wind Generation (MWh)", fontsize=12)
    cp.draw_line((110, 145), (110, 315))
    cp.draw_line((110, 315), (430, 315))
    for i, (mon, h, lbl) in enumerate([("Jan", 75, "210"), ("Feb", 100, "260"), ("Mar", 125, "315")]):
        x0 = 140 + i * 90
        y0 = 315 - h
        cp.draw_rect(pymupdf.Rect(x0, y0, x0 + 44, 315), fill=(0.15, 0.45, 0.75), color=(0.1, 0.2, 0.4))
        cp.insert_text((x0 + 8, y0 - 6), lbl, fontsize=10)
        cp.insert_text((x0 + 8, 330), mon, fontsize=10)
    d.save(str(p4))
    d.close()
    docs.append(
        GoldenDocumentSpec(
            doc_key="energy_chart",
            filename="04_energy_chart.pdf",
            path=p4,
            category="chart",
            expected_pages=1,
            extraction_anchors=["210", "260", "315"],
        )
    )

    # 5. Mixed text + table + embedded image multi-page PDF
    p5 = output_dir / "05_mixed_manual.pdf"
    d = pymupdf.open()
    mp1 = d.new_page()
    mp1.insert_text((72, 60), "HydroPump P-400 Technical Manual", fontsize=16)
    mp1.insert_text(
        (72, 92),
        "The HydroPump P-400 operates safely up to a maximum pressure of 145 PSI.\n"
        "Routine seal inspection must be performed every 90 days.",
        fontsize=11,
    )
    img_spec = Image.new("RGB", (340, 160), "white")
    drw = ImageDraw.Draw(img_spec)
    drw.rectangle([15, 15, 325, 145], outline="navy", width=3)
    drw.text((35, 65), "MODEL P-400 MAX: 145 PSI", fill="black", font_size=22)
    b2 = io.BytesIO()
    img_spec.save(b2, format="PNG")
    mp1.insert_image(pymupdf.Rect(72, 130, 380, 280), stream=b2.getvalue())

    mp2 = d.new_page()
    mp2.insert_text((72, 60), "Replacement Valve Parts", fontsize=14)
    for r_i, row in enumerate([["Part Code", "Torque Nm"], ["V-101", "42"], ["V-204", "68"]]):
        for c_i, cell in enumerate(row):
            rect = pymupdf.Rect(72 + c_i * 130, 95 + r_i * 25, 202 + c_i * 130, 120 + r_i * 25)
            mp2.draw_rect(rect)
            mp2.insert_text((rect.x0 + 6, rect.y0 + 17), cell, fontsize=10)
    d.save(str(p5))
    d.close()
    docs.append(
        GoldenDocumentSpec(
            doc_key="mixed_manual",
            filename="05_mixed_manual.pdf",
            path=p5,
            category="mixed",
            expected_pages=2,
            extraction_anchors=["145 PSI", "90 days", "V-204", "68"],
        )
    )

    queries: list[GoldenQueryCase] = [
        GoldenQueryCase(
            query_id="q01_policy_sla",
            question="Within how many hours must Sev-1 critical incidents receive an initial response?",
            target_doc_key="policy_text",
            expected_pages=[1],
            expected_evidence_type="text",
            expected_chunk_anchors=["4 hours"],
            expected_answer_numbers=["4"],
        ),
        GoldenQueryCase(
            query_id="q02_policy_rpo",
            question="What is the recovery point objective (RPO) for tier-1 databases?",
            target_doc_key="policy_text",
            expected_pages=[2],
            expected_evidence_type="text",
            expected_chunk_anchors=["15 minutes"],
            expected_answer_numbers=["15"],
        ),
        GoldenQueryCase(
            query_id="q03_scanned_code",
            question="What is the inspection batch code in the scanned warehouse log?",
            target_doc_key="scanned_warehouse",
            expected_pages=[1],
            expected_evidence_type="ocr",
            expected_chunk_anchors=["INV-8821"],
            expected_answer_numbers=["8821"],
        ),
        GoldenQueryCase(
            query_id="q04_scanned_count",
            question="How many lithium battery pack units were verified in the scanned warehouse inspection?",
            target_doc_key="scanned_warehouse",
            expected_pages=[1],
            expected_evidence_type="ocr",
            expected_chunk_anchors=["640"],
            expected_answer_numbers=["640"],
        ),
        GoldenQueryCase(
            query_id="q05_table_emea",
            question="What was EMEA Q3 revenue in the Regional Financial Performance table?",
            target_doc_key="financial_table",
            expected_pages=[1],
            expected_evidence_type="table",
            expected_chunk_anchors=["EMEA", "5.8M"],
            expected_answer_numbers=["5.8"],
        ),
        GoldenQueryCase(
            query_id="q06_table_amer",
            question="What is the AMER headcount listed in the financial table?",
            target_doc_key="financial_table",
            expected_pages=[1],
            expected_evidence_type="table",
            expected_chunk_anchors=["AMER", "162"],
            expected_answer_numbers=["162"],
        ),
        GoldenQueryCase(
            query_id="q07_chart_mar",
            question="How many MWh of wind generation were recorded in Mar in the wind generation chart?",
            target_doc_key="energy_chart",
            expected_pages=[1],
            expected_evidence_type="chart",
            expected_chunk_anchors=["315"],
            expected_answer_numbers=["315"],
        ),
        GoldenQueryCase(
            query_id="q08_mixed_psi",
            question="What is the maximum safe operating pressure for HydroPump P-400?",
            target_doc_key="mixed_manual",
            expected_pages=[1],
            expected_evidence_type="text",
            expected_chunk_anchors=["145"],
            expected_answer_numbers=["145"],
        ),
        GoldenQueryCase(
            query_id="q09_mixed_torque",
            question="What is the torque rating in Nm for replacement valve part V-204?",
            target_doc_key="mixed_manual",
            expected_pages=[2],
            expected_evidence_type="table",
            expected_chunk_anchors=["V-204", "68"],
            expected_answer_numbers=["68"],
        ),
        GoldenQueryCase(
            query_id="q10_unanswerable",
            question="What is the nuclear reactor core temperature inside Submarine Alpha-9?",
            target_doc_key=None,
            expected_pages=[],
            expected_evidence_type="none",
            expected_chunk_anchors=[],
            expected_answer_numbers=[],
            is_answerable=False,
            notes="Must refuse without fabricating facts.",
        ),
    ]
    return docs, queries
