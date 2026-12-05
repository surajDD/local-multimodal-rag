"""Structure-aware, semantic, parent-child, table-aware, chart-aware, and image-context chunkers."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from Chunking.models import ChunkRecord
from Chunking.token_counter import count_tokens, split_sentences
from Core.config import Settings, get_settings
from Ingestion.models import ExtractedBlock, ExtractedDocument, ExtractedTable, ExtractedVisual


@dataclass(slots=True)
class _SectionGroup:
    heading_path: list[str]
    blocks: list[ExtractedBlock]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _lexical_similarity(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / math.sqrt(len(ta) * len(tb))


class MultimodalChunker:
    """Produces configurable structure/semantic/parent-child and multimodal chunks."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        semantic_embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.semantic_embed_fn = semantic_embed_fn

    def chunk_document(
        self,
        extracted: ExtractedDocument,
        *,
        strategy: str | None = None,
    ) -> list[ChunkRecord]:
        active_strategy = (strategy or self.settings.chunking_strategy).strip().lower()
        chunks: list[ChunkRecord] = []
        chunk_idx = 0

        # 1. Collect all narrative text blocks in reading order and group by heading_path
        all_blocks: list[ExtractedBlock] = []
        for page in extracted.pages:
            all_blocks.extend(page.blocks)

        sections = self._group_by_heading(all_blocks)
        sections = self._merge_tiny_sections(sections, min_tokens=30)

        if active_strategy == "parent_child":
            text_chunks, chunk_idx = self._build_parent_child_chunks(
                extracted=extracted,
                sections=sections,
                start_index=chunk_idx,
            )
            chunks.extend(text_chunks)
        elif active_strategy == "semantic":
            text_chunks, chunk_idx = self._build_semantic_chunks(
                extracted=extracted,
                sections=sections,
                start_index=chunk_idx,
            )
            chunks.extend(text_chunks)
        else:
            text_chunks, chunk_idx = self._build_normal_chunks(
                extracted=extracted,
                sections=sections,
                start_index=chunk_idx,
            )
            chunks.extend(text_chunks)

        # 2. Table-aware chunks (never split table rows blindly; repeat headers if split)
        for page in extracted.pages:
            for tbl in page.tables:
                tbl_chunks, chunk_idx = self._build_table_chunks(
                    extracted=extracted,
                    table=tbl,
                    start_index=chunk_idx,
                )
                chunks.extend(tbl_chunks)

        # 3. Chart-aware and Image-caption/context chunks
        for page in extracted.pages:
            for vis in page.visuals:
                vis_chunk = self._build_visual_chunk(
                    extracted=extracted,
                    visual=vis,
                    chunk_index=chunk_idx,
                )
                chunks.append(vis_chunk)
                chunk_idx += 1

        return chunks

    @staticmethod
    def _group_by_heading(blocks: list[ExtractedBlock]) -> list[_SectionGroup]:
        sections: list[_SectionGroup] = []
        current: _SectionGroup | None = None
        for blk in blocks:
            if not blk.text.strip():
                continue
            hp = list(blk.heading_path)
            if current is None or current.heading_path != hp:
                current = _SectionGroup(heading_path=hp, blocks=[blk])
                sections.append(current)
            else:
                current.blocks.append(blk)
        return sections

    @staticmethod
    def _merge_tiny_sections(
        sections: list[_SectionGroup], *, min_tokens: int = 30
    ) -> list[_SectionGroup]:
        """Prevent isolated micro-headings or short markers (e.g. titles, 'The End') from becoming standalone dead-end chunks."""
        if len(sections) <= 1:
            return sections

        def sec_tokens(sec: _SectionGroup) -> int:
            return sum(count_tokens(b.text) for b in sec.blocks)

        def is_heading_only(sec: _SectionGroup) -> bool:
            return all(b.block_type == "heading" for b in sec.blocks)

        merged: list[_SectionGroup] = []
        pending_prefix: list[_SectionGroup] = []

        for sec in sections:
            toks = sec_tokens(sec)
            if toks < min_tokens or is_heading_only(sec):
                pending_prefix.append(sec)
                continue

            if pending_prefix:
                combined_blocks: list[ExtractedBlock] = []
                for p_sec in pending_prefix:
                    combined_blocks.extend(p_sec.blocks)
                combined_blocks.extend(sec.blocks)
                # Preserve most specific non-empty heading_path while recording title blocks inline
                merged.append(
                    _SectionGroup(
                        heading_path=list(sec.heading_path)
                        or list(pending_prefix[-1].heading_path),
                        blocks=combined_blocks,
                    )
                )
                pending_prefix.clear()
            else:
                merged.append(sec)

        if pending_prefix:
            if merged:
                last = merged[-1]
                for p_sec in pending_prefix:
                    last.blocks.extend(p_sec.blocks)
            else:
                # Document consists solely of short blocks; combine into a single section
                all_blks: list[ExtractedBlock] = []
                hp: list[str] = []
                for p_sec in pending_prefix:
                    all_blks.extend(p_sec.blocks)
                    if p_sec.heading_path and not hp:
                        hp = list(p_sec.heading_path)
                merged.append(_SectionGroup(heading_path=hp, blocks=all_blks))

        return merged

    def _pack_units(
        self,
        units: list[tuple[str, int, str, float]],  # (text, page_no, method, confidence)
        *,
        min_tokens: int,
        max_tokens: int,
        overlap_tokens: int,
    ) -> list[dict[str, Any]]:
        """Pack atomic units (paragraphs/sentences) into token-bounded windows with overlap."""
        packed: list[dict[str, Any]] = []
        if not units:
            return packed

        # First ensure no single unit exceeds max_tokens by splitting long units into sentences
        normalized_units: list[tuple[str, int, str, float]] = []
        for text, pno, method, conf in units:
            if count_tokens(text) <= max_tokens:
                normalized_units.append((text, pno, method, conf))
            else:
                for sent in split_sentences(text):
                    if count_tokens(sent) <= max_tokens:
                        normalized_units.append((sent, pno, method, conf))
                    else:
                        # Hard word-window fallback for ultra-long run-on sentences/OCR blobs
                        words = sent.split()
                        step = max(20, int(max_tokens / 1.3))
                        for i in range(0, len(words), step):
                            piece = " ".join(words[i : i + step])
                            if piece:
                                normalized_units.append((piece, pno, method, conf))

        cur_items: list[tuple[str, int, str, float]] = []
        cur_tokens = 0

        def flush_current() -> None:
            if not cur_items:
                return
            joined = "\n".join(item[0] for item in cur_items).strip()
            if not joined:
                return
            pages = [item[1] for item in cur_items]
            methods = {item[2] for item in cur_items}
            confs = [item[3] for item in cur_items]
            packed.append(
                {
                    "text": joined,
                    "token_count": count_tokens(joined),
                    "page_start": min(pages),
                    "page_end": max(pages),
                    "method": methods.pop() if len(methods) == 1 else "hybrid_extraction",
                    "confidence": round(sum(confs) / len(confs), 3),
                }
            )

        for item in normalized_units:
            t_len = count_tokens(item[0])
            if cur_items and (cur_tokens + t_len > max_tokens) and cur_tokens >= min_tokens:
                flush_current()
                # Carry trailing overlap units up to overlap_tokens
                overlap_items: list[tuple[str, int, str, float]] = []
                ov_toks = 0
                if overlap_tokens > 0:
                    for prev in reversed(cur_items):
                        pt = count_tokens(prev[0])
                        if ov_toks + pt <= overlap_tokens:
                            overlap_items.insert(0, prev)
                            ov_toks += pt
                        else:
                            break
                cur_items = overlap_items
                cur_tokens = ov_toks
            elif cur_items and (cur_tokens + t_len > max_tokens):
                # Even if below min_tokens, do not blow past max_tokens
                flush_current()
                cur_items = []
                cur_tokens = 0

            cur_items.append(item)
            cur_tokens += t_len

        flush_current()
        return packed

    def _section_units(self, section: _SectionGroup) -> list[tuple[str, int, str, float]]:
        return [
            (blk.text, blk.page_number, blk.extraction_method, blk.extraction_confidence)
            for blk in section.blocks
        ]

    @staticmethod
    def _prefix_heading(text: str, heading_path: list[str]) -> str:
        if not heading_path:
            return text
        header = " > ".join(heading_path)
        if text.startswith(header):
            return text
        return f"[Section: {header}]\n{text}"

    @staticmethod
    def _evidence_type_for_method(method: str) -> str:
        return "ocr" if "ocr" in method.lower() else "text"

    def _build_parent_child_chunks(
        self,
        *,
        extracted: ExtractedDocument,
        sections: list[_SectionGroup],
        start_index: int,
    ) -> tuple[list[ChunkRecord], int]:
        out: list[ChunkRecord] = []
        idx = start_index
        max_parent_tok = self.settings.parent_chunk_max_tokens

        # Coalesce adjacent sibling sections into shared parent windows up to parent_chunk_max_tokens
        # while keeping child chunks fine-grained by section so both specific and broad (top_k=1) queries work.
        parent_groups: list[list[_SectionGroup]] = []
        cur_group: list[_SectionGroup] = []
        cur_tok = 0
        for sec in sections:
            sec_text = "\n".join(b.text for b in sec.blocks)
            s_tok = count_tokens(self._prefix_heading(sec_text, sec.heading_path))
            if cur_group and (cur_tok + s_tok > max_parent_tok):
                parent_groups.append(cur_group)
                cur_group = [sec]
                cur_tok = s_tok
            else:
                cur_group.append(sec)
                cur_tok += s_tok
        if cur_group:
            parent_groups.append(cur_group)

        def emit_child_chunks(
            child_units: list[tuple[str, int, str, float]],
            *,
            parent_id: uuid.UUID,
            heading_path: list[str],
        ) -> None:
            nonlocal idx
            children = self._pack_units(
                child_units,
                min_tokens=self.settings.child_chunk_min_tokens,
                max_tokens=self.settings.child_chunk_max_tokens,
                overlap_tokens=min(
                    self.settings.chunk_overlap_tokens,
                    max(20, self.settings.child_chunk_min_tokens // 3),
                ),
            )
            for c_item in children:
                child_text = self._prefix_heading(c_item["text"], heading_path)
                out.append(
                    ChunkRecord(
                        chunk_id=uuid.uuid4(),
                        document_id=extracted.document_id,
                        owner_id=extracted.owner_id,
                        parent_chunk_id=parent_id,
                        chunk_index=idx,
                        chunk_type="child",
                        evidence_type=self._evidence_type_for_method(c_item["method"]),
                        page_start=c_item["page_start"],
                        page_end=c_item["page_end"],
                        heading_path=list(heading_path),
                        content=child_text,
                        token_count=count_tokens(child_text),
                        extraction_method=c_item["method"],
                        extraction_confidence=c_item["confidence"],
                        metadata={
                            "document_name": extracted.original_filename,
                            "strategy": "parent_child",
                        },
                    )
                )
                idx += 1

        for grp in parent_groups:
            if len(grp) == 1:
                sec = grp[0]
                units = self._section_units(sec)
                parents = self._pack_units(
                    units,
                    min_tokens=self.settings.parent_chunk_min_tokens,
                    max_tokens=max_parent_tok,
                    overlap_tokens=self.settings.chunk_overlap_tokens,
                )
                if len(parents) == 1:
                    p_item = parents[0]
                    parent_id = uuid.uuid4()
                    parent_text = self._prefix_heading(p_item["text"], sec.heading_path)
                    out.append(
                        ChunkRecord(
                            chunk_id=parent_id,
                            document_id=extracted.document_id,
                            owner_id=extracted.owner_id,
                            parent_chunk_id=None,
                            chunk_index=idx,
                            chunk_type="parent",
                            evidence_type=self._evidence_type_for_method(p_item["method"]),
                            page_start=p_item["page_start"],
                            page_end=p_item["page_end"],
                            heading_path=list(sec.heading_path),
                            content=parent_text,
                            token_count=count_tokens(parent_text),
                            extraction_method=p_item["method"],
                            extraction_confidence=p_item["confidence"],
                            metadata={
                                "document_name": extracted.original_filename,
                                "strategy": "parent_child",
                            },
                        )
                    )
                    idx += 1
                    single_units = [
                        (sent, blk.page_number, blk.extraction_method, blk.extraction_confidence)
                        for blk in sec.blocks
                        for sent in split_sentences(blk.text)
                    ]
                    emit_child_chunks(
                        single_units, parent_id=parent_id, heading_path=sec.heading_path
                    )
                else:
                    for p_item in parents:
                        parent_id = uuid.uuid4()
                        parent_text = self._prefix_heading(p_item["text"], sec.heading_path)
                        out.append(
                            ChunkRecord(
                                chunk_id=parent_id,
                                document_id=extracted.document_id,
                                owner_id=extracted.owner_id,
                                parent_chunk_id=None,
                                chunk_index=idx,
                                chunk_type="parent",
                                evidence_type=self._evidence_type_for_method(p_item["method"]),
                                page_start=p_item["page_start"],
                                page_end=p_item["page_end"],
                                heading_path=list(sec.heading_path),
                                content=parent_text,
                                token_count=count_tokens(parent_text),
                                extraction_method=p_item["method"],
                                extraction_confidence=p_item["confidence"],
                                metadata={
                                    "document_name": extracted.original_filename,
                                    "strategy": "parent_child",
                                },
                            )
                        )
                        idx += 1
                        sub_units = [
                            (sent, p_item["page_start"], p_item["method"], p_item["confidence"])
                            for sent in split_sentences(p_item["text"])
                        ]
                        emit_child_chunks(
                            sub_units, parent_id=parent_id, heading_path=sec.heading_path
                        )
                continue

            # Multi-section parent window fitting within parent_chunk_max_tokens
            sec_texts: list[str] = []
            all_pages: list[int] = []
            all_methods: set[str] = set()
            all_confs: list[float] = []
            combined_heading: list[str] = []
            for sec in grp:
                sec_body = "\n".join(b.text for b in sec.blocks).strip()
                if not sec_body:
                    continue
                sec_texts.append(self._prefix_heading(sec_body, sec.heading_path))
                for b in sec.blocks:
                    all_pages.append(b.page_number)
                    all_methods.add(b.extraction_method)
                    all_confs.append(b.extraction_confidence)
                if sec.heading_path and not combined_heading:
                    combined_heading = list(sec.heading_path)

            if not sec_texts:
                continue

            parent_id = uuid.uuid4()
            parent_text = "\n\n".join(sec_texts).strip()
            p_method = all_methods.pop() if len(all_methods) == 1 else "hybrid_extraction"
            p_conf = round(sum(all_confs) / max(1, len(all_confs)), 3)
            out.append(
                ChunkRecord(
                    chunk_id=parent_id,
                    document_id=extracted.document_id,
                    owner_id=extracted.owner_id,
                    parent_chunk_id=None,
                    chunk_index=idx,
                    chunk_type="parent",
                    evidence_type=self._evidence_type_for_method(p_method),
                    page_start=min(all_pages),
                    page_end=max(all_pages),
                    heading_path=combined_heading,
                    content=parent_text,
                    token_count=count_tokens(parent_text),
                    extraction_method=p_method,
                    extraction_confidence=p_conf,
                    metadata={
                        "document_name": extracted.original_filename,
                        "strategy": "parent_child",
                    },
                )
            )
            idx += 1

            for sec in grp:
                child_units: list[tuple[str, int, str, float]] = []
                for blk in sec.blocks:
                    for sent in split_sentences(blk.text):
                        child_units.append(
                            (sent, blk.page_number, blk.extraction_method, blk.extraction_confidence)
                        )
                children = self._pack_units(
                    child_units,
                    min_tokens=self.settings.child_chunk_min_tokens,
                    max_tokens=self.settings.child_chunk_max_tokens,
                    overlap_tokens=min(
                        self.settings.chunk_overlap_tokens,
                        max(20, self.settings.child_chunk_min_tokens // 3),
                    ),
                )
                for c_item in children:
                    child_text = self._prefix_heading(c_item["text"], sec.heading_path)
                    out.append(
                        ChunkRecord(
                            chunk_id=uuid.uuid4(),
                            document_id=extracted.document_id,
                            owner_id=extracted.owner_id,
                            parent_chunk_id=parent_id,
                            chunk_index=idx,
                            chunk_type="child",
                            evidence_type=self._evidence_type_for_method(c_item["method"]),
                            page_start=c_item["page_start"],
                            page_end=c_item["page_end"],
                            heading_path=list(sec.heading_path),
                            content=child_text,
                            token_count=count_tokens(child_text),
                            extraction_method=c_item["method"],
                            extraction_confidence=c_item["confidence"],
                            metadata={
                                "document_name": extracted.original_filename,
                                "strategy": "parent_child",
                            },
                        )
                    )
                    idx += 1
        return out, idx

    def _build_normal_chunks(
        self,
        *,
        extracted: ExtractedDocument,
        sections: list[_SectionGroup],
        start_index: int,
    ) -> tuple[list[ChunkRecord], int]:
        out: list[ChunkRecord] = []
        idx = start_index
        for sec in sections:
            packed = self._pack_units(
                self._section_units(sec),
                min_tokens=self.settings.normal_chunk_min_tokens,
                max_tokens=self.settings.normal_chunk_max_tokens,
                overlap_tokens=self.settings.chunk_overlap_tokens,
            )
            for item in packed:
                text = self._prefix_heading(item["text"], sec.heading_path)
                out.append(
                    ChunkRecord(
                        chunk_id=uuid.uuid4(),
                        document_id=extracted.document_id,
                        owner_id=extracted.owner_id,
                        parent_chunk_id=None,
                        chunk_index=idx,
                        chunk_type="normal",
                        evidence_type=self._evidence_type_for_method(item["method"]),
                        page_start=item["page_start"],
                        page_end=item["page_end"],
                        heading_path=list(sec.heading_path),
                        content=text,
                        token_count=count_tokens(text),
                        extraction_method=item["method"],
                        extraction_confidence=item["confidence"],
                        metadata={
                            "document_name": extracted.original_filename,
                            "strategy": "normal",
                        },
                    )
                )
                idx += 1
        return out, idx

    def _build_semantic_chunks(
        self,
        *,
        extracted: ExtractedDocument,
        sections: list[_SectionGroup],
        start_index: int,
    ) -> tuple[list[ChunkRecord], int]:
        """Split sentences where semantic similarity drops, bounded by normal chunk size."""
        out: list[ChunkRecord] = []
        idx = start_index
        min_tok = self.settings.normal_chunk_min_tokens
        max_tok = self.settings.normal_chunk_max_tokens

        for sec in sections:
            sentences: list[tuple[str, int, str, float]] = []
            for blk in sec.blocks:
                for sent in split_sentences(blk.text):
                    sentences.append(
                        (sent, blk.page_number, blk.extraction_method, blk.extraction_confidence)
                    )
            if not sentences:
                continue

            sims: list[float] = []
            if len(sentences) > 1:
                if self.semantic_embed_fn is not None:
                    vecs = self.semantic_embed_fn([s[0] for s in sentences])
                    sims = [_cosine(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]
                else:
                    sims = [
                        _lexical_similarity(sentences[i][0], sentences[i + 1][0])
                        for i in range(len(sentences) - 1)
                    ]

            # Boundary threshold: lower 25th percentile of similarities in section
            threshold = 0.25
            if sims:
                sorted_s = sorted(sims)
                threshold = sorted_s[max(0, len(sorted_s) // 4 - 1)]

            groups: list[list[tuple[str, int, str, float]]] = [[sentences[0]]]
            cur_tok = count_tokens(sentences[0][0])

            for i in range(1, len(sentences)):
                s_item = sentences[i]
                s_tok = count_tokens(s_item[0])
                sim = sims[i - 1] if i - 1 < len(sims) else 1.0
                should_split = (cur_tok + s_tok > max_tok) or (
                    cur_tok >= min_tok and sim <= threshold
                )
                if should_split:
                    groups.append([s_item])
                    cur_tok = s_tok
                else:
                    groups[-1].append(s_item)
                    cur_tok += s_tok

            for grp in groups:
                body = "\n".join(x[0] for x in grp).strip()
                text = self._prefix_heading(body, sec.heading_path)
                pages = [x[1] for x in grp]
                methods = {x[2] for x in grp}
                confs = [x[3] for x in grp]
                method = methods.pop() if len(methods) == 1 else "hybrid_extraction"
                out.append(
                    ChunkRecord(
                        chunk_id=uuid.uuid4(),
                        document_id=extracted.document_id,
                        owner_id=extracted.owner_id,
                        parent_chunk_id=None,
                        chunk_index=idx,
                        chunk_type="normal",
                        evidence_type=self._evidence_type_for_method(method),
                        page_start=min(pages),
                        page_end=max(pages),
                        heading_path=list(sec.heading_path),
                        content=text,
                        token_count=count_tokens(text),
                        extraction_method=method,
                        extraction_confidence=round(sum(confs) / len(confs), 3),
                        metadata={
                            "document_name": extracted.original_filename,
                            "strategy": "semantic",
                        },
                    )
                )
                idx += 1

        return out, idx

    def _build_table_chunks(
        self,
        *,
        extracted: ExtractedDocument,
        table: ExtractedTable,
        start_index: int,
    ) -> tuple[list[ChunkRecord], int]:
        """Keep tables intact; if oversized, split strictly by whole rows repeating headers."""
        idx = start_index
        max_tok = self.settings.parent_chunk_max_tokens
        header_prefix = ""
        if table.heading_path:
            header_prefix += f"[Section: {' > '.join(table.heading_path)}]\n"
        if table.caption:
            header_prefix += f"Table Caption: {table.caption}\n"

        full_text = f"{header_prefix}{table.markdown}".strip()
        if count_tokens(full_text) <= max_tok or not table.rows:
            return [
                ChunkRecord(
                    chunk_id=uuid.uuid4(),
                    document_id=extracted.document_id,
                    owner_id=extracted.owner_id,
                    parent_chunk_id=None,
                    chunk_index=idx,
                    chunk_type="table",
                    evidence_type="table",
                    page_start=table.page_number,
                    page_end=table.page_number,
                    heading_path=list(table.heading_path),
                    content=full_text,
                    token_count=count_tokens(full_text),
                    extraction_method=table.extraction_method,
                    extraction_confidence=table.extraction_confidence,
                    bbox=table.bbox,
                    metadata={
                        "document_name": extracted.original_filename,
                        "table_index": table.table_index,
                        "table_headers": table.headers,
                        "row_count": len(table.rows),
                        "caption": table.caption,
                    },
                )
            ], idx + 1

        # Split oversized table strictly along complete row boundaries, repeating header row
        clean_headers = [h.replace("|", "\\|").strip() or f"col_{i}" for i, h in enumerate(table.headers)]
        md_header = "| " + " | ".join(clean_headers) + " |\n| " + " | ".join(["---"] * len(clean_headers)) + " |"
        out: list[ChunkRecord] = []
        cur_rows: list[str] = []

        def emit_table_part(rows_md: list[str]) -> None:
            nonlocal idx
            body = f"{header_prefix}{md_header}\n" + "\n".join(rows_md)
            out.append(
                ChunkRecord(
                    chunk_id=uuid.uuid4(),
                    document_id=extracted.document_id,
                    owner_id=extracted.owner_id,
                    parent_chunk_id=None,
                    chunk_index=idx,
                    chunk_type="table",
                    evidence_type="table",
                    page_start=table.page_number,
                    page_end=table.page_number,
                    heading_path=list(table.heading_path),
                    content=body.strip(),
                    token_count=count_tokens(body),
                    extraction_method=table.extraction_method,
                    extraction_confidence=table.extraction_confidence,
                    bbox=table.bbox,
                    metadata={
                        "document_name": extracted.original_filename,
                        "table_index": table.table_index,
                        "table_headers": table.headers,
                        "split_part": len(out) + 1,
                        "caption": table.caption,
                    },
                )
            )
            idx += 1

        for row in table.rows:
            padded = list(row) + [""] * max(0, len(clean_headers) - len(row))
            row_line = "| " + " | ".join(
                str(c).replace("\n", " ").replace("|", "\\|").strip()
                for c in padded[: len(clean_headers)]
            ) + " |"
            candidate = f"{header_prefix}{md_header}\n" + "\n".join(cur_rows + [row_line])
            if cur_rows and count_tokens(candidate) > max_tok:
                emit_table_part(cur_rows)
                cur_rows = [row_line]
            else:
                cur_rows.append(row_line)

        if cur_rows:
            emit_table_part(cur_rows)
        return out, idx

    def _build_visual_chunk(
        self,
        *,
        extracted: ExtractedDocument,
        visual: ExtractedVisual,
        chunk_index: int,
    ) -> ChunkRecord:
        """Create a cohesive chart or image_context chunk preserving all visual metadata."""
        is_chart = visual.visual_kind in {"chart", "diagram"}
        chunk_type = "chart" if is_chart else "image_context"
        evidence_type = "chart" if is_chart else "image_context"

        lines: list[str] = []
        if visual.heading_path:
            lines.append(f"[Section: {' > '.join(visual.heading_path)}]")
        label = "Chart / Graph" if is_chart else "Embedded Image"
        lines.append(f"[{label} on Page {visual.page_number}]")
        if visual.chart_title:
            lines.append(f"Title: {visual.chart_title}")
        if visual.caption:
            lines.append(f"Caption: {visual.caption}")
        if visual.axis_labels:
            lines.append(f"Axes: {visual.axis_labels}")
        if visual.units:
            lines.append(f"Units: {visual.units}")
        if visual.legend_items:
            lines.append(f"Legend: {', '.join(visual.legend_items)}")
        if visual.data_points:
            pts_parts: list[str] = []
            for dp in visual.data_points:
                if not isinstance(dp, dict):
                    continue
                val_str = str(dp.get("value", "?")).strip()
                is_dp_approx = bool(dp.get("approximate")) or val_str.lower() == "approximate"
                pts_parts.append(
                    f"{dp.get('label', '?')}"
                    + (f" ({dp['series']})" if dp.get("series") else "")
                    + f": {val_str}"
                    + (" (approximate)" if is_dp_approx else " (exact)")
                )
            pts_str = "; ".join(pts_parts)
            if pts_str:
                lines.append(f"Data Points: {pts_str}")
        if visual.summary_text:
            lines.append(f"Summary: {visual.summary_text}")
        if visual.ocr_text and visual.ocr_text.strip() != (visual.summary_text or "").strip():
            lines.append(f"OCR Text inside figure: {visual.ocr_text}")
        if visual.surrounding_text:
            lines.append(f"Surrounding Context: {visual.surrounding_text}")
        if visual.is_approximate:
            lines.append("Note: One or more values are approximate estimates from visual inspection.")

        content = "\n".join(lines).strip()
        return ChunkRecord(
            chunk_id=uuid.uuid4(),
            document_id=extracted.document_id,
            owner_id=extracted.owner_id,
            parent_chunk_id=None,
            chunk_index=chunk_index,
            chunk_type=chunk_type,
            evidence_type=evidence_type,
            page_start=visual.page_number,
            page_end=visual.page_number,
            heading_path=list(visual.heading_path),
            content=content,
            token_count=count_tokens(content),
            extraction_method=visual.extraction_method,
            extraction_confidence=visual.extraction_confidence,
            is_approximate=visual.is_approximate,
            bbox=visual.bbox,
            metadata={
                "document_name": extracted.original_filename,
                "image_path": visual.image_path,
                "chart_title": visual.chart_title,
                "units": visual.units,
                "legend_items": visual.legend_items,
                "axis_labels": visual.axis_labels,
                "data_points": visual.data_points,
                "caption": visual.caption,
            },
        )
