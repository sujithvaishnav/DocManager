"""Relevance explanation and content-snippet builder."""

from dataclasses import dataclass
import re

from app.search.preprocessor import PreprocessedTokens

SEARCHABLE_FIELDS: tuple[str, ...] = ("name", "description", "category", "content")


@dataclass(frozen=True, slots=True)
class RelevanceExplanation:
    """Structured explanation of why a document matched a query."""

    matched_terms: list[str]
    matched_fields: list[str]
    field_contributions: dict[str, float]
    query_coverage: str
    snippet: str
    summary: str


def _format_term_list(terms: list[str]) -> str:
    """Format terms cleanly for human-readable explanation prose."""
    quoted = [f"'{term}'" for term in terms]
    if not quoted:
        return ""
    if len(quoted) == 1:
        return quoted[0]
    if len(quoted) == 2:
        return f"{quoted[0]} and {quoted[1]}"
    return f"{', '.join(quoted[:-1])}, and {quoted[-1]}"


def _format_field_list(fields: list[str]) -> str:
    """Format matched field names cleanly for summary prose."""
    if not fields:
        return ""
    if len(fields) == 1:
        return fields[0]
    if len(fields) == 2:
        return f"{fields[0]} and {fields[1]}"
    return f"{', '.join(fields[:-1])}, and {fields[-1]}"


def extract_snippet(
    content: str,
    target_surface_words: list[str],
    *,
    max_length: int = 180,
) -> str:
    """Extract a readable content excerpt centered around the first matched term."""
    clean_content = " ".join(content.split())
    if len(clean_content) <= max_length:
        return clean_content

    match_pos = -1
    if target_surface_words:
        pattern = re.compile(
            r"\b(" + "|".join(re.escape(w) for w in target_surface_words) + r")\b",
            re.IGNORECASE,
        )
        found = pattern.search(clean_content)
        if found:
            match_pos = found.start()

    if match_pos == -1:
        trimmed = clean_content[:max_length].rsplit(" ", 1)[0]
        return f"{trimmed}..."

    half_window = max_length // 2
    start = max(0, match_pos - half_window)
    end = min(len(clean_content), start + max_length)
    if end - start < max_length:
        start = max(0, end - max_length)

    snippet = clean_content[start:end]
    if start > 0:
        if " " in snippet:
            snippet = snippet.split(" ", 1)[1]
        snippet = f"...{snippet}"
    if end < len(clean_content):
        if " " in snippet:
            snippet = snippet.rsplit(" ", 1)[0]
        snippet = f"{snippet}..."
    return snippet


def build_relevance_explanation(
    *,
    query_tokens: PreprocessedTokens,
    doc_content: str,
    doc_field_stem_sets: dict[str, set[str]],
    doc_content_stem_to_surface: dict[str, list[str]],
    field_contributions: dict[str, float],
) -> RelevanceExplanation:
    """Construct a structured, human-readable explanation for a ranked hit."""
    all_doc_stems: set[str] = set()
    for field_stems in doc_field_stem_sets.values():
        all_doc_stems.update(field_stems)

    matched_terms: list[str] = []
    matched_stems: list[str] = []
    for surface, stem in query_tokens.token_pairs:
        if stem in all_doc_stems:
            matched_terms.append(surface)
            matched_stems.append(stem)

    matched_fields = [
        field for field in SEARCHABLE_FIELDS if field_contributions.get(field, 0.0) > 0.0
    ]
    if not matched_fields and matched_stems:
        matched_set = set(matched_stems)
        matched_fields = [
            field
            for field in SEARCHABLE_FIELDS
            if doc_field_stem_sets.get(field, set()) & matched_set
        ]

    rounded_contributions = {
        field: round(field_contributions.get(field, 0.0), 4)
        for field in SEARCHABLE_FIELDS
    }

    total_terms = len(query_tokens.stems)
    matched_count = len(matched_stems)
    query_coverage = f"{matched_count} of {total_terms} key terms matched"

    snippet_targets: list[str] = []
    for stem in matched_stems:
        snippet_targets.extend(doc_content_stem_to_surface.get(stem, ()))
    snippet = extract_snippet(doc_content, snippet_targets or matched_terms)

    terms_text = _format_term_list(matched_terms)
    fields_text = _format_field_list(matched_fields)
    if terms_text and fields_text:
        summary = f"Matched {terms_text} in {fields_text} ({query_coverage})."
    elif terms_text:
        summary = f"Matched {terms_text} ({query_coverage})."
    else:
        summary = f"Matched query ({query_coverage})."

    return RelevanceExplanation(
        matched_terms=matched_terms,
        matched_fields=matched_fields,
        field_contributions=rounded_contributions,
        query_coverage=query_coverage,
        snippet=snippet,
        summary=summary,
    )
