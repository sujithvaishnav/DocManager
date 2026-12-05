"""Streamlit UI for the Document Intelligence & Search System."""

import os
from pathlib import Path
import sys
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import ApiClientError, DocManagerApiClient  # noqa: E402

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

SAMPLE_QUERIES: tuple[tuple[str, str, str], ...] = (
    (
        "NL: Tony Stark & Infinity Stones",
        "Natural-Language Question",
        "Where can I find information about Tony Stark and the Infinity Stones?",
    ),
    (
        "Semantic: Time Behaves Strangely",
        "Natural-Language Question",
        "movies where time behaves strangely",
    ),
    (
        "Keyword: Wakanda Vibranium",
        "Keyword Search",
        "wakanda vibranium",
    ),
    (
        "Keyword: Joker Gotham Chaos",
        "Keyword Search",
        "Joker Gotham chaos",
    ),
    (
        "No Match: Sourdough Recipe",
        "Natural-Language Question",
        "How do I bake sourdough bread?",
    ),
)

RETRIEVAL_MODE_LABELS: dict[str, str] = {
    "Hybrid (BM25 + Semantic)": "hybrid",
    "Keyword Only (BM25)": "keyword",
    "Semantic Only (Embeddings)": "semantic",
}


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "search_mode": "Natural-Language Question",
        "retrieval_mode": "hybrid",
        "query_input": "",
        "search_response": None,
        "selected_doc_id": None,
        "selected_doc": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _execute_search(
    client: DocManagerApiClient,
    query: str,
    query_mode: str,
    retrieval_mode: str,
    limit: int,
) -> None:
    try:
        if query_mode == "Natural-Language Question":
            response = client.query_natural_language(
                query,
                mode=retrieval_mode,
                limit=limit,
            )
        else:
            response = client.search_keywords(
                query,
                mode=retrieval_mode,
                limit=limit,
            )
        st.session_state["search_response"] = response
        st.session_state["selected_doc_id"] = None
        st.session_state["selected_doc"] = None
    except ApiClientError as exc:
        st.session_state["search_response"] = None
        st.error(f"**{exc.code}**: {exc.message}")


def _render_sidebar(api_url: str) -> str:
    with st.sidebar:
        st.header("Connection")
        updated_url = st.text_input("FastAPI Base URL", value=api_url).strip() or DEFAULT_API_URL
        client = DocManagerApiClient(base_url=updated_url)
        try:
            health = client.check_health()
            st.success(f"API: {health.get('status', 'ok')} | DB: {health.get('database', 'ok')}")
        except ApiClientError as exc:
            st.error(f"API Unavailable ({exc.code})")

        st.divider()
        st.header("Quick Sample Queries")
        for label, mode, sample_q in SAMPLE_QUERIES:
            if st.button(label, use_container_width=True):
                st.session_state["search_mode"] = mode
                st.session_state["query_input"] = sample_q
                _execute_search(
                    client,
                    sample_q,
                    mode,
                    st.session_state["retrieval_mode"],
                    limit=10,
                )
                st.rerun()

    return updated_url


def _render_document_viewer(client: DocManagerApiClient) -> None:
    selected_id = st.session_state.get("selected_doc_id")
    if selected_id is None:
        return

    doc = st.session_state.get("selected_doc")
    if doc is None or doc.get("id") != selected_id:
        try:
            doc = client.get_document(int(selected_id))
            st.session_state["selected_doc"] = doc
        except ApiClientError as exc:
            st.error(f"Failed to load document #{selected_id}: {exc}")
            return

    st.divider()
    header_col, close_col = st.columns([5, 1])
    with header_col:
        st.subheader(f"Document #{doc['id']}: {doc['name']}")
    with close_col:
        if st.button("Close Viewer", use_container_width=True):
            st.session_state["selected_doc_id"] = None
            st.session_state["selected_doc"] = None
            st.rerun()

    st.caption(
        f"Category: **{doc['category']}** | "
        f"Created: `{doc['created_at']}` | Updated: `{doc['updated_at']}`"
    )
    st.markdown(f"**Description:** {doc['description']}")
    st.markdown("**Full Content:**")
    st.write(doc["content"])


def _render_search_tab(client: DocManagerApiClient) -> None:
    st.subheader("Search Documents")

    with st.form("search_form", clear_on_submit=False):
        q_col, r_col = st.columns(2)
        with q_col:
            mode = st.radio(
                "Query Mode",
                options=("Natural-Language Question", "Keyword Search"),
                index=0 if st.session_state["search_mode"] == "Natural-Language Question" else 1,
                horizontal=True,
            )
        with r_col:
            mode_labels = list(RETRIEVAL_MODE_LABELS.keys())
            current_label = next(
                (lbl for lbl, val in RETRIEVAL_MODE_LABELS.items() if val == st.session_state["retrieval_mode"]),
                mode_labels[0],
            )
            retrieval_label = st.radio(
                "Retrieval Engine",
                options=mode_labels,
                index=mode_labels.index(current_label),
                horizontal=True,
            )
            retrieval_mode = RETRIEVAL_MODE_LABELS[retrieval_label]

        col_query, col_limit = st.columns([4, 1])
        with col_query:
            query_text = st.text_input(
                "Enter keywords or ask a natural-language question",
                value=st.session_state["query_input"],
                placeholder="e.g., Where can I find information about Tony Stark and the Infinity Stones?",
            )
        with col_limit:
            limit = st.number_input("Max Results", min_value=1, max_value=50, value=10, step=1)

        submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

    if submitted:
        st.session_state["search_mode"] = mode
        st.session_state["retrieval_mode"] = retrieval_mode
        st.session_state["query_input"] = query_text
        _execute_search(client, query_text, mode, retrieval_mode, int(limit))

    response = st.session_state.get("search_response")
    if response is not None:
        interpreted = response.get("interpreted_terms", [])
        st.info(
            f"{response.get('message', '')}  "
            f"(Engine: `{response.get('search_mode', 'hybrid')}` | "
            f"Query Type: `{response.get('query_type')}` | "
            f"Interpreted terms: `{', '.join(interpreted) if interpreted else 'none'}`)"
        )

        results = response.get("results", [])
        for rank, item in enumerate(results, start=1):
            with st.container(border=True):
                title_col, score_col, btn_col = st.columns([4, 1.5, 1.3])
                with title_col:
                    st.markdown(f"**#{rank}. {item['name']}**")
                    st.caption(
                        f"Category: {item['category']} | "
                        f"BM25: `{item.get('bm25_score', 0.0):.2f}` | "
                        f"Semantic: `{item.get('semantic_score', 0.0):.2f}`"
                    )
                with score_col:
                    st.metric("Relevance", f"{item['score']:.2%}")
                with btn_col:
                    if st.button(
                        "Open Document",
                        key=f"open_doc_{item['id']}",
                        use_container_width=True,
                    ):
                        st.session_state["selected_doc_id"] = item["id"]
                        st.session_state["selected_doc"] = None
                        st.rerun()

                st.write(item["description"])

                expl = item.get("explanation", {})
                with st.expander("Why this document matched"):
                    st.markdown(f"**Summary:** {expl.get('summary', '')}")
                    signals = ", ".join(expl.get("retrieval_signals", []))
                    st.markdown(
                        f"**Signals:** `{signals}`  \n"
                        f"**Query Coverage:** {expl.get('query_coverage', '')}  \n"
                        f"**Matched Terms:** `{', '.join(expl.get('matched_terms', []))}`  \n"
                        f"**Matched Fields:** `{', '.join(expl.get('matched_fields', []))}`"
                    )
                    contribs = expl.get("field_contributions", {})
                    if contribs:
                        st.markdown(
                            "**Per-Field Weighted BM25 Contributions:** "
                            f"name=`{contribs.get('name', 0.0)}`, "
                            f"description=`{contribs.get('description', 0.0)}`, "
                            f"category=`{contribs.get('category', 0.0)}`, "
                            f"content=`{contribs.get('content', 0.0)}` "
                            f"(raw total: `{item.get('raw_score', 0.0)}`)"
                        )
                    snippet = expl.get("snippet", "")
                    if snippet:
                        st.caption(f"Snippet: {snippet}")

    _render_document_viewer(client)


def _render_manage_tab(client: DocManagerApiClient) -> None:
    st.subheader("Manage Documents")

    try:
        listing = client.list_documents()
        all_docs = listing.get("documents", [])
    except ApiClientError as exc:
        st.error(f"Could not load documents: {exc}")
        return

    categories = sorted({doc["category"] for doc in all_docs})
    filter_cat = st.selectbox(
        "Filter by Category",
        options=["All", *categories],
        index=0,
    )
    visible_docs = (
        all_docs
        if filter_cat == "All"
        else [d for d in all_docs if d["category"] == filter_cat]
    )

    st.caption(f"Showing {len(visible_docs)} of {len(all_docs)} documents.")

    if visible_docs:
        doc_options = {
            f"#{d['id']} — {d['name']} ({d['category']})": d for d in visible_docs
        }
        chosen_label = st.selectbox("Select Document to Inspect / Edit / Delete", list(doc_options.keys()))
        chosen = doc_options[chosen_label]

        with st.expander("Edit or Delete Selected Document", expanded=False):
            with st.form(f"edit_doc_{chosen['id']}"):
                new_name = st.text_input("Name", value=chosen["name"])
                new_cat = st.text_input("Category", value=chosen["category"])
                new_desc = st.text_area("Description", value=chosen["description"], height=80)
                new_content = st.text_area("Content", value=chosen["content"], height=160)

                col_save, col_del = st.columns(2)
                save_clicked = col_save.form_submit_button("Save Changes", type="primary", use_container_width=True)
                delete_clicked = col_del.form_submit_button("Delete Document", use_container_width=True)

            if save_clicked:
                updates: dict[str, str | None] = {
                    "name": new_name if new_name != chosen["name"] else None,
                    "category": new_cat if new_cat != chosen["category"] else None,
                    "description": new_desc if new_desc != chosen["description"] else None,
                    "content": new_content if new_content != chosen["content"] else None,
                }
                if not any(v is not None for v in updates.values()):
                    st.info("No fields changed.")
                else:
                    try:
                        client.update_document(chosen["id"], **updates)
                        st.success(f"Updated document #{chosen['id']}.")
                        st.rerun()
                    except ApiClientError as exc:
                        st.error(f"**{exc.code}**: {exc.message}")

            if delete_clicked:
                try:
                    client.delete_document(chosen["id"])
                    if st.session_state.get("selected_doc_id") == chosen["id"]:
                        st.session_state["selected_doc_id"] = None
                        st.session_state["selected_doc"] = None
                    st.success(f"Deleted document #{chosen['id']}.")
                    st.rerun()
                except ApiClientError as exc:
                    st.error(f"**{exc.code}**: {exc.message}")

    st.divider()
    st.markdown("### Add New Document")
    with st.form("create_doc_form", clear_on_submit=True):
        name = st.text_input("Document Name")
        category = st.text_input("Category")
        description = st.text_area("Short Description", height=80)
        content = st.text_area("Full Content", height=160)
        create_submitted = st.form_submit_button("Create Document", type="primary")

    if create_submitted:
        try:
            created = client.create_document(
                name=name,
                category=category,
                description=description,
                content=content,
            )
            st.success(f"Created document #{created['id']}: {created['name']}")
            st.rerun()
        except ApiClientError as exc:
            st.error(f"**{exc.code}**: {exc.message}")


def main() -> None:
    """Entry point for Streamlit UI."""
    st.set_page_config(
        page_title="Document Intelligence & Search System",
        layout="wide",
    )
    _init_session_state()

    st.title("Document Intelligence & Search System")
    st.caption("Explainable hybrid (field-weighted BM25 + semantic embeddings) document retrieval.")

    api_url = _render_sidebar(DEFAULT_API_URL)
    client = DocManagerApiClient(base_url=api_url)

    search_tab, manage_tab = st.tabs(["Search & Document Viewer", "Manage Documents"])
    with search_tab:
        _render_search_tab(client)
    with manage_tab:
        _render_manage_tab(client)


if __name__ == "__main__":
    main()
