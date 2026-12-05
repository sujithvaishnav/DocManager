"""HTTP client used by the Streamlit UI to communicate with FastAPI."""

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True, slots=True)
class ApiClientError(Exception):
    """Structured error raised when an API request fails or returns an error."""

    status_code: int
    code: str
    message: str
    details: dict[str, Any]

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class DocManagerApiClient:
    """Thin HTTP client wrapping the Document Intelligence & Search API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport
        self._http_client = http_client

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            if self._http_client is not None:
                response = self._http_client.request(
                    method=method,
                    url=path,
                    params=params,
                    json=json_body,
                )
            else:
                with httpx.Client(
                    base_url=self.base_url,
                    timeout=self.timeout,
                    transport=self._transport,
                ) as client:
                    response = client.request(
                        method=method,
                        url=path,
                        params=params,
                        json=json_body,
                    )
        except httpx.RequestError as exc:
            raise ApiClientError(
                status_code=0,
                code="CONNECTION_ERROR",
                message=f"Could not reach backend API at {self.base_url}: {exc}",
                details={},
            ) from exc

        try:
            payload = response.json()
        except ValueError:
            payload = {}

        if response.status_code >= 400:
            err = payload.get("error", {}) if isinstance(payload, dict) else {}
            raise ApiClientError(
                status_code=response.status_code,
                code=str(err.get("code", f"HTTP_{response.status_code}")),
                message=str(
                    err.get("message", response.text or "Request failed.")
                ),
                details=err.get("details", {}) if isinstance(err, dict) else {},
            )

        return payload if isinstance(payload, dict) else {}

    def check_health(self) -> dict[str, Any]:
        """Call GET /health."""
        return self._request("GET", "/health")

    def search_keywords(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        limit: int = 10,
    ) -> dict[str, Any]:
        """Call GET /documents/search."""
        return self._request(
            "GET",
            "/documents/search",
            params={"q": query, "mode": mode, "limit": limit},
        )

    def query_natural_language(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        limit: int = 10,
    ) -> dict[str, Any]:
        """Call POST /documents/query."""
        return self._request(
            "POST",
            "/documents/query",
            json_body={"query": query, "mode": mode, "limit": limit},
        )

    def list_documents(self, *, category: str | None = None) -> dict[str, Any]:
        """Call GET /documents."""
        params = {"category": category} if category else None
        return self._request("GET", "/documents", params=params)

    def get_document(self, doc_id: int) -> dict[str, Any]:
        """Call GET /documents/{doc_id}."""
        return self._request("GET", f"/documents/{doc_id}")

    def create_document(
        self,
        *,
        name: str,
        category: str,
        description: str,
        content: str,
    ) -> dict[str, Any]:
        """Call POST /documents."""
        return self._request(
            "POST",
            "/documents",
            json_body={
                "name": name,
                "category": category,
                "description": description,
                "content": content,
            },
        )

    def update_document(
        self,
        doc_id: int,
        *,
        name: str | None = None,
        category: str | None = None,
        description: str | None = None,
        content: str | None = None,
    ) -> dict[str, Any]:
        """Call PATCH /documents/{doc_id} with only provided fields."""
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if category is not None:
            body["category"] = category
        if description is not None:
            body["description"] = description
        if content is not None:
            body["content"] = content
        return self._request("PATCH", f"/documents/{doc_id}", json_body=body)

    def delete_document(self, doc_id: int) -> dict[str, Any]:
        """Call DELETE /documents/{doc_id}."""
        return self._request("DELETE", f"/documents/{doc_id}")
