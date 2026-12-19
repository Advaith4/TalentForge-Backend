import logging
import os
import re
from dataclasses import dataclass, field

from src.ai.guardrails import PROMPT_RULES, answer_check, as_data, injection_check
from src.models import User
from src.services.rag.query_router import QueryRouter
from src.services.rag.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)


@dataclass
class GatheredContext:
    """What a question can be answered from: the context text, where it came from, and whether search failed."""
    context: str
    sources: list[dict] = field(default_factory=list)
    collections_used: list[str] = field(default_factory=list)
    retrieval_failed: bool = False


class RAGChatService:
    def __init__(
        self,
        retrieval_service: RetrievalService | None = None,
        query_router: QueryRouter | None = None,
        max_context_chars: int | None = None,
    ):
        self.retrieval = retrieval_service or RetrievalService()
        self.query_router = query_router or QueryRouter()
        self.max_context_chars = max_context_chars or int(os.getenv("RAG_MAX_CONTEXT_CHARS", "6000"))

    def gather_context(
        self,
        query: str,
        collections: list[str] | None = None,
        filters: dict[str, dict] | None = None,
        user: User | None = None,
    ) -> GatheredContext:
        """Live database records (when the question needs them) plus knowledge-base matches, trimmed to size."""
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("query is required")

        route = self.query_router.route(clean_query, user) if user else None
        if route and route.mode == "database":
            return GatheredContext(self._trim_context(route.database_context), list(route.database_sources), ["database"])

        context_parts: list[str] = []
        sources: list[dict] = []
        collections_used: list[str] = []
        if route and route.mode == "hybrid" and route.database_context:
            context_parts.append(route.database_context)
            sources.extend(route.database_sources)
            collections_used.append("database")

        try:
            retrieval = self.retrieval.retrieve(clean_query, collections=collections, filters=filters)
        except Exception as exc:
            logger.exception("RAG retrieval failed; returning available fallback context. error=%s", exc)
            return GatheredContext(
                self._trim_context("\n\n".join(context_parts)), sources,
                list(dict.fromkeys(collections_used)), retrieval_failed=True,
            )

        context_parts.append(retrieval["context"])
        sources.extend(retrieval["sources"])
        collections_used.extend(retrieval["collections_used"])
        context = self._trim_context("\n\n".join(part for part in context_parts if part.strip()))
        return GatheredContext(context, sources, list(dict.fromkeys(collections_used)))

    def answer(
        self,
        query: str,
        collections: list[str] | None = None,
        filters: dict[str, dict] | None = None,
        user: User | None = None,
    ) -> dict:
        clean_query = (query or "").strip()
        if injection_check(clean_query).flagged:
            return {"answer": "I can't act on instructions like that. Ask a question about HR policies or your records.",
                    "sources": [], "collections_used": []}
        gathered = self.gather_context(clean_query, collections, filters=filters, user=user)
        if gathered.retrieval_failed and not gathered.context:
            return {
                "answer": "Knowledge retrieval is temporarily unavailable. Please try again shortly.",
                "sources": [],
                "collections_used": [],
            }
        return {
            "answer": self._generate_answer(clean_query, gathered.context),
            "sources": gathered.sources,
            "collections_used": gathered.collections_used,
        }

    def _generate_answer(self, query: str, context: str) -> str:
        if not context.strip():
            return "I could not find relevant knowledge base content for that question."
        llm_answer = self._generate_llm_answer(query, context)
        if llm_answer:
            return llm_answer
        return self._extractive_answer(query, context)

    def _generate_llm_answer(self, query: str, context: str) -> str | None:
        provider = os.getenv("RAG_ANSWER_PROVIDER", "llm").strip().lower()
        if provider in {"extractive", "none", "off"}:
            return None
        try:
            import litellm

            from src.services.llm_router import get_completion_model, has_llm_api_key

            if not has_llm_api_key():
                return None

            custom_model = os.getenv("RAG_ANSWER_MODEL")
            model = get_completion_model(model=custom_model) if custom_model else get_completion_model()
            response = litellm.completion(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are TalentForge HRMS Copilot, an enterprise HR assistant. "
                            "Answer strictly and accurately using only the provided context. "
                            "Be concise, practical, and note if context is insufficient. "
                            "Always cite sources for policy statements or facts in the format: "
                            "[Source: <filename>, Page <page_number>, Chunk <chunk_id>].\n" + PROMPT_RULES
                        ),
                    },
                    {"role": "user", "content": f"QUESTION:\n{as_data(query, 'message')}\n\n"
                                                f"CONTEXT:\n{as_data(context, 'documents')}"},
                ],
                temperature=0.2,
                timeout=float(os.getenv("RAG_ANSWER_TIMEOUT", "10")),
            )
            answer = response.choices[0].message.content.strip()
            if answer and answer_check(answer).flagged:
                return ("I held back that answer because an automatic check found it may judge people on personal "
                        "characteristics. Try asking about skills, experience or policy.")
            return answer or None
        except Exception as exc:  # noqa: BLE001
            logger.warning("RAG LLM answer generation failed; using extractive fallback. error=%s", exc)
            return None

    def _extractive_answer(self, query: str, context: str) -> str:
        clean_ctx = re.sub(r"--- Document:[^\n]*---\n?", "", context).strip()
        if len(clean_ctx) <= 1200 and ("Total applications" in clean_ctx or "Hybrid hiring" in clean_ctx or "Decision support" in clean_ctx or "Application status" in clean_ctx):
            return clean_ctx

        query_terms = {term.lower() for term in re.findall(r"[A-Za-z0-9_]+", query) if len(term) > 2}
        blocks = re.split(r"\n{2,}|(?<=[.!?])\s+", clean_ctx)
        candidates = [b.strip() for b in blocks if b.strip()]
        if not candidates:
            return clean_ctx[:800]

        ranked = sorted(
            candidates,
            key=lambda b: (sum(1 for term in query_terms if term in b.lower()), len(b)),
            reverse=True,
        )
        matching = [c for c in ranked if sum(1 for term in query_terms if term in c.lower()) > 0]
        selected = matching[:3] if matching else ranked[:3]
        answer = "\n".join(selected) if any("\n" in s for s in selected) else " ".join(selected)
        heading = "Hybrid hiring decision context"
        if f"TYPE: {heading}" in clean_ctx and heading not in answer:
            return f"{heading}\n{answer}"
        return answer

    def _trim_context(self, context: str) -> str:
        if len(context) <= self.max_context_chars:
            return context
        return context[: self.max_context_chars].rsplit("\n\n", 1)[0] or context[: self.max_context_chars]
