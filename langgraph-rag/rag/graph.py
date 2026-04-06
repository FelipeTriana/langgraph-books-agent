from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

from .retriever import expand_queries, rerank_chunks, retrieve_candidates


# ──────────────────────────────────────────────
# Estado del grafo: la "memoria de trabajo"
# que viaja de nodo en nodo a lo largo del pipeline.
# ──────────────────────────────────────────────
class RAGState(TypedDict):
    question: str           # pregunta original del usuario
    queries: list[str]      # pregunta + reformulaciones generadas por el LLM
    candidates: list[dict]  # fragmentos recuperados de ChromaDB con metadata
    top_chunks: list[dict]  # fragmentos re-rankeados (texto + score + metadata)
    answer: str             # respuesta final generada por el LLM


# ──────────────────────────────────────────────
# Fábrica del grafo
# Recibe las dependencias externas (colección, cliente LLM, modelo)
# y las captura en closures para cada nodo.
# ──────────────────────────────────────────────
def build_rag_graph(collection: Any, openai_client: Any, model: str):
    """
    Construye y compila el grafo RAG con LangGraph.

    Flujo:
        expand_queries → retrieve → rerank → generate → END
    """

    # ── Nodo 1: Query Expansion ──────────────────
    async def node_expand_queries(state: RAGState) -> dict:
        """Genera reformulaciones de la pregunta usando el LLM."""
        queries = await expand_queries(state["question"], openai_client, model)
        return {"queries": queries}

    # ── Nodo 2: Retrieval ────────────────────────
    async def node_retrieve(state: RAGState) -> dict:
        """Busca los fragmentos candidatos en ChromaDB con el bi-encoder."""
        candidates = retrieve_candidates(state["queries"], collection)
        return {"candidates": candidates}

    # ── Nodo 3: Re-ranking ───────────────────────
    async def node_rerank(state: RAGState) -> dict:
        """Re-rankea los candidatos con el cross-encoder y selecciona el top-K."""
        top_chunks = rerank_chunks(state["question"], state["candidates"])
        return {"top_chunks": top_chunks}

    # ── Nodo 4: Answer Generation ────────────────
    async def node_generate(state: RAGState) -> dict:
        """Construye el prompt con el contexto y genera la respuesta final."""
        context_blocks = "\n\n---\n\n".join(
            f"[Capítulo: {chunk.get('chapter', 'Desconocido')} | "
            f"Páginas: {chunk.get('pages', '?')}]\n{chunk['text']}"
            for chunk in state["top_chunks"]
        )

        prompt = (
            f"Pregunta: {state['question']}\n\n"
            f"Contexto extraído del libro:\n\n{context_blocks}"
        )

        response = await openai_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente experto en el libro 'El agua y los sueños' "
                        "de Gastón Bachelard. "
                        "Responde ÚNICAMENTE basándote en los fragmentos del libro que "
                        "se te proporcionan como contexto. "
                        "Si el contexto no contiene información suficiente para responder, "
                        "dilo claramente. "
                        "Cita o parafrasea el libro cuando sea pertinente. "
                        "Cuando cites información, menciona el capítulo y las páginas "
                        "del libro de donde proviene. "
                        "Responde siempre en español con un lenguaje claro y reflexivo."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )

        answer = response.choices[0].message.content.strip()
        return {"answer": answer}

    # ── Ensamblado del grafo ─────────────────────
    workflow = StateGraph(RAGState)

    workflow.add_node("expand_queries", node_expand_queries)
    workflow.add_node("retrieve", node_retrieve)
    workflow.add_node("rerank", node_rerank)
    workflow.add_node("generate", node_generate)

    workflow.set_entry_point("expand_queries")
    workflow.add_edge("expand_queries", "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()
