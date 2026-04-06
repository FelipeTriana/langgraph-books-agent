from __future__ import annotations

from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

N_EXPANDED_QUERIES = 4
N_CANDIDATES_PER_QUERY = 10
TOP_K_FINAL = 5

# Modelos cargados una sola vez al importar el módulo
_bi_encoder = SentenceTransformer(EMBED_MODEL)
_cross_encoder = CrossEncoder(RERANK_MODEL)


async def expand_queries(question: str, openai_client, model: str) -> list[str]:
    """Nodo 1: expande la pregunta original en N reformulaciones via LLM."""
    try:
        response = await openai_client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": (
                    f"Genera exactamente {N_EXPANDED_QUERIES} reformulaciones diferentes "
                    f"de la siguiente pregunta sobre el libro 'El agua y los sueños' de "
                    f"Gastón Bachelard. Cada reformulación en una línea, sin numeración.\n\n"
                    f"Pregunta: {question}"
                ),
            }],
            temperature=0.7,
        )
        raw = response.choices[0].message.content.strip()
        expansions = [line.strip() for line in raw.splitlines() if line.strip()]
        return [question] + expansions[:N_EXPANDED_QUERIES]
    except Exception as e:
        print(f"[Retriever] Error en query expansion: {e}. Usando solo la query original.")
        return [question]


def retrieve_candidates(queries: list[str], collection) -> list[dict]:
    """Nodo 2: busca candidatos en ChromaDB usando el bi-encoder."""
    query_embeddings = _bi_encoder.encode(queries).tolist()
    seen_ids: set[str] = set()
    candidates: list[dict] = []

    results = collection.query(
        query_embeddings=query_embeddings,
        n_results=N_CANDIDATES_PER_QUERY,
        include=["documents", "metadatas"],
    )

    for doc_list, id_list, meta_list in zip(
        results["documents"], results["ids"], results["metadatas"]
    ):
        for doc, doc_id, meta in zip(doc_list, id_list, meta_list):
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                candidates.append({
                    "text": doc,
                    "pages": meta.get("pages", "[]"),
                    "chapter": meta.get("chapter", "Desconocido"),
                })

    return candidates


def rerank_chunks(question: str, candidates: list[dict]) -> list[dict]:
    """Nodo 3: re-rankea los candidatos con el cross-encoder y devuelve el top K."""
    pairs = [[question, c["text"]] for c in candidates]
    scores = _cross_encoder.predict(pairs)

    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)

    return [
        {
            "text": candidate["text"],
            "score": float(score),
            "pages": candidate["pages"],
            "chapter": candidate["chapter"],
        }
        for score, candidate in ranked[:TOP_K_FINAL]
    ]
