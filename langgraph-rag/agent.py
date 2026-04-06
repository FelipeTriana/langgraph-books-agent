import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from rag.graph import build_rag_graph
from rag.indexer import build_index

# ──────────────────────────────────────────────
# Configuración inicial
# ──────────────────────────────────────────────
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

client = AsyncOpenAI(
    base_url=os.environ["OLLAMA_BASE_URL"],
    api_key=os.environ["OLLAMA_API_KEY"],
)

MODEL = os.environ["OLLAMA_MODEL"]

# Ruta al PDF compartido con el proyecto raíz
PDF_PATH = Path(__file__).parent.parent / "docs" / "Bachelard_Gaston_El_agua_y_los_suenos.pdf"


async def main() -> None:
    # Construir el índice vectorial (se omite si ya existe)
    collection = build_index(PDF_PATH)

    # Compilar el grafo LangGraph con las dependencias inyectadas
    graph = build_rag_graph(collection, client, MODEL)

    print("\n" + "═" * 60)
    print("  Agente RAG (LangGraph) — El agua y los sueños · Gastón Bachelard")
    print("  Escribe tu pregunta o 'salir' para terminar.")
    print("═" * 60 + "\n")

    while True:
        try:
            question = input("Tu pregunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break

        if not question:
            continue
        if question.lower() in {"salir", "exit", "quit"}:
            print("Hasta luego.")
            break

        print("\nProcesando...\n")

        # Invocar el grafo con el estado inicial
        result = await graph.ainvoke({"question": question})

        print(f"Respuesta:\n{result['answer']}\n")
        print("─" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
