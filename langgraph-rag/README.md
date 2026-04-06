# Agente RAG con LangGraph

Agente RAG reimplementado en **LangGraph** como motor de orquestación. El flujo de procesamiento está modelado como un **grafo de estados tipado**.

---

## Estructura de archivos

```
langgraph-rag/
├── agent.py           # Punto de entrada — loop de preguntas interactivo
├── pyproject.toml     # Dependencias del proyecto (Poetry)
├── README.md          # Este archivo
└── rag/
    ├── __init__.py
    ├── graph.py       # Definición del StateGraph de LangGraph  ← NUEVO
    ├── indexer.py     # Procesamiento del PDF e indexación en ChromaDB
    └── retriever.py   # Funciones de los nodos: expand, retrieve, rerank
```

---

## Arquitectura del grafo

El pipeline RAG está modelado como un `StateGraph` de LangGraph con cuatro nodos secuenciales. El **estado** (`RAGState`) es el objeto que viaja de nodo en nodo y se va completando en cada paso.

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAGState (TypedDict)                    │
│  question · queries · candidates · top_chunks · answer          │
└─────────────────────────────────────────────────────────────────┘

         START
           │
           ▼
  ┌─────────────────┐
  │ expand_queries  │  LLM genera 4 reformulaciones de la pregunta
  └────────┬────────┘
           │  state["queries"] = [pregunta_original + 4 expansiones]
           ▼
  ┌─────────────────┐
  │    retrieve     │  Bi-encoder + ChromaDB (10 resultados × query)
  └────────┬────────┘
           │  state["candidates"] = fragmentos únicos deduplicados
           ▼
  ┌─────────────────┐
  │     rerank      │  Cross-encoder ordena y selecciona el top-5
  └────────┬────────┘
           │  state["top_chunks"] = [{text, score}, ...]
           ▼
  ┌─────────────────┐
  │    generate     │  LLM genera la respuesta final con el contexto
  └────────┬────────┘
           │  state["answer"] = respuesta en español
           ▼
          END
```

### Constantes del pipeline

| Parámetro               | Valor                              |
|-------------------------|------------------------------------|
| `CHUNK_SIZE`            | 400 palabras                       |
| `CHUNK_OVERLAP`         | 50 palabras                        |
| `N_EXPANDED_QUERIES`    | 4 reformulaciones                  |
| `N_CANDIDATES_PER_QUERY`| 10 fragmentos por query            |
| `TOP_K_FINAL`           | 5 fragmentos tras el re-ranking    |
| Embedding model         | `all-MiniLM-L6-v2`                 |
| Re-ranking model        | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| ChromaDB distance       | cosine                             |

---

## Diferencias respecto al proyecto original (OpenAI Agents SDK)

| Aspecto                  | OpenAI Agents SDK                          | LangGraph                                       |
|--------------------------|--------------------------------------------|-------------------------------------------------|
| Orquestación             | Llamadas a funciones secuenciales          | `StateGraph` con nodos y aristas explícitas     |
| Estado del pipeline      | Variables locales en `answer_question()`   | `RAGState` (TypedDict) tipado y observable      |
| LLM para respuesta       | `Runner.run(agent, input=prompt)`          | `openai_client.chat.completions.create()`       |
| Instrucciones del agente | `Agent(instructions=...)`                  | `system` message en el nodo `generate`          |
| Tracing                  | OpenAI Agents tracing (desactivado)        | LangGraph nativo (puede conectarse a LangSmith) |
| Extensibilidad           | Herramientas del SDK                       | Nodos y ramas condicionales del grafo           |

---

## Requisitos previos

1. **Ollama** corriendo localmente con el modelo configurado en `.env`.
2. El archivo `.env` en la **raíz del proyecto** con las variables:

```env
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_API_KEY=ollama
OLLAMA_MODEL=<nombre-del-modelo>
```

3. El PDF del libro en `docs/Bachelard_Gaston_El_agua_y_los_suenos.pdf` (raíz del proyecto padre).

---

## Instalación y ejecución

### Paso 1 — Entrar a la carpeta del proyecto LangGraph

```bash
cd langgraph-rag
```

### Paso 2 — Instalar las dependencias con Poetry

```bash
poetry install
```

> Si Poetry no está instalado: `pip install poetry`

### Paso 3 — Activar el entorno virtual

```bash
poetry shell
```

### Paso 4 — Ejecutar el agente

```bash
python agent.py
```

Al iniciar, el agente verifica si el índice ChromaDB ya existe. Si no existe, lo construye procesando el PDF (esto toma algunos minutos la primera vez). Las siguientes ejecuciones cargan el índice directamente.

---

## Ejemplo de sesión

```
════════════════════════════════════════════════════════════
  Agente RAG (LangGraph) — El agua y los sueños · Gastón Bachelard
  Escribe tu pregunta o 'salir' para terminar.
════════════════════════════════════════════════════════════

Tu pregunta: ¿Qué relación establece Bachelard entre el agua y los sueños?

Procesando...

Respuesta:
Bachelard establece que el agua es el elemento de la imaginación más natural...
────────────────────────────────────────────────────────────

Tu pregunta: salir
Hasta luego.
```

---

## Cómo funciona `build_rag_graph`

La función `build_rag_graph(collection, openai_client, model)` en `rag/graph.py`:

1. Define `RAGState` como un `TypedDict` — el esquema del estado que viaja por el grafo.
2. Declara cuatro funciones `async` (los nodos), cada una recibe el estado completo y devuelve un `dict` con solo los campos que actualiza.
3. Ensambla el grafo:
   ```python
   workflow = StateGraph(RAGState)
   workflow.add_node("expand_queries", node_expand_queries)
   workflow.add_node("retrieve",       node_retrieve)
   workflow.add_node("rerank",         node_rerank)
   workflow.add_node("generate",       node_generate)
   workflow.set_entry_point("expand_queries")
   workflow.add_edge("expand_queries", "retrieve")
   workflow.add_edge("retrieve",       "rerank")
   workflow.add_edge("rerank",         "generate")
   workflow.add_edge("generate",       END)
   return workflow.compile()
   ```
4. Devuelve el grafo compilado, que se invoca con `await graph.ainvoke({"question": ...})`.
