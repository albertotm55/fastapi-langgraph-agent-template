my_rag_project/
├─ ingestion/
│  ├─ __init__.py
│  ├─ models.py          # Modelos de datos de ingestión (por ejemplo, estructura de documentos)
│  ├─ service.py         # Lógica: fetch data, parse, convertir a Document, insertar en DB
│  ├─ routers.py         # API endpoints para ingestión (si los expones)
│  └─ sources/           # Subcarpeta opcional para distintas fuentes
│     ├─ local_source.py
│     ├─ web_scraper.py
│     └─ __init__.py
│
├─ embeddings/
│  ├─ __init__.py
│  ├─ models.py          # Config de embeddings, metadatos o tabla de embeddings
│  ├─ service.py         # Clase EmbeddingService (usa modelo HuggingFace o API)
│  ├─ routers.py         # Endpoints o CLI para generar embeddings
│
├─ retriever/
│  ├─ __init__.py
│  ├─ models.py          # Modelos de consultas y resultados (Query, SearchResult)
│  ├─ service.py         # Clase RetrieverService (acceso DB, reranking, búsqueda vectorial)
│  ├─ routers.py
│
├─ llm/
│  ├─ __init__.py
│  ├─ models.py          # Modelos de prompts, mensajes, etc.
│  ├─ service.py         # Clase LLMService (invoca OpenAI, HF, Ollama, etc.)
│  ├─ routers.py
│
├─ rag_agent/
│  ├─ __init__.py
│  ├─ models.py          # Modelos de entrada/salida del agente
│  ├─ service.py         # Clase RAGAgent que orquesta retriever + llm
│  ├─ routers.py
│
├─ db/
│  ├─ __init__.py
│  ├─ models.py          # Modelos SQLAlchemy para documentos y embeddings
│  ├─ service.py         # Sesión, engine, CRUD
│  ├─ routers.py         # (opcional) endpoints o health checks DB
│
├─ config/
│  ├─ __init__.py
│  ├─ models.py          # Pydantic Settings
│  ├─ service.py         # Carga de configuración (env, etc)
│  ├─ routers.py
│
├─ main.py               # Entry point del proyecto
├─ requirements.txt
├─ pyproject.toml
└─ README.md
