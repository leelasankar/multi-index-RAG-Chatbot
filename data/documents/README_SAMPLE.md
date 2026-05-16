# Multi-Indexing RAG Chatbot - Sample FAQ

## What is this system?

This is a Retrieval-Augmented Generation (RAG) chatbot that uses multiple smaller vector indices instead of one large index. This approach significantly improves performance and response times.

## How does it work?

The system works in the following steps:

1. **Document Ingestion**: Documents are loaded from the `data/documents/` folder and split into chunks
2. **Embedding Generation**: Each chunk is converted to a vector embedding using Ollama
3. **Multi-Indexing**: The chunks are distributed across multiple FAISS indices
4. **Async Retrieval**: When a query comes in, all indices are searched concurrently
5. **Reranking & Filtering**: Results are filtered by similarity threshold (0.6) and reranked
6. **LLM Generation**: The top results are used as context for the local LLM (via Ollama)
7. **Response**: The generated response is returned with source citations

## What are the benefits?

- **Faster Response Times**: 3-4 seconds instead of 10+ seconds for first response
- **Improved Accuracy**: Gets top results from multiple smaller indices, increasing coverage
- **Local & Private**: All processing happens locally with no cloud dependency
- **Scalable**: Can handle thousands of documents across multiple indices

## Technical Stack

- **Vector Database**: FAISS (local)
- **LLM**: Ollama (local, supports Llama 2, Mistral, etc.)
- **API**: FastAPI
- **Orchestration**: LangChain
- **Embeddings**: Ollama embeddings

## Getting Started

### Prerequisites

1. Install Ollama from https://ollama.ai
2. Pull a model: `ollama pull llama2`
3. Python 3.10+

### Setup

1. Clone this repository
2. Create virtual environment: `python -m venv venv`
3. Activate: `source venv/bin/activate` (Linux/Mac) or `venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Create `.env` from `.env.example` (copy and modify if needed)

### Usage

1. **Add your documents** to `data/documents/` folder (PDF, TXT, or MD files)

2. **Build indices**: 
   ```bash
   python scripts/build_indices.py
   ```

3. **Start Ollama** (in another terminal):
   ```bash
   ollama serve
   ```

4. **Start the API server**:
   ```bash
   python scripts/serve.py
   ```

5. **Chat with the bot**:
   - Visit http://localhost:8000/docs for interactive API documentation
   - Or use curl:
   ```bash
   curl -X POST http://localhost:8000/api/chat \
     -H "Content-Type: application/json" \
     -d '{"query": "Your question here"}'
   ```

## API Endpoints

- `GET /api/health` - Health check
- `POST /api/chat` - Send a query and get response
- `GET /api/stats` - Get pipeline statistics
- `POST /api/rebuild-indices` - Rebuild indices from documents

## Configuration

Edit `.env` file to configure:
- `OLLAMA_API_URL`: Ollama API endpoint (default: http://localhost:11434)
- `OLLAMA_LLM_MODEL`: LLM model name (default: llama2)
- `NUM_INDICES`: Number of indices to create (default: 5)
- `SIMILARITY_THRESHOLD`: Min similarity score (default: 0.6)
- `CHUNK_SIZE`: Document chunk size (default: 512)

## Performance Notes

- First query takes ~3-5 seconds (model loading + embeddings + LLM inference)
- Subsequent queries are faster (~2-3 seconds)
- Performance depends on:
  - Document size and complexity
  - Number of chunks
  - Local hardware specs
  - Ollama model size

## Troubleshooting

**Ollama not connecting**:
- Ensure Ollama is running: `ollama serve`
- Check API URL in .env

**No indices found**:
- Add documents to `data/documents/`
- Run `python scripts/build_indices.py`

**Slow response**:
- Reduce `CHUNK_SIZE` to improve search speed
- Use a smaller Ollama model (e.g., `mistral` instead of `llama2`)

## Architecture Diagram

```
User Query
    ↓
FastAPI /chat endpoint
    ↓
Embedding Generation (Ollama)
    ↓
Multi-Index Async Retrieval
    ├─→ Index 1 (Top 5)
    ├─→ Index 2 (Top 5)
    ├─→ Index 3 (Top 5)
    ├─→ Index 4 (Top 5)
    └─→ Index 5 (Top 5)
    ↓
Merge & Rerank Results
    ↓
Filter by Threshold (0.6)
    ↓
Build Context
    ↓
LLM Inference (Ollama)
    ↓
Response + Sources
```

## Future Enhancements

- Web UI for easier interaction
- Support for more document formats
- Fine-tuned reranking with ML models
- Streaming responses
- Chat history and context management
- Batch query processing
- Index optimization and compression

## License

MIT

## Support

For issues and questions, please create an issue on GitHub.
