# Quick Start Guide

## 🚀 Get Running in 5 Minutes

### Step 1: Install Ollama
Download and install Ollama from https://ollama.ai

### Step 2: Pull a Model
```bash
ollama pull llama2
```

### Step 3: Install Python Dependencies
```bash
# Navigate to project directory
cd "multi-indexing rag chatbot"

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 4: Add Sample Documents
Place your PDF, TXT, or MD files in `data/documents/` folder

Or use the included sample:
- Already included: `data/documents/README_SAMPLE.md`

### Step 5: Build Indices
```bash
python scripts/build_indices.py
```

Expected output:
```
INFO - Found 1 document(s)
INFO - Building 5 indices...
INFO - Loaded 1 document(s)
INFO - Successfully generated X embeddings
...
INFO - Index building complete!
```

### Step 6: Start Ollama (in another terminal)
```bash
ollama serve
```

You should see: "listening on 127.0.0.1:11434"

### Step 7: Start API Server
```bash
python scripts/serve.py
```

You should see: "Uvicorn running on http://0.0.0.0:8000"

### Step 8: Test the Chatbot

**Option A: Interactive API Docs**
- Open browser: http://localhost:8000/docs
- Click "Try it out" on the `/api/chat` endpoint
- Enter a query like: "What is this system about?"

**Option B: Command Line**
```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is this system?",
    "top_k": 5,
    "similarity_threshold": 0.6
  }'
```

**Option C: Python Script**
```python
import requests

response = requests.post(
    "http://localhost:8000/api/chat",
    json={
        "query": "What is this system?",
        "top_k": 5,
        "similarity_threshold": 0.6
    }
)

print(response.json()["response"])
```

## 🔗 API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/health` | GET | Check system status |
| `/api/chat` | POST | Send query, get response |
| `/api/stats` | GET | View pipeline statistics |
| `/api/rebuild-indices` | POST | Rebuild from documents |

## 🔄 Typical Workflow

1. **Add documents** to `data/documents/`
2. **Build indices**: `python scripts/build_indices.py`
3. **Start services**: Ollama + API server
4. **Query the bot**: Use API or docs interface
5. **Monitor**: Check `/api/stats` for performance

## ⚙️ Common Configuration

Edit `.env` file to customize:

```env
# Use a different LLM model
OLLAMA_LLM_MODEL=mistral

# Adjust retrieval sensitivity
SIMILARITY_THRESHOLD=0.7  # More strict
SIMILARITY_THRESHOLD=0.5  # More lenient

# Get more/fewer results per index
TOP_K_PER_INDEX=10

# Change number of indices
NUM_INDICES=3
```

## 🐛 Common Issues

**Q: "Connection refused" error**
- A: Make sure Ollama is running: `ollama serve`

**Q: "No indices found" error**
- A: Build indices: `python scripts/build_indices.py`

**Q: Slow responses
- A: Use a smaller model: `ollama pull mistral`
- Or reduce CHUNK_SIZE in .env

**Q: Out of memory**
- A: Use smaller model or reduce NUM_INDICES

## 📚 Next Steps

1. **Add your documents** to `data/documents/`
2. **Rebuild indices** with new documents
3. **Explore API** at http://localhost:8000/docs
4. **Read full README** for advanced features
5. **Customize prompts** in `src/retrieval/context_processor.py`

## 💡 Tips

- First query takes ~10s (model loading), subsequent ~3s
- Add more documents for better coverage
- Use `/api/rebuild-indices` to update without restart
- Check `/api/health` to verify all components ready

## 🎯 System Architecture (Quick Reference)

```
Your Query
    ↓
FastAPI Server (Port 8000)
    ↓
Async Query to 5 FAISS Indices
    ↓
Rerank & Filter Results (>60% match)
    ↓
Local Ollama LLM (llama2 or your choice)
    ↓
Response + Source Citations
```

---

**Ready to go! Start with Step 1 above.** 🎉

For detailed documentation, see `README.md`
