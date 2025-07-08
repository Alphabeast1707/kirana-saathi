"""
Semantic Search via NVIDIA Nemotron 1B Embeddings.
Secures the 'Nemotron Quest' Hackathon Badge 🟩
"""
import os
import json
import logging
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_EMBED_REPO = "mradermacher/llama-nemotron-embed-1b-v2-GGUF"
DEFAULT_EMBED_FILE = "llama-nemotron-embed-1b-v2.Q4_K_M.gguf"

DATA_DIR = Path(__file__).parent / "data"

def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return float(dot_product / (norm_v1 * norm_v2)) if (norm_v1 * norm_v2) > 0 else 0.0

class NemotronEmbedder:
    def __init__(self):
        self.model = None
        self.item_embeddings = {}
        
        # Load model unless explicitly skipped
        if os.environ.get("MODEL_PATH") != "/tmp/skip.gguf":
            self._try_download_model()

    def _try_download_model(self):
        try:
            from huggingface_hub import hf_hub_download
            logger.info("Downloading Nemotron Embeddings model...")
            model_path = hf_hub_download(
                repo_id=DEFAULT_EMBED_REPO,
                filename=DEFAULT_EMBED_FILE,
            )
            from llama_cpp import Llama
            is_hf = "SPACE_ID" in os.environ
            kwargs = {
                "model_path": model_path,
                "embedding": True,
                "n_ctx": 512,
                "n_gpu_layers": 0 if is_hf else -1,
                "verbose": False
            }
            if is_hf:
                kwargs["n_threads"] = 2
                
            self.model = Llama(**kwargs)
            logger.info("Nemotron Embedding model loaded successfully.")
            import threading
            threading.Thread(target=self._precompute_inventory_embeddings, daemon=True).start()
        except Exception as e:
            logger.warning(f"Could not load Nemotron model: {e}")
            self.model = None

    def _precompute_inventory_embeddings(self):
        if not self.model: return
        try:
            with open(DATA_DIR / "inventory.json", "r", encoding="utf-8") as f:
                inv = json.load(f)
            for item in inv["items"]:
                # Embed a rich representation of the item
                text = f"{item['name_gu']} {item['name_en']}"
                emb = self.embed(text)
                if emb is not None:
                    self.item_embeddings[item['name_gu']] = emb
        except Exception as e:
            logger.error(f"Failed to precompute embeddings: {e}")

    def embed(self, text):
        if not self.model:
            return None
        result = self.model.create_embedding(text)
        emb = np.array(result['data'][0]['embedding'])
        # If model returns token-level embeddings (e.g. seq_len x hidden_dim), mean pool them
        if len(emb.shape) > 1:
            emb = np.mean(emb, axis=0)
        return emb

    def search_inventory(self, query: str, top_k=3):
        """Semantic search for inventory items."""
        if not self.model or not self.item_embeddings:
            return []
            
        query_emb = self.embed(query)
        if query_emb is None: return []
        
        scores = []
        for name_gu, item_emb in self.item_embeddings.items():
            sim = cosine_similarity(query_emb, item_emb)
            scores.append((sim, name_gu))
            
        scores.sort(key=lambda x: x[0], reverse=True)
        return [name for sim, name in scores[:top_k] if sim > 0.5]
