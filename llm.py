"""
કિરાણા સાથી - LLM Engine
Local-only inference via llama-cpp-python.
Zero cloud API calls — earns "Off the Grid" badge 🔌

Model: Qwen2.5-7B-Instruct (GGUF) or any ≤32B model
"""

import os
import json
import time
import threading
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# Gujarati system prompt for the kirana assistant
SYSTEM_PROMPT = (
    "તમે ગુજરાતી કિરાણા દુકાનના સ્માર્ટ સહાયક છો. "
    "Rameshbhai ની દુકાન Anand, Gujarat માં છે. "
    "હંમેશા ગુજરાતીમાં જવાબ આપો. "
    "ટૂંકા, સ્પષ્ટ જવાબ આપો. "
    "Numbers અંગ્રેજીમાં લખો (50, 100) પણ બાકી બધું ગુજરાતીમાં. "
    "દુકાનદારની ભાષામાં — formal નહીં, natural."
)

# Default model config
DEFAULT_MODEL_REPO = "bartowski/Qwen2.5-3B-Instruct-GGUF"
DEFAULT_MODEL_FILE = "Qwen2.5-3B-Instruct-Q4_K_M.gguf"

DATA_DIR = Path(__file__).parent / "data"
TRACES_FILE = DATA_DIR / "traces.jsonl"


class KiranaLLM:
    """
    Local-only LLM wrapper for the kirana shop assistant.
    Thread-safe, with automatic trace logging.
    """

    def __init__(self, model_path=None):
        self.model = None
        self.model_name = "none"
        self._lock = threading.Lock()

        # Resolve model path
        model_path = model_path or os.environ.get("MODEL_PATH")

        if model_path and os.path.exists(model_path):
            self._load_model(model_path)
        elif model_path:
            # MODEL_PATH was set but file doesn't exist — don't auto-download
            logger.warning(f"MODEL_PATH set but not found: {model_path}")
            logger.info("App will run without LLM — data features still work.")
        else:
            # No path set — try auto-download from HF Hub
            self._try_download_model()

    @property
    def is_loaded(self):
        return self.model is not None

    def _try_download_model(self):
        """Download GGUF model from HuggingFace Hub (one-time weight fetch, NOT inference API)."""
        try:
            from huggingface_hub import hf_hub_download

            repo_id = os.environ.get("MODEL_REPO", DEFAULT_MODEL_REPO)
            filename = os.environ.get("MODEL_FILE", DEFAULT_MODEL_FILE)

            logger.info(f"Downloading model: {repo_id}/{filename}")
            model_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
            )
            self._load_model(model_path)
        except Exception as e:
            logger.warning(f"Could not download model: {e}")
            logger.info("App will run without LLM — data features still work.")

    def _load_model(self, model_path: str):
        """Load GGUF model via llama-cpp-python."""
        try:
            from llama_cpp import Llama

            is_hf = "SPACE_ID" in os.environ
            kwargs = {
                "model_path": model_path,
                "n_ctx": 2048,
                "n_gpu_layers": 0 if is_hf else -1,  # -1 enables Apple Silicon Metal GPU locally!
                "verbose": False,
            }
            if is_hf:
                kwargs["n_threads"] = 2  # Optimize for HF Free Tier 2 vCPUs
                
            self.model = Llama(**kwargs)
            self.model_name = os.path.basename(model_path)
            logger.info(f"Model loaded: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load model: {e}")
            self.model = None

    def generate(self, prompt: str, tab: str) -> str:
        """
        Generate a Gujarati response from the local LLM.
        Thread-safe. Logs trace after every call.
        Returns fallback message if model not loaded.
        """
        if self.model is None:
            return "⚠️ મોડેલ હજુ લોડ થયું નથી. કૃપા કરીને થોડીવાર રાહ જુઓ. (Model not loaded yet)"

        start_time = time.time()

        try:
            with self._lock:
                response = self.model.create_chat_completion(
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=256,
                    temperature=0.7,
                    top_p=0.9,
                    stop=["<|im_end|>", "<|endoftext|>"],
                )

            output = response["choices"][0]["message"]["content"].strip()
            latency_ms = int((time.time() - start_time) * 1000)

            # Log trace (non-blocking)
            threading.Thread(
                target=self.log_trace,
                args=(tab, prompt, output, latency_ms),
                daemon=True,
            ).start()

            return output

        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            return "⚠️ જવાબ મળ્યો નથી. ફરી પ્રયાસ કરો. (Error generating response)"

    def generate_with_tools(self, messages: list, tools: list):
        """
        Generate a response using autonomous tool calling (Best Agent badge).
        """
        if self.model is None:
            return {"role": "assistant", "content": "⚠️ મોડેલ હજુ લોડ થયું નથી."}
            
        try:
            with self._lock:
                response = self.model.create_chat_completion(
                    messages=messages,
                    tools=tools,
                    max_tokens=64,
                    temperature=0.1,
                    top_p=0.9,
                )
                return response["choices"][0]["message"]
        except Exception as e:
            logger.error(f"LLM tool generation error: {e}")
            return {"role": "assistant", "content": "⚠️ જવાબ મળ્યો નથી. (Error)"}

    def log_trace(self, tab: str, input_text: str, output_text: str, latency_ms: int):
        """Append trace to local JSONL file. Earns 'Sharing is Caring' badge 📡"""
        try:
            trace = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "tab": tab,
                "input": input_text[:500],  # Truncate for safety
                "gujarati_output": output_text[:500],
                "model": self.model_name,
                "latency_ms": latency_ms,
            }

            TRACES_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(TRACES_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(trace, ensure_ascii=False) + "\n")

        except Exception as e:
            logger.error(f"Trace logging error: {e}")

    def sync_traces_to_hub(self):
        """
        Push traces to HF dataset for 'Sharing is Caring' badge.
        Requires HF_TOKEN environment variable with write access.
        Fails gracefully if no token set.
        """
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            logger.info("No HF_TOKEN set — traces stay local only.")
            return False

        if not TRACES_FILE.exists() or TRACES_FILE.stat().st_size == 0:
            logger.info("No traces to sync.")
            return False

        try:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            dataset_repo = os.environ.get(
                "TRACES_DATASET", "build-small-hackathon/kirana-saathi-traces"
            )

            # Create dataset repo if it doesn't exist
            try:
                api.create_repo(
                    repo_id=dataset_repo,
                    repo_type="dataset",
                    exist_ok=True,
                )
            except Exception:
                pass  # Repo may already exist or we lack permissions

            # Upload traces file
            api.upload_file(
                path_or_fileobj=str(TRACES_FILE),
                path_in_repo="traces.jsonl",
                repo_id=dataset_repo,
                repo_type="dataset",
            )
            logger.info(f"Traces synced to {dataset_repo}")
            return True

        except Exception as e:
            logger.warning(f"Trace sync failed (non-critical): {e}")
            return False

    @property
    def is_loaded(self) -> bool:
        """Check if the LLM model is loaded and ready."""
        return self.model is not None
