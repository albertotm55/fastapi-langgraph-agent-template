from typing import List, Protocol
import numpy as np
import os
from llama_cpp import Llama

from app.core.config import settings

class IEmbeddingService(Protocol):
    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        ...
        
    def embed_query(self, text: str) -> np.ndarray:
        ...

class LocalEmbeddingService(IEmbeddingService):
    
    def __init__(self):
        model_path = settings.MODEL_GGUF_PATH
        
        # Resolve the symbolic link path to the real file path 
        # as often found in HuggingFace cache/LFS structures.
        real_model_path = os.path.realpath(model_path)
        
        if not model_path:
            raise ValueError("MODEL_GGUF_PATH is not configured in .env.")
            
        if not os.path.exists(real_model_path):
            raise FileNotFoundError(
                f"GGUF model file not found. Configured path (symlink): {model_path}. "
                f"Resolved real path: {real_model_path}. Please verify the path in your .env."
            )

        self.n_ctx = settings.MODEL_N_CTX
        self.n_gpu_layers = settings.MODEL_N_GPU_LAYERS
        
        # Suppress verbose logging from the C++ backend
        self.llm = Llama(
            model_path=real_model_path,
            embedding=True,
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
            verbose=False # This flag suppresses the verbose C++ logs
        )

    def _get_embedding(self, text: str) -> np.ndarray:
        res = self.llm.create_embedding(text)
        return np.array(res['data'][0]['embedding'], dtype=np.float32)

    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        return [self._get_embedding(text) for text in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._get_embedding(text)

def get_embedding_service(local: bool = True) -> IEmbeddingService:
    if local:
        return LocalEmbeddingService()
    else:
        raise NotImplementedError("OpenAI implementation pending.")