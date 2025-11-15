import numpy as np
import sys
import os
import inspect

# Get project root to handle module imports correctly
current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.config import settings
# NOTE: Using 'app.rag.embedding_service' as requested by the user's latest context
from app.rag.embedding_service import get_embedding_service 

def run_embedding_test():
    print("--- Starting Embedding Service Test ---")

    model_path = settings.MODEL_GGUF_PATH

    if not model_path:
        print("Error: MODEL_GGUF_PATH is not configured in .env.")
        return

    print(f"Configured Path: {model_path}")
    
    # --- Detailed Path Diagnostic ---
    path_exists = os.path.exists(model_path)
    is_file = os.path.isfile(model_path)
    is_link = os.path.islink(model_path) # CRITICAL: Check for symbolic link
    is_readable = os.access(model_path, os.R_OK)
    
    # Acceptable path: must exist AND be a regular file OR a symbolic link
    is_acceptable = path_exists and (is_file or is_link) 

    print("-" * 30)
    print(f"Path Exists (os.path.exists): {path_exists}")
    print(f"Is a File (os.path.isfile): {is_file}")
    print(f"Is a Symlink (os.path.islink): {is_link}")
    print(f"Is Readable (os.access(R_OK)): {is_readable}")
    print("-" * 30)

    if not is_acceptable:
        print("Error: The file does not exist at the specified path or it is not a regular file/link.")
        if is_link:
            print(f"Note: Path is a symbolic link. Real target path: {os.path.realpath(model_path)}")
        print("Please verify the path using 'ls -l' in your terminal.")
        return
        
    if not is_readable:
        print("Error: The file exists but the current user lacks read permissions (os.R_OK failed).")
        print("Please check file permissions (chmod/chown) for the GGUF file.")
        return

    if settings.MODEL_EMBEDDING_DIMENSION <= 0:
        print("Error: MODEL_EMBEDDING_DIMENSION is not configured correctly in .env.")
        return
    
    print(f"Expected Dimension (from settings): {settings.MODEL_EMBEDDING_DIMENSION}")

    try:
        service = get_embedding_service(local=True)
        print("Embedding service loaded successfully.")
        
        test_text = "This is a test sentence for the GGUF model."
        print(f"Generating embedding for: '{test_text}'")
        
        embedding = service.embed_query(test_text)
        
        print("\n--- Results ---")
        print(f"Vector Type: {type(embedding)}")
        print(f"Vector Shape: {embedding.shape}")
        print(f"Vector Dimensions (len): {len(embedding)}")
        print(f"First 5 dimensions: {embedding[:5]}")
        
        assert len(embedding) == settings.MODEL_EMBEDDING_DIMENSION
        assert isinstance(embedding, np.ndarray)
        
        print("\n✅ Test successful! Vector dimension matches configuration.")
        
    except Exception as e:
        print(f"\n❌ Test failed!")
        print(f"Error: {e}")

if __name__ == "__main__":
    run_embedding_test()