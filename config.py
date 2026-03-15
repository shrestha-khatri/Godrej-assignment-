# config.py — all settings in one place
# Edit this file to change models, paths, or chunk sizes

DOCS_DIR    = "./gcpl_docs"   
CHROMA_PATH = "./chroma_db"  

# ChromaDB collection names
COLLECTION_A = "gcpl_nomic"    
COLLECTION_B = "gcpl_mxbai"   

# Ollama models 
EMBED_MODEL_A = "nomic-embed-text"    
EMBED_MODEL_B = "mxbai-embed-large"   
LLM_MODEL     = "llama3.1:8b"         
                                    

# Chunking 
CHUNK_SIZE    = 256   
CHUNK_OVERLAP = 30    

# Retrieval 
TOP_K = 3             

# Ingestion 
BATCH_SIZE = 32       
MIN_PAGE_CHARS = 50   