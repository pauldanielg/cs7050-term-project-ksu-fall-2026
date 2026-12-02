#!/bin/bash
pip install --user --no-index --find-links ~/project/wheels llama-cpp-python
pip install --user duckdb pandas huggingface_hub
python - <<'EOF'
import os
os.environ["HF_HOME"] = "/tmp/hf_cache"
from huggingface_hub import hf_hub_download
hf_hub_download("MaziyarPanahi/sqlcoder-7b-2-GGUF", "sqlcoder-7b-2.Q4_K_M.gguf", local_dir="/tmp/models")
hf_hub_download("bartowski/gemma-2-9b-it-GGUF", "gemma-2-9b-it-Q4_K_M.gguf", local_dir="/tmp/models")
print("models ready")
EOF