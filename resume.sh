#!/bin/bash
# resume.sh - bring a fresh CPU server back to a working state. Safe to re-run.
cd ~/project || { echo "~/project not found"; exit 1; }

echo "== Hardware =="
nproc
cat /sys/fs/cgroup/cpu.max 2>/dev/null
if command -v nvidia-smi >/dev/null 2>&1; then echo "GPU server (nvidia-smi found)"; else echo "CPU server (no GPU)"; fi

echo; echo "== llama-cpp (installs the CPU build only if the import fails) =="
if python -c "import llama_cpp" 2>/dev/null; then
  echo "llama_cpp: ok"
else
  echo "llama_cpp import failed - installing the CPU wheel"
  pip uninstall -y llama-cpp-python >/dev/null 2>&1
  pip install --user --no-index --no-deps --find-links ~/project/wheels_cpu llama-cpp-python
  python -c "import llama_cpp; print('llama_cpp: ok')"
fi

echo; echo "== Other packages =="
python -c "import pandas, numpy, duckdb; print('pandas', pandas.__version__, '| numpy', numpy.__version__, '| duckdb', duckdb.__version__)"

echo; echo "== Models in /tmp/models (downloads only what is missing) =="
mkdir -p /tmp/models
python - <<'EOF'
import os
os.environ["HF_HOME"] = "/tmp/hf_cache"
from huggingface_hub import hf_hub_download
for repo, f in [("MaziyarPanahi/sqlcoder-7b-2-GGUF", "sqlcoder-7b-2.Q4_K_M.gguf"),
                ("bartowski/gemma-2-9b-it-GGUF", "gemma-2-9b-it-Q4_K_M.gguf")]:
    if os.path.exists(f"/tmp/models/{f}"):
        print("have", f)
    else:
        print("downloading", f)
        hf_hub_download(repo, f, local_dir="/tmp/models")
EOF
ls -lh /tmp/models

echo; echo "== Project code =="
for f in pipeline.py evaluate.py anomalies.py gold.py gold_heldout.py; do
  if [ -f "$f" ] && python -m py_compile "$f" 2>/dev/null; then echo "$f ok"; else echo "$f MISSING or has a syntax error"; fi
done
grep -n "^USE_GPU\|^N_THREADS" pipeline.py
[ -f finance.duckdb ] && echo "database: $(du -h finance.duckdb | cut -f1)" || echo "database: MISSING (run python build_db.py)"
ps aux | grep -q "[r]un_generation" && echo "WARNING: an evaluation run is already going" || echo "no background runs"

echo; echo "== Where you left off =="
for f in results/eval_v1gpu.jsonl results/eval_v2cpu.jsonl results/eval_v1h_cpu.jsonl results/eval_v2h_cpu.jsonl \
         results/comparison.csv results/pipeline_v2_frozen.py results/anomalies.csv; do
  [ -f "$f" ] && echo "done     $f" || echo "MISSING  $f"
done
echo; git log --oneline 2>/dev/null | head -3
git status --short 2>/dev/null | head -8
echo; echo "Ready."
