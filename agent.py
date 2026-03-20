"""
Autonomous research agent using Ollama (Qwen) as the researcher.
Proper agentic loop: propose → apply → train → evaluate → keep/revert.
"""
import subprocess
import json
import re
import os
import sys
import time

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
TAG = os.environ.get("RUN_TAG", "mar19v2")
MAX_EXPERIMENTS = int(os.environ.get("MAX_EXPERIMENTS", "20"))
OLLAMA_URL = "http://localhost:11434/api/chat"

os.chdir(REPO_DIR)

def run(cmd, timeout=700):
    """Run a shell command, return (stdout, stderr, returncode)."""
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout, r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        return "", "TIMEOUT", 1

def ollama_chat(messages):
    """Chat with Ollama, return assistant response text."""
    payload = json.dumps({
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.7, "num_ctx": 16384}
    })
    out, err, code = run(
        f"curl -s -X POST {OLLAMA_URL} -H 'Content-Type: application/json' -d '{payload}'",
        timeout=300
    )
    try:
        data = json.loads(out)
        content = data.get("message", {}).get("content", "")
        # Strip thinking tags if present
        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
        return content
    except:
        return ""

def read_file(path):
    with open(path, 'r') as f:
        return f.read()

def write_file(path, content):
    with open(path, 'w') as f:
        f.write(content)

def git(cmd):
    out, err, code = run(f"git {cmd}")
    return out.strip()

def extract_code(response):
    """Extract Python code from model response."""
    # Try ```python ... ``` first
    matches = re.findall(r'```python\n(.*?)```', response, re.DOTALL)
    if matches:
        return matches[0].strip()
    # Try ``` ... ```
    matches = re.findall(r'```\n(.*?)```', response, re.DOTALL)
    if matches:
        return matches[0].strip()
    # If response looks like raw Python (starts with import/from/#)
    lines = response.strip().split('\n')
    if lines and (lines[0].startswith('import ') or lines[0].startswith('from ') or lines[0].startswith('#')):
        return response.strip()
    return None

def run_training():
    """Run train.py and extract metrics."""
    print("  Training (5 min)...", flush=True)
    out, err, code = run("uv run train.py", timeout=700)
    full = out + err
    
    metrics = {}
    for line in full.split('\n'):
        line = line.strip()
        if line.startswith('val_bpb:'):
            metrics['val_bpb'] = line.split(':')[1].strip()
        elif line.startswith('training_seconds:'):
            metrics['training_seconds'] = line.split(':')[1].strip()
        elif line.startswith('total_seconds:'):
            metrics['total_seconds'] = line.split(':')[1].strip()
        elif line.startswith('peak_vram_mb:'):
            metrics['peak_vram_mb'] = line.split(':')[1].strip()
    
    return metrics, code, full

def log_result(commit, val_bpb, memory_gb, status, description):
    """Append to results.tsv."""
    with open('results.tsv', 'a') as f:
        f.write(f"{commit}\t{val_bpb}\t{memory_gb}\t{status}\t{description}\n")

# === MAIN ===
print(f"=== Autoresearch Agent (Python) ===")
print(f"Model: {MODEL}")
print(f"Tag: {TAG}")
print(f"Max experiments: {MAX_EXPERIMENTS}")
print(f"", flush=True)

# Setup branch
branch = f"autoresearch/{TAG}"
run(f"git checkout main")
run(f"git branch -D {branch} 2>/dev/null")
run(f"git checkout -b {branch}")

# Init results.tsv
write_file("results.tsv", "commit\tval_bpb\tmemory_gb\tstatus\tdescription\n")

# Read context
program = read_file("program.md")
train_py = read_file("train.py")

# Run baseline
print("=== Running baseline ===", flush=True)
metrics, code, full_output = run_training()

if 'val_bpb' not in metrics:
    print(f"Baseline failed! Output:\n{full_output[-500:]}")
    sys.exit(1)

baseline_bpb = float(metrics['val_bpb'])
best_bpb = baseline_bpb
memory_gb = round(float(metrics.get('peak_vram_mb', '0')) / 1024, 1)

git("add -A")
commit = git("rev-parse --short HEAD")
git(f'commit -m "baseline: val_bpb={baseline_bpb}"')
commit = git("rev-parse --short HEAD")
log_result(commit, metrics['val_bpb'], memory_gb, "keep", "baseline")

print(f"Baseline: val_bpb={baseline_bpb}", flush=True)
print(f"", flush=True)

# Experiment loop
for exp in range(1, MAX_EXPERIMENTS + 1):
    print(f"=== Experiment {exp}/{MAX_EXPERIMENTS} ===", flush=True)
    
    current_train = read_file("train.py")
    results_tsv = read_file("results.tsv")
    
    # Ask Qwen for a modification
    print(f"  Asking {MODEL}...", flush=True)
    messages = [
        {"role": "system", "content": "You are an ML research agent. You modify train.py to minimize val_bpb. Output ONLY the complete modified train.py inside ```python ... ``` code fences. No explanations outside the code block. Do NOT modify the print statements at the end of the file that output val_bpb and other metrics — those MUST remain exactly as they are. Make ONE focused change per experiment."},
        {"role": "user", "content": f"""Current best val_bpb: {best_bpb}

Results so far:
{results_tsv}

Current train.py:
```python
{current_train}
```

Propose ONE modification to lower val_bpb. Output the COMPLETE modified train.py in ```python``` fences. Keep ALL print/output statements unchanged."""}
    ]
    
    response = ollama_chat(messages)
    new_code = extract_code(response)
    
    if not new_code or len(new_code) < 100:
        print(f"  Bad response (too short or no code). Skipping.", flush=True)
        log_result("-", "0.000000", "0.0", "crash", f"exp{exp}: bad model output")
        continue
    
    # Check that output statements are preserved
    if 'val_bpb:' not in new_code or 'print(' not in new_code:
        print(f"  Code missing output statements. Skipping.", flush=True)
        log_result("-", "0.000000", "0.0", "crash", f"exp{exp}: missing output statements")
        continue
    
    # Save current state
    git("stash")
    
    # Apply new code
    write_file("train.py", new_code)
    git("add train.py")
    
    # Describe what changed (first 200 chars of diff)
    diff_out, _, _ = run("git diff --cached --stat")
    
    # Run training
    metrics, code, full_output = run_training()
    
    if code != 0 or 'val_bpb' not in metrics:
        print(f"  CRASH or no output. Reverting.", flush=True)
        # Check for error
        error_lines = [l for l in full_output.split('\n') if 'Error' in l or 'error' in l]
        error_hint = error_lines[0][:80] if error_lines else "unknown"
        
        run("git checkout -- train.py")
        run("git stash pop 2>/dev/null")
        log_result("-", "0.000000", "0.0", "crash", f"exp{exp}: {error_hint}")
        git(f'add -A && git commit -m "exp{exp}: crash — reverted" --allow-empty')
        continue
    
    new_bpb = float(metrics['val_bpb'])
    new_memory = round(float(metrics.get('peak_vram_mb', '0')) / 1024, 1)
    
    print(f"  Result: val_bpb={new_bpb} (best: {best_bpb})", flush=True)
    
    if new_bpb < best_bpb:
        print(f"  >>> IMPROVEMENT! Keeping. <<<", flush=True)
        git(f'commit -m "exp{exp}: IMPROVED val_bpb={new_bpb} (was {best_bpb})"')
        commit = git("rev-parse --short HEAD")
        log_result(commit, metrics['val_bpb'], new_memory, "keep", f"exp{exp}: improved from {best_bpb}")
        best_bpb = new_bpb
        # Drop stash since we're keeping
        run("git stash drop 2>/dev/null")
    else:
        print(f"  No improvement. Reverting.", flush=True)
        run("git checkout -- train.py")
        run("git stash pop 2>/dev/null")
        git(f'add -A && git commit -m "exp{exp}: val_bpb={new_bpb} (no improvement)" --allow-empty')
        commit = git("rev-parse --short HEAD")
        log_result(commit, metrics['val_bpb'], new_memory, "discard", f"exp{exp}: no improvement ({new_bpb} >= {best_bpb})")

print(f"", flush=True)
print(f"=== Research complete! ===", flush=True)
print(f"Best val_bpb: {best_bpb} (baseline was {baseline_bpb})", flush=True)
print(f"Improvement: {baseline_bpb - best_bpb:.6f}", flush=True)
print(f"", flush=True)
print(f"Results:", flush=True)
print(read_file("results.tsv"), flush=True)

# Push
git(f"add -A")
git(f'commit -m "final results: best val_bpb={best_bpb}" --allow-empty')
run(f"git push -u origin {branch} --force")
print(f"Pushed to {branch}", flush=True)
