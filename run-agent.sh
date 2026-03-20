#!/bin/bash
set -e

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_DIR"

MODEL="qwen3:8b"
TAG="mar19"
BRANCH="autoresearch/$TAG"

echo "=== Autoresearch Agent ==="
echo "Model: $MODEL"
echo "Tag: $TAG"
echo "Branch: $BRANCH"
echo ""

# Create branch
git checkout -b "$BRANCH" 2>/dev/null || git checkout "$BRANCH"

# Read context files
PROGRAM=$(cat program.md)
README=$(cat README.md)
TRAIN=$(cat train.py)

# Setup: create results.tsv
echo -e "experiment\tval_bpb\ttraining_seconds\ttotal_seconds\tpeak_vram_mb\tnotes" > results.tsv

# Run baseline first
echo "=== Running baseline... ==="
BASELINE_OUTPUT=$(uv run train.py 2>&1)
echo "$BASELINE_OUTPUT" | tail -20

# Extract metrics
VAL_BPB=$(echo "$BASELINE_OUTPUT" | grep "val_bpb:" | awk '{print $2}')
TRAIN_SEC=$(echo "$BASELINE_OUTPUT" | grep "training_seconds:" | awk '{print $2}')
TOTAL_SEC=$(echo "$BASELINE_OUTPUT" | grep "total_seconds:" | awk '{print $2}')
PEAK_VRAM=$(echo "$BASELINE_OUTPUT" | grep "peak_vram_mb:" | awk '{print $2}')

echo -e "baseline\t$VAL_BPB\t$TRAIN_SEC\t$TOTAL_SEC\t$PEAK_VRAM\tOriginal train.py" >> results.tsv
git add -A && git commit -m "experiment: baseline val_bpb=$VAL_BPB"

echo ""
echo "=== Baseline: val_bpb=$VAL_BPB ==="
echo ""

# Now loop: ask Ollama for modifications, apply, train, evaluate
EXPERIMENT=1
MAX_EXPERIMENTS=10
BEST_BPB=$VAL_BPB

while [ $EXPERIMENT -le $MAX_EXPERIMENTS ]; do
  echo ""
  echo "=== Experiment $EXPERIMENT/$MAX_EXPERIMENTS ==="
  
  CURRENT_TRAIN=$(cat train.py)
  RESULTS=$(cat results.tsv)
  
  # Ask Ollama for a modification
  PROMPT="You are an autonomous ML research agent. Your goal: minimize val_bpb.

Current best val_bpb: $BEST_BPB
Results so far:
$RESULTS

Current train.py:
\`\`\`python
$CURRENT_TRAIN
\`\`\`

Propose ONE specific modification to train.py that could lower val_bpb. Think carefully about what architectural change, hyperparameter tweak, or optimizer adjustment would help most.

Output ONLY the complete modified train.py file, nothing else. No explanations before or after — just the Python code."

  echo "Asking $MODEL for modification..."
  
  # Get modification from Ollama (disable thinking with /no_think)
  NEW_TRAIN=$(ollama run "$MODEL" "/no_think $PROMPT" 2>/dev/null | sed -n '/^```python$/,/^```$/p' | sed '1d;$d')
  
  if [ -z "$NEW_TRAIN" ]; then
    # Try without code fence extraction
    NEW_TRAIN=$(ollama run "$MODEL" "/no_think $PROMPT" 2>/dev/null)
  fi
  
  if [ -z "$NEW_TRAIN" ]; then
    echo "Empty response from model, skipping..."
    EXPERIMENT=$((EXPERIMENT + 1))
    continue
  fi
  
  # Backup current train.py
  cp train.py train.py.bak
  
  # Apply modification
  echo "$NEW_TRAIN" > train.py
  
  # Run training
  echo "Training with modification..."
  TRAIN_OUTPUT=$(uv run train.py 2>&1) || {
    echo "Training crashed! Reverting..."
    cp train.py.bak train.py
    echo -e "exp$EXPERIMENT\tCRASH\t-\t-\t-\tReverted" >> results.tsv
    git add -A && git commit -m "experiment $EXPERIMENT: CRASH — reverted"
    EXPERIMENT=$((EXPERIMENT + 1))
    continue
  }
  
  echo "$TRAIN_OUTPUT" | tail -10
  
  # Extract metrics
  NEW_BPB=$(echo "$TRAIN_OUTPUT" | grep "val_bpb:" | awk '{print $2}')
  NEW_TRAIN_SEC=$(echo "$TRAIN_OUTPUT" | grep "training_seconds:" | awk '{print $2}')
  NEW_TOTAL_SEC=$(echo "$TRAIN_OUTPUT" | grep "total_seconds:" | awk '{print $2}')
  NEW_PEAK_VRAM=$(echo "$TRAIN_OUTPUT" | grep "peak_vram_mb:" | awk '{print $2}')
  
  if [ -z "$NEW_BPB" ]; then
    echo "No val_bpb output. Reverting..."
    cp train.py.bak train.py
    echo -e "exp$EXPERIMENT\tNO_OUTPUT\t-\t-\t-\tReverted" >> results.tsv
    EXPERIMENT=$((EXPERIMENT + 1))
    continue
  fi
  
  echo "Result: val_bpb=$NEW_BPB (best: $BEST_BPB)"
  
  # Compare: keep if better
  IMPROVED=$(python3 -c "print('yes' if float('$NEW_BPB') < float('$BEST_BPB') else 'no')" 2>/dev/null || echo "no")
  
  if [ "$IMPROVED" = "yes" ]; then
    echo ">>> IMPROVEMENT! Keeping changes."
    BEST_BPB=$NEW_BPB
    echo -e "exp$EXPERIMENT\t$NEW_BPB\t$NEW_TRAIN_SEC\t$NEW_TOTAL_SEC\t$NEW_PEAK_VRAM\tIMPROVED from $BEST_BPB" >> results.tsv
    git add -A && git commit -m "experiment $EXPERIMENT: IMPROVED val_bpb=$NEW_BPB (was $BEST_BPB)"
  else
    echo "No improvement. Reverting."
    cp train.py.bak train.py
    echo -e "exp$EXPERIMENT\t$NEW_BPB\t$NEW_TRAIN_SEC\t$NEW_TOTAL_SEC\t$NEW_PEAK_VRAM\tReverted (no improvement)" >> results.tsv
    git add -A && git commit -m "experiment $EXPERIMENT: val_bpb=$NEW_BPB (no improvement, reverted)"
  fi
  
  rm -f train.py.bak
  EXPERIMENT=$((EXPERIMENT + 1))
done

echo ""
echo "=== Research complete! ==="
echo "Best val_bpb: $BEST_BPB"
echo "Results:"
cat results.tsv
git push origin "$BRANCH"
