#!/bin/bash
# Naredbe hf iz poglavlja 10, doslovno, s probnim cacheom samo za ovaj proces.
export HF_HOME=D:/llm-vjezbe/hf_proba
export HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export PYTHONUTF8=1
H=0314792d7f1f7e229411f620751375812bb9faf2
HF=/d/llm-vjezbe/venv_hf/Scripts/hf.exe
L=/d/llm-vjezbe/logovi/zavrsne/e_hf.txt
: > $L
run() { echo "\$ $*" | tee -a $L; s=$(date +%s); "$@" 2>&1 | tr '\r' '\n' | grep -v '^\s*$' | tail -25 | tee -a $L; echo "[izlaz ${PIPESTATUS[0]}, $(( $(date +%s)-s )) s]" | tee -a $L; echo | tee -a $L; }
echo "datum: $(date -Iseconds) | HF_HOME=$HF_HOME" | tee -a $L
run $HF version
run $HF auth whoami
run $HF download unsloth/gemma-4-E2B-it-GGUF --revision $H --include "*Q4_K_M*.gguf"
run $HF cache verify unsloth/gemma-4-E2B-it-GGUF --revision $H
run $HF cache ls
run $HF cache ls --revisions
run $HF cache rm model/unsloth/gemma-4-E2B-it-GGUF --dry-run
run $HF cache prune --dry-run
run $HF cache verify unsloth/gemma-4-E2B-it-GGUF
f=$(find $HF_HOME -name "gemma-4-E2B-it-Q4_K_M.gguf" | head -1); echo "datoteka: $f" | tee -a $L
run sha256sum "$f"
echo "očekivani sha256 (verzije.json): 740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8" | tee -a $L
run du -sh $HF_HOME
run find $HF_HOME/hub -maxdepth 4
