#!/bin/sh
# Isolated interpreter with numpy and tokenizers. Read-only: never writes bytecode into the env.
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "${PHASE2_PYTHON:-python3}" "$@"
