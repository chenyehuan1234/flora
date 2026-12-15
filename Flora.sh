#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [ ! -f .venv/.flora-ready ]; then
    printf '%s\n' 'First setup downloads dependencies into .venv. For NVIDIA see README.md.'
    printf '%s' 'Install Flora with default CPU PyTorch? [y/N] '
    read -r reply
    case "$reply" in
        y|Y) python3 install_flora.py ;;
        *) exit 0 ;;
    esac
fi
exec .venv/bin/python -m backend.launch --open
