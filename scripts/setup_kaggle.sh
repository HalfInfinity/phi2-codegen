#!/usr/bin/env bash
# Kaggle / Colab setup (T4 x1 or L4). Run from the repo root:  bash scripts/setup_kaggle.sh
# SKIP_VALIDATE=1 skips the ~10 min harness validation + tests (for resumed sessions).
set -euo pipefail
pip install -q -r requirements.txt
# Judges for the sandbox: g++ is preinstalled; add a JDK and Node if missing.
command -v javac >/dev/null || (apt-get -qq update && apt-get -qq install -y default-jdk-headless)
command -v node  >/dev/null || (curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && apt-get -qq install -y nodejs)
# HumanEval-X needs boost/any.hpp (CPP/22, CPP/137), OpenSSL md5 (CPP/162) and js-md5 (JavaScript/162).
apt-get -qq update >/dev/null && apt-get -qq install -y libboost-dev libssl-dev >/dev/null
npm install -g js-md5 >/dev/null   # sandbox.py points NODE_PATH at the global modules
g++ --version | head -1; javac -version; node --version
if [ -z "${SKIP_VALIDATE:-}" ]; then python scripts/validate_harness.py; fi   # canonical solutions pass, empty bodies fail
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported())"
if [ -z "${SKIP_VALIDATE:-}" ]; then python -m pytest tests -q; fi
