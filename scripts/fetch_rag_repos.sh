#!/usr/bin/env bash
# Pinned repositories for the RAG evaluation (one per trained language).
# Only library sources are indexed (tests/examples excluded) - see RAG_SRC below.
set -euo pipefail
mkdir -p rag_repos && cd rag_repos
fetch() {  # repo tag expected_sha
  local dir; dir=$(basename "$1")
  [ -d "$dir" ] || git clone -q --depth 1 --branch "$2" "https://github.com/$1.git" "$dir"
  [ "$(git -C "$dir" rev-parse HEAD)" = "$3" ] || { echo "SHA mismatch for $1"; exit 1; }
}
fetch google/gson    gson-parent-2.11.0 828a97be0f8d58108b140b77df8dc76b657f4a87
fetch google/leveldb 1.23               99b3c03b3284f5886f9ef9a4ef703d57373e61be
fetch axios/axios    v1.7.7             5b8a826771b77ab30081d033fdba9ef3b90e439a
# RAG_SRC: gson -> rag_repos/gson/gson/src/main/java ; leveldb -> rag_repos/leveldb ; axios -> rag_repos/axios/lib
