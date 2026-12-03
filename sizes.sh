#!/bin/bash
# Keys from the other Olmicro sizes (275M to 2.7B). Weights are deleted after extraction: the Mac is short on disk.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
for size in 275m 450m 810m 2.7b; do
  tag="olmi$size"; repo="allenai/olmicro-$size-base"
  [ -f "data/keys_$tag.npy" ] && continue
  echo "== $tag $(date +%H:%M:%S)"
  hf download "$repo" --include "*.json" "*.py" "*.safetensors" "*.txt" "*.model" > /dev/null 2>&1 || { echo "download failed $repo"; continue; }
  python3 extract.py "$tag" 2>&1 | grep -vE "Warning|Loading weights|fast path|unauthenticated|warn"
  python3 - "$repo" <<'PY'
import sys
from huggingface_hub import scan_cache_dir
info = scan_cache_dir()
revs = [r.commit_hash for repo in info.repos if repo.repo_id == sys.argv[1] for r in repo.revisions]
if revs:
    info.delete_revisions(*revs).execute()
PY
  df -h ~ | tail -1 | awk '{print "free", $4}'
done
echo sizes-done
