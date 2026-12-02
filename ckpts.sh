#!/bin/bash
# Keys from olmicro-1.4b checkpoints across pretraining; each checkpoint's weights are deleted after extraction.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
python3 curiosities.py telephone mix noise borrow 2>&1 | grep -vE "Warning|Loading weights|fast path|unauthenticated" > data/cur_main.log
for rev in stage1-step0000000 stage1-step0001000 stage1-step0003000 stage1-step0010000 stage1-step0030000 stage1-step0100000 stage1-step0308433; do
  [ -f "data/keys_olmi@$rev.npy" ] && continue
  hf download allenai/olmicro-1.4b-base --revision "$rev" --include "*.json" "*.py" "*.safetensors" > /dev/null 2>&1
  python3 extract.py olmi "$rev" 2>&1 | grep -vE "Warning|Loading weights|fast path|unauthenticated" | head -1
  python3 - "$rev" <<'PY'
import sys
from huggingface_hub import scan_cache_dir
info = scan_cache_dir()
revs = [r.commit_hash for repo in info.repos if repo.repo_id == "allenai/olmicro-1.4b-base"
        for r in repo.revisions if sys.argv[1] in r.refs]
if revs:
    info.delete_revisions(*revs).execute()
PY
done
python3 curiosities.py ckpt 2>&1 | grep -vE "Warning|Loading weights|fast path|unauthenticated" > data/cur_ckpt.log
echo ckpts-done
