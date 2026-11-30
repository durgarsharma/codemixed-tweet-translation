import json
import os
from datetime import datetime, timezone

from config import *
from common import git_commit, package_versions, sha256_file

HASH_LIMIT = 256 * 1024 * 1024


def hf_revisions():
    revisions = {}
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        for key, spec in ENCODERS.items():
            try:
                revisions[spec["hf_id"]] = api.model_info(spec["hf_id"]).sha
            except Exception as error:
                revisions[spec["hf_id"]] = f"unavailable: {error!r}"
    except Exception as error:
        revisions["error"] = repr(error)
    return revisions


def cuda_info():
    try:
        import torch

        return {
            "available": torch.cuda.is_available(),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_deterministic_flag": torch.are_deterministic_algorithms_enabled(),
        }
    except Exception as error:
        return {"error": repr(error)}


def main():
    files = {}
    for root in (RAW, OUT, SENTIMIX_DIR):
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "checkpoints" in path.parts:
                continue
            size = path.stat().st_size
            files[os.path.relpath(path, ROOT)] = {
                "bytes": size,
                "sha256": sha256_file(path) if size <= HASH_LIMIT else None,
            }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "vader_threshold": VADER_THRESHOLD,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "packages": package_versions(),
        "cuda": cuda_info(),
        "hf_models": hf_revisions(),
        "files": files,
    }
    target = OUT / "manifest.json"
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"wrote {target} ({len(files)} files hashed)")


if __name__ == "__main__":
    main()
