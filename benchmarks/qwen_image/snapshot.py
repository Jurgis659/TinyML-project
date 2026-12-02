"""Download and verify the exact public Diffusers snapshot used in the proposal study."""

import argparse
import fnmatch
import hashlib
import json
from pathlib import Path

MODEL_ID = "Qwen/Qwen-Image"
REVISION = "75e0b4be04f60ec59a75f475837eced720f823b6"
MODEL_FILES = (
    "LICENSE",
    "README.md",
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "transformer/*",
    "vae/*",
)


def cache_model(model_root: Path):
    from huggingface_hub import HfApi, snapshot_download

    manifest_path = model_root / "verified-snapshot.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest["repo"] == MODEL_ID and manifest["revision"] == REVISION
        assert all(
            (model_root / row["path"]).stat().st_size == row["bytes"] for row in manifest["files"]
        )
        return manifest

    metadata = HfApi(token=False).model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    assert metadata.sha == REVISION and not metadata.gated
    expected = [
        file
        for file in metadata.siblings
        if any(fnmatch.fnmatch(file.rfilename, p) for p in MODEL_FILES)
    ]
    print(
        f"Downloading {len(expected)} files, {sum(f.size for f in expected):,} bytes", flush=True
    )
    snapshot_download(
        MODEL_ID,
        revision=REVISION,
        local_dir=model_root,
        allow_patterns=list(MODEL_FILES),
        token=False,
        max_workers=8,
    )
    rows = []
    for file in sorted(expected, key=lambda f: f.rfilename):
        path = model_root / file.rfilename
        assert path.stat().st_size == file.size, f"Wrong size: {file.rfilename}"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if file.lfs:
            assert digest == file.lfs.sha256, f"Hash mismatch: {file.rfilename}"
        rows.append({"path": file.rfilename, "bytes": file.size, "sha256": digest})
    for index in model_root.glob("*/*.safetensors.index.json"):
        shards = set(json.loads(index.read_text())["weight_map"].values())
        assert shards and all((index.parent / shard).is_file() for shard in shards)
    assert (
        json.loads((model_root / "model_index.json").read_text())["_class_name"]
        == "QwenImagePipeline"
    )
    manifest = {
        "repo": MODEL_ID,
        "revision": REVISION,
        "bytes": sum(f["bytes"] for f in rows),
        "files": rows,
    }
    temp = manifest_path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(manifest_path)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    receipt = cache_model(args.model_dir)
    print(f"Verified {receipt['bytes']:,} bytes at {receipt['revision']}")
