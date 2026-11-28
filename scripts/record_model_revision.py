"""embed_meta.json'a DistilBERT'in Hugging Face surum kimligini (commit sha) yazar.

Embedding cikarilirken transformers bu bilgiyi vermedi ("unknown"). Bu betik
Hub'daki distilbert-base-uncased deposunun guncel sha'sini kaydeder; model
2026-11-28'de indirildigi icin bu, o tarihteki surumdur.
"""

from __future__ import annotations

import datetime as dt
import json

import _common  # noqa: F401
from _common import print_summary

from qam import paths as P

MODEL_NAME = "distilbert-base-uncased"


def main() -> None:
    meta_path = P.features_dir() / "embed_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("revision") not in (None, "", "unknown"):
        print_summary("model_revision", {"durum": "zaten kayitli", "revision": meta["revision"]})
        return
    from huggingface_hub import HfApi

    sha = HfApi().model_info(MODEL_NAME).sha
    meta["revision"] = sha
    meta["revision_note"] = f"Hub sha, {dt.date.today().isoformat()} tarihinde kaydedildi"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print_summary("model_revision", {"durum": "kaydedildi", "revision": sha})


if __name__ == "__main__":
    main()
