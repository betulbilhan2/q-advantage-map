"""1. gun (Colab GPU): her gonderi icin DistilBERT [CLS] vektoru.

Girdi : $DATA_ROOT/data/hatexplain_clean.csv   (prepare_data.py ciktisi)
Cikti : $DATA_ROOT/data/features/cls_768.npy   float32, (n, 768)
        $DATA_ROOT/data/features/post_ids.npy  bolme dosyasiyla ayni sira
        $DATA_ROOT/data/features/embed_meta.json

Karar kaydi Bolum 3: distilbert-base-uncased (ince ayarsiz, donmus), son
katmanin [CLS] vektoru, eval modu, max_length = 128, float32. Girdi, on
calismanin 02 notebook'uyla ayni: ham post_tokens listesi,
is_split_into_words=True.

Kullanim (Colab, GPU calisma zamani):
  python scripts/embed.py
Kodun calistigini internetsiz denemek icin (rastgele agirlik, kucuk alt kume):
  python scripts/embed.py --random-init --limit 200 --out-name smoke
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import _common  # noqa: F401
from _common import print_summary

import numpy as np
import pandas as pd
import torch

from qam import paths as P

MODEL_NAME = "distilbert-base-uncased"


def build_offline_model(token_lists: list[list[str]], tmpdir: Path):
    """Internetsiz kod yolu testi: veriden kucuk bir sozluk ve rastgele
    agirlikli DistilBERT. Uretilen vektorler ANLAMSIZDIR, yalnizca test icindir."""
    from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    seen = {}
    for toks in token_lists:
        for w in toks:
            w = w.lower().strip()
            if not w:
                continue
            seen[w] = seen.get(w, 0) + 1
    vocab += [w for w, _ in sorted(seen.items(), key=lambda kv: -kv[1])[:5000]]
    tmpdir.mkdir(parents=True, exist_ok=True)
    vf = tmpdir / "vocab.txt"
    vf.write_text("\n".join(vocab), encoding="utf-8")
    tok = DistilBertTokenizerFast(vocab_file=str(vf), do_lower_case=True)
    cfg = DistilBertConfig(vocab_size=len(vocab), n_layers=2, n_heads=12, dim=768, hidden_dim=3072)
    torch.manual_seed(0)
    return tok, DistilBertModel(cfg), "random-init (TEST)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--random-init", action="store_true", help="internetsiz test modu")
    ap.add_argument("--limit", type=int, default=None, help="yalnizca ilk n gonderi (test)")
    ap.add_argument("--out-name", default="", help="cikti dosya onekine eklenir (test icin)")
    ap.add_argument("--force", action="store_true", help="var olan ciktinin uzerine yaz")
    args = ap.parse_args()

    out_dir = P.features_dir()
    sfx = f"_{args.out_name}" if args.out_name else ""
    out_cls = out_dir / f"cls_768{sfx}.npy"
    out_ids = out_dir / f"post_ids{sfx}.npy"
    out_meta = out_dir / f"embed_meta{sfx}.json"
    if out_cls.exists() and not args.force:
        raise SystemExit(f"{out_cls} zaten var. Yeniden cikarmak icin --force kullan.")

    df = pd.read_csv(P.data_root() / "data" / "hatexplain_clean.csv", dtype={"post_id": str})
    splits = pd.read_csv(P.SPLITS_FILE, dtype={"post_id": str})
    if not df["post_id"].equals(splits["post_id"]):
        raise SystemExit("HATA: temiz veri ile bolme dosyasinin post_id sirasi farkli.")
    if args.limit:
        df = df.iloc[: args.limit]
    texts = [json.loads(s) for s in df["post_tokens_json"]]   # token listeleri

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.random_init:
        tok, model, model_id = build_offline_model(texts, out_dir / "_offline_tok")
        revision = "none"
    else:
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME)
        model_id = MODEL_NAME
        revision = getattr(model.config, "_commit_hash", None) or "unknown"
    model.eval().to(device)

    n_trunc = sum(
        len(ids) > args.max_length
        for ids in tok(texts, is_split_into_words=True, truncation=False)["input_ids"]
    )

    t0 = time.time()
    out = np.zeros((len(texts), 768), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(texts), args.batch_size):
            batch = tok(
                texts[i : i + args.batch_size],
                is_split_into_words=True,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            h = model(**batch).last_hidden_state[:, 0, :]
            out[i : i + len(h)] = h.float().cpu().numpy()
            if (i // args.batch_size) % 20 == 0:
                print(f"{i + len(h)}/{len(texts)}")
    elapsed = time.time() - t0

    np.save(out_cls, out)
    np.save(out_ids, df["post_id"].to_numpy(dtype=str))
    meta = {
        "model": model_id,
        "revision": revision,
        "max_length": args.max_length,
        "n_posts": len(texts),
        "n_truncated": int(n_trunc),
        "preprocessing": "raw post_tokens, is_split_into_words=True (on calisma 02 ile ayni)",
        "device": device,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "python": platform.python_version(),
        "seconds": round(elapsed, 1),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    norms = np.linalg.norm(out, axis=1)
    print_summary(
        "embed",
        {
            "model": model_id,
            "revision": revision,
            "cihaz": device,
            "ornek": out.shape[0],
            "boyut": out.shape[1],
            "kesilen_metin (>max_length)": n_trunc,
            "nan_var_mi": bool(np.isnan(out).any()),
            "norm (min/ort/maks)": (round(float(norms.min()), 3), round(float(norms.mean()), 3), round(float(norms.max()), 3)),
            "sure_sn": round(elapsed, 1),
            "cikti": str(out_cls),
        },
    )


if __name__ == "__main__":
    main()
