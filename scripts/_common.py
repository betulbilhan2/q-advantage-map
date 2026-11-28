"""Betikler icin ortak yardimcilar: src yolunu ekleme ve OZET blogu."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def print_summary(title: str, items: dict) -> None:
    """Sohbete yapistirilacak OZET blogu."""
    print()
    print(f"=== OZET: {title} ===")
    for k, v in items.items():
        print(f"{k}: {v}")
    print("=== OZET SONU ===")
