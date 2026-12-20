"""Write a model card (training data, accuracy by language, known limitations) next to each model."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

TEMPLATE = (Path(__file__).resolve().parents[2] / "docs" / "model_card_template.md")


def write_model_card(out_dir: str | Path, model_name: str, purpose: str, base_model: str,
                     data_summary: dict, metrics: dict, limitations: list[str]) -> Path:
    text = TEMPLATE.read_text(encoding="utf-8") if TEMPLATE.exists() else "# {model_name}\n\n{metrics}\n"
    card = text.format(
        model_name=model_name, date=date.today().isoformat(), purpose=purpose, base_model=base_model,
        data_summary="\n".join(f"- {k}: {v}" for k, v in data_summary.items()),
        metrics="```json\n" + json.dumps(metrics, indent=2) + "\n```",
        limitations="\n".join(f"- {item}" for item in limitations),
    )
    path = Path(out_dir) / "MODEL_CARD.md"
    path.write_text(card, encoding="utf-8")
    return path
