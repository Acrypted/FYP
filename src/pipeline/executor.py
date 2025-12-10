"""
Convenience executor to run the full pipeline from other modules.
"""

from __future__ import annotations

from typing import Dict, Any

from .evaluate import export_results, run_evaluation
from .loader import load_corpus
from .llm import OpenAIWrapper


def execute(corpus_path: str, csv_path: str, json_path: str | None = None, model: str = "gpt-4o") -> Dict[str, Any]:
    corpus = load_corpus(corpus_path)
    llm = OpenAIWrapper(model=model)
    results = run_evaluation(corpus, llm=llm)
    export_results(results, csv_path, json_path=json_path)
    return results
