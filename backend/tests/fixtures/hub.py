"""Scripted Hub responses for the real HTTP adapters and CLI subprocesses."""

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LocalHub:
    replies: list[dict[str, object]] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    batches: list[list[str]] = field(default_factory=list)

    def respond(self, path: str, body: dict[str, Any]) -> dict[str, object]:
        if path == "/v1/embeddings" and body["model"] == "bge-m3":
            texts = body["input"]
            if not isinstance(texts, list) or not all(
                isinstance(t, str) for t in texts
            ):
                raise ValueError("Expected an input batch")
            self.batches.append(texts)
            return {
                "data": [
                    {"index": i, "embedding": [1.0, float(i)] + [0.0] * 1022}
                    for i in range(len(texts))
                ]
            }
        if path == "/v1/chat/completions" and body["model"] == "local-chat":
            self.prompts.append(body["messages"][-1]["content"])
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(self.replies.pop(0))},
                    }
                ]
            }
        raise ValueError(f"Unexpected Hub request: {path}")
