from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from openai import OpenAI


openai_api_key = os.environ.get("OPENAI_API_KEY", "token-abc123")
openai_api_base = os.environ.get("OPENAI_API_BASE", "http://localhost:8888/v1")

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
    timeout=60.0,
    max_retries=2,
)


class Agent:
    def __init__(self) -> None:
        self.kg_path = Path(
            os.environ.get(
                "KG_INDEX_PATH",
                str(Path(__file__).resolve().parent / "kg_index.json"),
            )
        )
        self.kg_data = self._load_kg()

    def _load_kg(self) -> dict[str, Any]:
        if not self.kg_path.exists():
            print(f"[WARN] KG 索引不存在: {self.kg_path}")
            return {"graph": {"nodes": [], "edges": []}, "chunks": []}
        return json.loads(self.kg_path.read_text(encoding="utf-8"))

    def reload_kg(self) -> None:
        self.kg_data = self._load_kg()

    @staticmethod
    def _extract_query_keywords(query: str) -> list[str]:
        parts = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]{2,}", query)
        return list(dict.fromkeys(parts))

    def retrieve_from_kg(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query_keywords = self._extract_query_keywords(query)
        if not query_keywords:
            return []

        scored: list[dict[str, Any]] = []
        chunks = self.kg_data.get("chunks", [])

        for item in chunks:
            item_keywords = item.get("keywords", [])
            overlap = set(query_keywords).intersection(set(item_keywords))
            score = len(overlap)
            if score > 0:
                scored.append(
                    {
                        "id": item.get("id"),
                        "text": item.get("text", ""),
                        "source": item.get("source", ""),
                        "doc_type": item.get("doc_type", "Unknown"),
                        "matched_keywords": list(overlap),
                        "score": score,
                    }
                )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def _build_prompt(self, query: str, docs: list[dict[str, Any]], mode: str) -> str:
        if docs:
            context = "\n\n".join(
                [
                    (
                        f"[来源:{d['source']}] [类型:{d['doc_type']}] "
                        f"[匹配词:{','.join(d['matched_keywords'])}]\n{d['text']}"
                    )
                    for d in docs
                ]
            )
        else:
            context = "未检索到知识图谱相关片段。"

        mode_hint = {
            "normal": "请给出专业、清晰、可执行的应急建议。",
            "case": "请给出情景分析、分步骤处置方案、装备建议和注意事项。",
            "plan": "请输出可落地的应急预案草案，并列出需要用户补充的信息。",
        }.get(mode, "请给出专业、清晰、可执行的应急建议。")

        return (
            f"你是应急救援专家。\n"
            f"任务：基于知识图谱检索结果回答用户问题。\n"
            f"{mode_hint}\n\n"
            f"用户问题：{query}\n\n"
            f"知识图谱检索结果：\n{context}\n\n"
            f"要求：\n"
            f"1) 优先使用检索内容；\n"
            f"2) 若信息不足，明确说明缺失信息；\n"
            f"3) 用中文回答，结构化输出。"
        )

    def retrival_func_01(self, query: str, history: list[dict[str, str]], mode: str = "normal"):
        docs = self.retrieve_from_kg(query, top_k=5)
        prompt = self._build_prompt(query, docs, mode)
        response = client.chat.completions.create(
            model=os.environ.get("OPENAI_CHAT_MODEL", "qwen"),
            messages=[
                {"role": "system", "content": "你是一名专业的应急管理智能助手。"},
                {"role": "user", "content": prompt},
            ],
            stream=True,
        )
        return response

    def query(self, query: str, history: list[dict[str, str]], mode: str = "normal"):
        return self.retrival_func_01(query, history, mode)

