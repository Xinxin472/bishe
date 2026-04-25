import argparse
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import jieba
import pandas as pd
from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".docx", ".csv", ".xls", ".xlsx"}
KG_OUTPUT_FILE = Path("main/model/kg_index.json")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80


def init_jieba_cache() -> None:
    """
    在受限服务器环境下，避免 jieba 写 /tmp/jieba.cache 失败。
    优先将缓存写到项目内可写目录。
    """
    cache_dir = Path(".jieba_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(cache_dir.resolve())
    tempfile.tempdir = str(cache_dir.resolve())
    try:
        # 显式指定 cache 文件，避免默认 /tmp/jieba.cache
        jieba.dt.tmp_dir = str(cache_dir.resolve())
        jieba.dt.cache_file = str((cache_dir / "jieba.cache").resolve())
    except Exception:
        pass


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    step = max(chunk_size - overlap, 1)
    chunks = [clean[i : i + chunk_size] for i in range(0, len(clean), step)]
    return [c for c in chunks if len(c.strip()) >= 30]


def extract_keywords(text: str, top_k: int = 12) -> list[str]:
    tokens = [
        t.strip()
        for t in jieba.cut(text)
        if len(t.strip()) >= 2 and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t)
    ]
    stopwords = {"我们", "你们", "他们", "可以", "需要", "进行", "以及", "如果", "这个", "那个", "应急", "管理"}
    tokens = [t for t in tokens if t not in stopwords]
    return [w for w, _ in Counter(tokens).most_common(top_k)]


def read_txt(path: Path) -> str:
    encodings = ["utf-8", "gbk", "gb18030", "latin1"]
    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except Exception:
            continue
    return ""


def read_pdf(path: Path) -> str:
    text_parts: list[str] = []
    reader = PdfReader(str(path))
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)


def read_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    parts: list[str] = []
    parts.extend(p.text for p in doc.paragraphs if p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    return "\n".join(parts)


def read_csv_or_excel(path: Path) -> str:
    lines: list[str] = []
    if path.suffix.lower() == ".csv":
        encodings = ["utf-8", "utf-8-sig", "gbk", "gb18030", "latin1"]
        df = None
        for enc in encodings:
            try:
                df = pd.read_csv(path, encoding=enc, on_bad_lines="skip")
                break
            except UnicodeDecodeError:
                continue
            except Exception:
                continue
        if df is None:
            print(f"[WARN] CSV 解码失败，已跳过: {path}")
            return ""

        for row in df.fillna("").astype(str).itertuples(index=False):
            line = " | ".join([v for v in row if v and v != "nan"])
            if line:
                lines.append(line)
        return "\n".join(lines)

    xls = pd.ExcelFile(path)
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name, header=None)
        for row in df.fillna("").astype(str).itertuples(index=False):
            line = " | ".join([v for v in row if v and v != "nan"])
            if line:
                lines.append(line)
    return "\n".join(lines)


def read_file_content(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return read_txt(path)
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix == ".docx":
        return read_docx(path)
    if suffix in {".csv", ".xls", ".xlsx"}:
        return read_csv_or_excel(path)
    return ""


def build_kg_index(resource_dir: Path, output_file: Path) -> dict[str, Any]:
    chunk_nodes: list[dict[str, Any]] = []
    concept_nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    chunk_records: list[dict[str, Any]] = []

    chunk_counter = 0
    for file_path in resource_dir.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        try:
            content = read_file_content(file_path)
        except Exception as exc:
            print(f"[WARN] 文件读取失败，已跳过: {file_path}，原因: {exc}")
            continue
        if not content.strip():
            continue

        rel_source = str(file_path.relative_to(resource_dir)).replace("\\", "/")
        doc_type = rel_source.split("/")[0] if "/" in rel_source else "Unknown"

        for chunk in split_text(content):
            chunk_id = f"chunk_{chunk_counter}"
            chunk_counter += 1
            keywords = extract_keywords(chunk)

            chunk_nodes.append(
                {
                    "id": chunk_id,
                    "label": chunk[:24] + ("..." if len(chunk) > 24 else ""),
                    "kind": "chunk",
                    "source": rel_source,
                    "doc_type": doc_type,
                }
            )
            chunk_records.append(
                {
                    "id": chunk_id,
                    "text": chunk,
                    "source": rel_source,
                    "doc_type": doc_type,
                    "keywords": keywords,
                }
            )

            for kw in keywords:
                concept_id = f"concept::{kw}"
                if concept_id not in concept_nodes:
                    concept_nodes[concept_id] = {
                        "id": concept_id,
                        "label": kw,
                        "kind": "concept",
                        "frequency": 0,
                    }
                concept_nodes[concept_id]["frequency"] += 1
                edges.append({"source": chunk_id, "target": concept_id, "relation": "mentions", "weight": 1})

    graph_nodes = chunk_nodes + list(concept_nodes.values())
    kg = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "resource_dir": str(resource_dir),
            "chunk_count": len(chunk_nodes),
            "concept_count": len(concept_nodes),
            "edge_count": len(edges),
        },
        "graph": {"nodes": graph_nodes, "edges": edges},
        "chunks": chunk_records,
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(kg, ensure_ascii=False, indent=2), encoding="utf-8")
    return kg


def main() -> None:
    parser = argparse.ArgumentParser(description="Build emergency knowledge graph index.")
    parser.add_argument("--resource-dir", default="resource", help="Knowledge source directory")
    parser.add_argument("--output", default=str(KG_OUTPUT_FILE), help="Output KG json path")
    args = parser.parse_args()

    init_jieba_cache()
    resource_dir = Path(args.resource_dir)
    output_file = Path(args.output)
    if not resource_dir.exists():
        raise FileNotFoundError(f"resource directory not found: {resource_dir}")

    kg = build_kg_index(resource_dir, output_file)
    print(f"知识图谱索引构建完成: {output_file}")
    print(
        f"chunks={kg['meta']['chunk_count']}, "
        f"concepts={kg['meta']['concept_count']}, "
        f"edges={kg['meta']['edge_count']}"
    )


if __name__ == "__main__":
    main()