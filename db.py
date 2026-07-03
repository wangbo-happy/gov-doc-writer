import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import chromadb
import streamlit as st
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from config_loader import get_current_model

CHROMA_DIR = "data/chroma_db"
CLEANED_DIR = "data/cleaned"
COLLECTION_NAME = "gov_docs"
MAX_CONTENT_LENGTH = 3000

# 旧版内存缓存（保留兼容，新代码用 st.cache_data）
_CACHE = {}
_CACHE_TTL = 60


def _cache_get(key: str):
    entry = _CACHE.get(key)
    if entry and time.time() - entry["ts"] < _CACHE_TTL:
        return entry["data"]
    return None


def _cache_set(key: str, data):
    _CACHE[key] = {"data": data, "ts": time.time()}


def invalidate_cache():
    _CACHE.clear()
    # 清除 Streamlit 数据缓存（get_documents / get_all_tags 等）
    try:
        st.cache_data.clear()
    except Exception:
        pass
    # 清除 Streamlit 资源缓存（init_chroma 等）
    try:
        st.cache_resource.clear()
    except Exception:
        pass
    # 同时通知 retrieval 模块的 BM25 缓存失效
    try:
        from retrieval import invalidate_bm25_cache
        invalidate_bm25_cache()
    except Exception:
        pass


@st.cache_resource
def _get_embedding():
    return OllamaEmbeddings(model=get_current_model("embedding"))


@st.cache_resource
def init_chroma():
    os.makedirs(CHROMA_DIR, exist_ok=True)
    embedding = _get_embedding()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=CHROMA_DIR,
    )


def _truncate_content(content: str, max_length: int = MAX_CONTENT_LENGTH) -> str:
    if len(content) <= max_length:
        return content
    return content[:max_length] + "..."


def _update_metadata(vectorstore, ids: list, metadatas: list):
    """批量更新元数据（一次迭代完成，减少 chromadb 原生 API"""
    if not ids:
        return
    try:
        collection = vectorstore._collection
        # 批量更新（chromadb 原生支持 ids + metadatas 直接传列表
        collection.update(ids=ids, metadatas=metadatas)
    except Exception:
        # 回退到逐行更新（更稳
        collection = vectorstore._collection
        for doc_id, doc_meta in zip(ids, metadatas):
            collection.update(ids=[doc_id], metadatas=[doc_meta])


@st.cache_data(ttl=60)
def get_all_chunks(
    status_filter: str = "active",
    tags: list[str] = None,
    sources: list[str] = None,
    limit: int = None,
    offset: int = 0,
) -> list[dict]:
    vectorstore = init_chroma()
    where_conditions = []
    if status_filter:
        where_conditions.append({"status": status_filter})
    if tags:
        where_conditions.append({"tags": {"$in": tags}})
    if sources:
        where_conditions.append({"source": {"$in": sources}})

    where = {"$and": where_conditions} if len(where_conditions) > 1 else (where_conditions[0] if where_conditions else None)
    results = vectorstore.get(where=where, include=["documents", "metadatas"])
    raw_ids = results["ids"]
    if offset:
        raw_ids = raw_ids[offset:]
    if limit is not None:
        raw_ids = raw_ids[:limit]
    id_set = set(raw_ids)
    chunks = []
    for i, doc_id in enumerate(results["ids"]):
        if doc_id not in id_set:
            continue
        id_set.discard(doc_id)
        chunks.append({
            "chunk_id": doc_id,
            "content": results["documents"][i],
            "metadata": results["metadatas"][i],
        })
    return chunks


def get_chunk(chunk_id: str) -> dict | None:
    vectorstore = init_chroma()
    results = vectorstore.get(ids=[chunk_id], include=["documents", "metadatas"])
    if not results["ids"]:
        return None
    return {
        "chunk_id": results["ids"][0],
        "content": results["documents"][0],
        "metadata": results["metadatas"][0],
    }


@st.cache_data(ttl=60)
def get_documents(status_filter: str = "active") -> list[dict]:
    chunks = get_all_chunks(status_filter)
    doc_map = {}
    for chunk in chunks:
        source = chunk["metadata"].get("source", "unknown")
        if source not in doc_map:
            doc_map[source] = {
                "doc_name": source,
                "chunks": [],
                "tags": set(),
                "created_at": chunk["metadata"].get("created_at", ""),
                "chunk_count": 0,
                "total_chars": 0,
            }
        doc_map[source]["chunks"].append(chunk)
        doc_map[source]["chunk_count"] += 1
        doc_map[source]["total_chars"] += len(chunk.get("content", ""))
        chunk_tags = chunk["metadata"].get("tags", [])
        if chunk_tags:
            doc_map[source]["tags"].update(chunk_tags)
        if not doc_map[source]["created_at"] or chunk["metadata"].get("created_at", "") < doc_map[source]["created_at"]:
            doc_map[source]["created_at"] = chunk["metadata"].get("created_at", "")

    documents = []
    for doc_name, doc_info in doc_map.items():
        documents.append({
            "doc_name": doc_name,
            "chunk_count": doc_info["chunk_count"],
            "tags": sorted(list(doc_info["tags"])),
            "created_at": doc_info["created_at"],
            "chunks": doc_info["chunks"],
            "total_chars": doc_info["total_chars"],
        })
    result = sorted(documents, key=lambda x: x["created_at"], reverse=True)
    return result


def get_documents_by_tags(tags: list[str]) -> list[dict]:
    if not tags:
        return get_documents()
    all_docs = get_documents()
    return [doc for doc in all_docs if any(t in doc["tags"] for t in tags)]


@st.cache_data(ttl=60)
def get_all_tags() -> list[dict]:
    chunks = get_all_chunks()
    tag_stats = {}
    for chunk in chunks:
        tags = chunk["metadata"].get("tags", [])
        source = chunk["metadata"].get("source", "")
        for tag in tags:
            if tag not in tag_stats:
                tag_stats[tag] = {"name": tag, "doc_count": set(), "chunk_count": 0}
            tag_stats[tag]["doc_count"].add(source)
            tag_stats[tag]["chunk_count"] += 1

    result = [
        {"name": t["name"], "doc_count": len(t["doc_count"]), "chunk_count": t["chunk_count"]}
        for t in tag_stats.values()
    ]
    return result


def _clean_metadata(metadata: dict) -> dict:
    cleaned = {}
    for k, v in metadata.items():
        if isinstance(v, list) and len(v) == 0:
            continue
        cleaned[k] = v
    return cleaned


def save_chunk(chunk: dict, tags: list[str] = None) -> str:
    vectorstore = init_chroma()
    now = datetime.now().strftime("%Y-%m-%d")
    chunk_id = chunk["hash_id"]
    source = chunk.get("source", "")
    title = chunk.get("title", "")
    content = _truncate_content(chunk["content"])

    # 去重检查：如果 hash_id 已存在，跳过入库
    existing = vectorstore.get(ids=[chunk_id])
    if existing["ids"]:
        print(f"  ⏭️ 跳过重复章节: {title[:30] if title else '(无标题)'} (hash={chunk_id})")
        return chunk_id

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_source = source[:20] if source else "unknown"
    safe_title = title[:5] if title else ""
    filename = f"{timestamp}_{safe_source}_{safe_title}.md"
    md_path = os.path.join(CLEANED_DIR, filename)
    os.makedirs(CLEANED_DIR, exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n{content}" if title else content)

    metadata = {
        "source": source,
        "title": title,
        "version": 1,
        "status": "active",
        "created_at": now,
        "updated_at": now,
        "hash": chunk_id,
        "cleaned_md_path": md_path,
    }
    if tags:
        metadata["tags"] = tags

    vectorstore.add_texts(
        texts=[content],
        ids=[chunk_id],
        metadatas=[metadata],
    )
    invalidate_cache()
    return chunk_id


def save_chunks_batch(chunks: list[dict], tags: list[str] = None) -> list[str]:
    chunk_ids = []
    for chunk in chunks:
        chunk_id = save_chunk(chunk, tags)
        chunk_ids.append(chunk_id)
    invalidate_cache()
    return chunk_ids


def update_chunk(old_chunk_id: str, new_content: str, new_title: str = None) -> str:
    vectorstore = init_chroma()
    old_chunk = get_chunk(old_chunk_id)
    if not old_chunk:
        raise ValueError(f"Chunk {old_chunk_id} not found")

    old_meta = old_chunk["metadata"]
    old_version = old_meta.get("version", 1)
    source = old_meta.get("source", "")
    title = new_title if new_title is not None else old_meta.get("title", "")
    existing_tags = old_meta.get("tags", [])

    _update_metadata(vectorstore, [old_chunk_id], [{"status": "deprecated"}])

    from splitter import compute_hash_id
    new_hash = compute_hash_id(title + "\n" + new_content)

    now = datetime.now().strftime("%Y-%m-%d")
    new_version = old_version + 1

    truncated_content = _truncate_content(new_content)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_source = source[:20] if source else "unknown"
    safe_title = title[:5] if title else ""
    filename = f"{timestamp}_{safe_source}_{safe_title}.md"
    md_path = os.path.join(CLEANED_DIR, filename)
    os.makedirs(CLEANED_DIR, exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n{truncated_content}" if title else truncated_content)

    new_metadata = {
        "source": source,
        "title": title,
        "version": new_version,
        "status": "active",
        "created_at": old_meta.get("created_at", now),
        "updated_at": now,
        "hash": new_hash,
        "cleaned_md_path": md_path,
    }
    if existing_tags:
        new_metadata["tags"] = existing_tags

    vectorstore.add_texts(
        texts=[truncated_content],
        ids=[new_hash],
        metadatas=[new_metadata],
    )
    invalidate_cache()
    return new_hash


def delete_chunk(chunk_id: str) -> bool:
    vectorstore = init_chroma()
    results = vectorstore.get(ids=[chunk_id])
    if not results["ids"]:
        return False
    _update_metadata(vectorstore, [chunk_id], [{"status": "deprecated"}])
    invalidate_cache()
    return True


def delete_document(doc_name: str) -> int:
    doc_chunks = get_all_chunks(status_filter="active", sources=[doc_name])
    count = 0
    for chunk in doc_chunks:
        delete_chunk(chunk["chunk_id"])
        count += 1
    invalidate_cache()
    return count


def restore_chunk(chunk_id: str) -> bool:
    vectorstore = init_chroma()
    results = vectorstore.get(ids=[chunk_id], include=["metadatas"])
    if not results["ids"]:
        return False
    meta = results["metadatas"][0]
    if meta.get("status") != "deprecated":
        return False
    _update_metadata(vectorstore, [chunk_id], [{"status": "active"}])
    invalidate_cache()
    return True


def restore_document(doc_name: str) -> int:
    doc_chunks = get_all_chunks(status_filter="deprecated", sources=[doc_name])
    count = 0
    for chunk in doc_chunks:
        restore_chunk(chunk["chunk_id"])
        count += 1
    invalidate_cache()
    return count


def update_document_tags(doc_name: str, tags: list[str]) -> int:
    doc_chunks = get_all_chunks(status_filter=None, sources=[doc_name])
    vectorstore = init_chroma()
    count = 0
    for chunk in doc_chunks:
        metadata_update = _clean_metadata({"tags": tags})
        if metadata_update:
            _update_metadata(vectorstore, [chunk["chunk_id"]], [metadata_update])
        count += 1
    invalidate_cache()
    return count


def update_chunk_tags(chunk_id: str, tags: list[str]) -> bool:
    vectorstore = init_chroma()
    results = vectorstore.get(ids=[chunk_id], include=["metadatas"])
    if not results["ids"]:
        return False
    metadata_update = _clean_metadata({"tags": tags})
    if metadata_update:
        _update_metadata(vectorstore, [chunk_id], [metadata_update])
    invalidate_cache()
    return True


def get_document_stats(doc_name: str) -> dict:
    doc_chunks = get_all_chunks(status_filter=None, sources=[doc_name])
    active = [c for c in doc_chunks if c["metadata"].get("status") == "active"]
    deprecated = [c for c in doc_chunks if c["metadata"].get("status") == "deprecated"]
    versions = set(c["metadata"].get("version", 1) for c in active)

    return {
        "doc_name": doc_name,
        "total_chunks": len(doc_chunks),
        "active_chunks": len(active),
        "deprecated_chunks": len(deprecated),
        "versions": sorted(list(versions)),
        "tags": list(set(t for c in active for t in c["metadata"].get("tags", []))),
    }


def rebuild_vectorstore():
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    vectorstore = init_chroma()
    cleaned_path = Path(CLEANED_DIR)
    if not cleaned_path.exists():
        return

    from splitter import compute_hash_id

    for md_file in cleaned_path.glob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        truncated_content = _truncate_content(content)
        chunk_id = compute_hash_id(content)

        title = ""
        if content.startswith("# "):
            first_line = content.split("\n")[0]
            title = first_line[2:].strip()

        source = md_file.stem.split("_")[1] if "_" in md_file.stem else md_file.stem

        metadata = {
            "source": source,
            "title": title,
            "version": 1,
            "status": "active",
            "created_at": datetime.now().strftime("%Y-%m-%d"),
            "updated_at": datetime.now().strftime("%Y-%m-%d"),
            "hash": chunk_id,
            "cleaned_md_path": str(md_file),
        }

        vectorstore.add_texts(
            texts=[truncated_content],
            ids=[chunk_id],
            metadatas=[metadata],
        )
    invalidate_cache()