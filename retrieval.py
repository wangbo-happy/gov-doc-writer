import os
import warnings
import threading
import time
from langchain_ollama import OllamaEmbeddings
from config_loader import get_current_model
from db import init_chroma

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=UserWarning, module="FlagEmbedding")

_embedding_instance = None
_reranker_instance = None
_reranker_loading_thread = None  # 在途加载线程（非阻塞）
_reranker_load_error = False


def clear_reranker():
    global _reranker_instance, _reranker_loading_thread, _reranker_load_error
    if _reranker_instance is not None:
        del _reranker_instance
        _reranker_instance = None
    _reranker_loading_thread = None
    _reranker_load_error = False
    try:
        import gc
        gc.collect()
    except Exception:
        pass


def get_embedding():
    global _embedding_instance
    if _embedding_instance is None:
        _embedding_instance = OllamaEmbeddings(model=get_current_model("embedding"))
    return _embedding_instance


def _load_reranker_background(path: str):
    """后台懒加载 reranker —— 不阻塞主线程"""
    global _reranker_instance, _reranker_load_error, _reranker_loading_thread
    try:
        from FlagEmbedding import FlagReranker
        inst = FlagReranker(path, use_fp16=False)
        _reranker_instance = inst
    except Exception as e:
        _reranker_load_error = True
        print(f"[WARN] Reranker 加载失败: {e}。已临时关闭重排序。")
    finally:
        _reranker_loading_thread = None


def get_reranker(force_blocking: bool = False, timeout_sec: int = 2):
    """
    返回 Reranker 实例；默认**不阻塞主线程**。
    - 首次调用：立即启动后台线程加载，当前请求降级按原始分数排序。
    - 下次请求：如已加载则返回实例；如仍加载中返回 None（降级）。
    - force_blocking=True 时才会阻塞 timeout_sec。
    """
    global _reranker_instance, _reranker_loading_thread, _reranker_load_error

    # ⚠️ 熔断开关：Streamlit 主进程加载 torch/FlagEmbedding 会触发
    # ntdll.dll 堆损坏（异常代码 0xc000071c），导致整个进程崩溃。
    # 主进程设置 WRITER_NO_RERANKER=1 即可彻底跳过 reranker（降级为纯向量排序），
    # 从根上避免崩溃。子进程若需 reranker 不设置该变量即可。
    if os.environ.get("WRITER_NO_RERANKER", "").strip() in ("1", "true", "True"):
        return None

    if _reranker_instance is not None:
        return _reranker_instance
    if _reranker_load_error:
        return None

    # 已有在途线程：说明上一轮请求已触发后台加载，直接返回 None（当前这轮降级）
    if _reranker_loading_thread is not None and _reranker_loading_thread.is_alive():
        return None

    # 首次：启动后台加载
    reranker_path = get_current_model("reranker")
    t = threading.Thread(target=_load_reranker_background, args=(reranker_path,), daemon=True)
    t.start()
    _reranker_loading_thread = t

    if force_blocking:
        # 仅在写作等允许阻塞的路径使用
        t.join(timeout_sec)
        if _reranker_instance is not None:
            return _reranker_instance
        return None
    return None


class Retriever:
    def __init__(self):
        self.embedding = get_embedding()
        self.vectorstore = init_chroma()

    def retrieve(self, query: str, top_k: int = 10, version_filter: int = None, source_filter: list[str] = None) -> list[dict]:
        where_conditions = [{"status": "active"}]
        if version_filter is not None:
            where_conditions.append({"version": version_filter})
        if source_filter:
            where_conditions.append({"source": {"$in": source_filter}})

        where_filter = (
            {"$and": where_conditions} if len(where_conditions) > 1 else where_conditions[0]
        )

        results = self.vectorstore.similarity_search_with_score(
            query,
            k=top_k,
            filter=where_filter,
        )
        # ChromaDB 返回距离（越小越相关），归一化为 0-1 相似度（越大越相关）
        docs = []
        scores = [s for _, s in results]
        if scores:
            min_s, max_s = min(scores), max(scores)
            range_s = max_s - min_s
        else:
            min_s, max_s, range_s = 0, 1, 1

        for doc, score in results:
            if range_s > 0:
                sim = round(1.0 - (score - min_s) / range_s, 4)
            else:
                sim = 1.0
            docs.append({
                "chunk_id": doc.metadata.get("hash"),
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": sim,
            })
        return docs

    def rerank(self, query: str, docs: list[str]) -> list[tuple[str, float]]:
        reranker = get_reranker()
        if reranker is None:
            return [(doc, 1.0) for doc in docs]
        pairs = [[query, doc] for doc in docs]
        scores = reranker.compute_score(pairs)
        if isinstance(scores, (int, float)):
            scores = [scores]
        scored_docs = list(zip(docs, scores))
        return sorted(scored_docs, key=lambda x: x[1], reverse=True)

    def retrieve_and_rerank(
        self, query: str, top_k: int = 10, top_n: int = 4, version_filter: int = None, source_filter: list[str] = None
    ) -> list[dict]:
        try:
            results = self.retrieve(query, top_k, version_filter=version_filter, source_filter=source_filter)
        except Exception as e:
            print(f"检索失败: {e}")
            return []

        if not results:
            return []

        reranker = get_reranker()
        if reranker is None:
            for r in results:
                r["rerank_score"] = r["score"]
            return results[:top_n]

        docs = [r["content"] for r in results]
        try:
            reranked = self.rerank(query, docs)
        except Exception as e:
            print(f"重排序失败: {e}")
            for r in results:
                r["rerank_score"] = r["score"]
            return results[:top_n]

        final_docs = []
        for doc, score in reranked[:top_n]:
            original = next((r for r in results if r["content"] == doc), None)
            if original:
                original["rerank_score"] = score
                final_docs.append(original)
        return final_docs


# 模块级 BM25 缓存：避免每次 HybridRetriever 都重建索引
_BM25_CACHE = None
_BM25_CACHE_KEY = None


def invalidate_bm25_cache():
    """文档变动后调用，强制下次重建 BM25 索引"""
    global _BM25_CACHE, _BM25_CACHE_KEY
    _BM25_CACHE = None
    _BM25_CACHE_KEY = None


class HybridRetriever(Retriever):
    """向量 + BM25 混合检索器"""

    def __init__(self):
        super().__init__()
        self.bm25 = None

    def _ensure_bm25(self, source_filter: list[str] = None):
        """确保 BM25 索引已构建（按需懒加载 + 全局缓存，**不阻塞主线程**）"""
        global _BM25_CACHE, _BM25_CACHE_KEY
        cache_key = ("default" if source_filter is None else tuple(sorted(source_filter)))
        if _BM25_CACHE is not None and _BM25_CACHE_KEY == cache_key:
            self.bm25 = _BM25_CACHE
            return

        try:
            from db import get_all_chunks
            from bm25 import BM25Index
            chunks = get_all_chunks(status_filter="active", sources=source_filter)
            self.bm25 = BM25Index()
            if chunks:
                self.bm25.build(chunks)
            _BM25_CACHE = self.bm25
            _BM25_CACHE_KEY = cache_key
        except Exception as e:
            print(f"[WARN] BM25 索引构建失败: {e}")
            self.bm25 = BM25Index()

    def _normalize_scores(self, scored: list[dict], score_key: str) -> list[dict]:
        if not scored:
            return scored
        scores = [s.get(score_key, 0) for s in scored]
        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            for s in scored:
                s[score_key] = 1.0
            return scored
        for s in scored:
            s[score_key] = (s.get(score_key, 0) - min_s) / (max_s - min_s)
        return scored

    def retrieve_hybrid(
        self, query: str, top_k: int = 10, top_n: int = 4,
        version_filter: int = None, source_filter: list[str] = None,
        alpha: float = 0.6,
    ) -> list[dict]:
        vector_results = self.retrieve(query, top_k, version_filter, source_filter)
        if not vector_results:
            return []

        self._ensure_bm25(source_filter)
        bm25_results = self.bm25.search_with_content(query, top_k=top_k) if self.bm25 else []
        bm25_map = {r["chunk_id"]: r["bm25_score"] for r in bm25_results}

        hybrid_pool = {}
        for r in vector_results:
            cid = r["chunk_id"]
            hybrid_pool[cid] = {
                "chunk_id": cid,
                "content": r["content"],
                "metadata": r["metadata"],
                "vector_score": r["score"],
                "bm25_score": bm25_map.get(cid, 0.0),
            }
        for r in bm25_results:
            cid = r["chunk_id"]
            if cid not in hybrid_pool:
                hybrid_pool[cid] = {
                    "chunk_id": cid,
                    "content": r["content"],
                    "metadata": r.get("metadata", {}),
                    "vector_score": 0.0,
                    "bm25_score": r["bm25_score"],
                }

        candidates = list(hybrid_pool.values())
        self._normalize_scores(candidates, "vector_score")
        self._normalize_scores(candidates, "bm25_score")
        for c in candidates:
            c["hybrid_score"] = round(
                alpha * c["vector_score"] + (1 - alpha) * c["bm25_score"], 4
            )
        candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return candidates[:top_n]

    def retrieve_and_rerank(
        self, query: str, top_k: int = 10, top_n: int = 4,
        version_filter: int = None, source_filter: list[str] = None,
        hybrid: bool = False, alpha: float = 0.6,
    ) -> list[dict]:
        if hybrid:
            results = self.retrieve_hybrid(
                query, top_k, top_k * 3,
                version_filter, source_filter, alpha,
            )
        else:
            return super().retrieve_and_rerank(
                query, top_k, top_n, version_filter, source_filter,
            )

        if not results:
            return []

        reranker = get_reranker()
        if reranker is None:
            for r in results:
                r["rerank_score"] = r.get("hybrid_score", r.get("score", 0))
                r["retrieval_mode"] = "hybrid"
            return results[:top_n]

        docs = [r["content"] for r in results]
        try:
            reranked = self.rerank(query, docs)
        except Exception as e:
            print(f"重排序失败: {e}")
            for r in results:
                r["rerank_score"] = r.get("hybrid_score", r.get("score", 0))
                r["retrieval_mode"] = "hybrid"
            return results[:top_n]

        final_docs = []
        for doc, score in reranked[:top_n]:
            original = next((r for r in results if r["content"] == doc), None)
            if original:
                original["rerank_score"] = score
                original["retrieval_mode"] = "hybrid"
                final_docs.append(original)
        return final_docs