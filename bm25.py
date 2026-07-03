"""
纯 Python BM25 全文检索实现。
- 中文：字符二元组（bigram）分词
- 英文/数字：原词保留
- 无外部依赖
"""
import math
import re
from collections import Counter

# BM25 参数
K1 = 1.5  # 词频饱和参数
B = 0.75  # 长度归一化参数


def tokenize(text: str) -> list[str]:
    """将文本分词：中文拆字符二元组，英文/数字保留原词"""
    tokens = []
    # 分离中英文/数字片段
    parts = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z0-9]+', text.lower())
    for part in parts:
        if re.match(r'^[\u4e00-\u9fff]+$', part):
            # 中文：字符二元组
            if len(part) == 1:
                tokens.append(part)
            else:
                for i in range(len(part) - 1):
                    tokens.append(part[i:i+2])
                # 也保留单字（提升短查询的匹配能力）
                for ch in part:
                    tokens.append(ch)
        else:
            # 英文/数字：原词
            tokens.append(part)
    return tokens


class BM25Index:
    """BM25 索引：构建后可用于检索"""

    def __init__(self):
        self.doc_ids: list[str] = []          # 文档 ID 列表
        self.doc_texts: list[dict] = None     # 原始文档（懒加载）
        self.doc_lengths: list[int] = []      # 每篇文档的 token 数
        self.avgdl: float = 0.0              # 平均文档长度
        self.token_doc_freq: dict[str, int] = {}  # token → 包含该 token 的文档数
        self.token_postings: dict[str, list[tuple[int, int]]] = {}  # token → [(doc_idx, tf), ...]
        self.N: int = 0                       # 文档总数
        self._built = False

    def build(self, documents: list[dict]):
        """
        从文档列表构建 BM25 索引。
        documents: [{"chunk_id": str, "content": str, ...}, ...]
        """
        self.doc_ids = []
        self.doc_texts = documents
        self.doc_lengths = []
        self.token_doc_freq = {}
        self.token_postings = {}

        for doc_idx, doc in enumerate(documents):
            content = doc.get("content", "")
            tokens = tokenize(content)
            self.doc_ids.append(doc["chunk_id"])
            self.doc_lengths.append(len(tokens))

            tf_counter = Counter(tokens)
            for token, tf in tf_counter.items():
                if token not in self.token_postings:
                    self.token_postings[token] = []
                    self.token_doc_freq[token] = 0
                self.token_postings[token].append((doc_idx, tf))
                self.token_doc_freq[token] += 1

        self.N = len(documents)
        self.avgdl = sum(self.doc_lengths) / self.N if self.N > 0 else 0
        self._built = True

    def idf(self, token: str) -> float:
        """计算 token 的 IDF"""
        n = self.token_doc_freq.get(token, 0)
        if n == 0:
            return 0.0
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """
        检索与 query 最相关的 top_k 个文档。
        返回 [(doc_idx, score), ...]
        """
        if not self._built or self.N == 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        # 去重 + 去 IDF=0 的 token
        unique_tokens = list(set(query_tokens))
        token_idfs = {}
        for t in unique_tokens:
            idf_val = self.idf(t)
            if idf_val > 0:
                token_idfs[t] = idf_val

        if not token_idfs:
            return []

        # 计算每个文档的 BM25 得分
        scores = {}
        for token, idf_val in token_idfs.items():
            postings = self.token_postings.get(token, [])
            for doc_idx, tf in postings:
                doc_len = self.doc_lengths[doc_idx]
                # BM25 公式
                numerator = tf * (K1 + 1)
                denominator = tf + K1 * (1 - B + B * doc_len / self.avgdl)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf_val * numerator / denominator

        # 按得分排序
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def search_with_content(self, query: str, top_k: int = 10) -> list[dict]:
        """检索并返回原始文档内容"""
        results = self.search(query, top_k)
        output = []
        for doc_idx, score in results:
            doc = dict(self.doc_texts[doc_idx])
            doc["bm25_score"] = round(score, 4)
            output.append(doc)
        return output
