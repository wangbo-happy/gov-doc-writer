import sys
sys.stdout.reconfigure(encoding="utf-8")

import pytest
from retrieval import Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def test_embed_text_returns_vector(retriever):
    vec = retriever.embed_text("测试文本")
    assert isinstance(vec, list)
    assert len(vec) > 0
    assert all(isinstance(x, float) for x in vec)


def test_rerank_effectiveness(retriever):
    query = "2025 年 GDP 增长目标是多少？"
    docs = [
        "市政府 2025 年 GDP 增长目标为 6%",
        "智慧城市是指利用信息技术...",
        "市政府办公地址在人民路...",
    ]

    reranked = retriever.rerank(query, docs)

    assert len(reranked) == 3
    assert "GDP 增长目标" in reranked[0][0]
    assert reranked[0][1] >= reranked[1][1]


def test_rerank_single_doc(retriever):
    query = "测试查询"
    docs = ["单条测试文档"]
    reranked = retriever.rerank(query, docs)
    assert len(reranked) == 1
    assert reranked[0][0] == "单条测试文档"
