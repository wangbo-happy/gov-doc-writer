# 公文知识库系统

基于 Qwen3-8B / ChromaDB 的公文写作辅助系统。

## 功能

- **文档入库** — 上传 .txt/.md/.docx 文档，自动清洗、结构化切分
- **知识库管理** — 管理切分后的章节，支持编辑、版本追溯、弃用恢复
- **写文章** — 基于知识库检索相关章节，引用来源生成公文
- **文章历史** — 浏览和下载历史生成的文章

## 技术栈

- **前端** — Streamlit
- **向量库** — ChromaDB + bge-m3 Embedding
- **精排** — bge-reranker-base
- **LLM** — Ollama + Qwen3-8B
- **混合检索** — 向量检索 + BM25 关键词

## 启动

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
