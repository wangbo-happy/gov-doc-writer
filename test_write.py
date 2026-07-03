import sys
sys.stdout.reconfigure(encoding='utf-8')

from db import get_documents_by_tags, get_all_chunks

print("=== 完整测试 ===")

# 1. 获取文秘工作标签的文档
docs = get_documents_by_tags(['文秘工作'])
doc_names = [d['doc_name'] for d in docs]
print(f"文秘工作文档: {doc_names}")

# 2. 获取这些文档的chunks
all_chunks = get_all_chunks(status_filter="active")
doc_chunks = [c for c in all_chunks if c['metadata'].get('source') in doc_names]
print(f"可用chunks: {len(doc_chunks)}")

# 3. 检索
from retrieval import Retriever
retriever = Retriever()
query_chunks = retriever.retrieve_and_rerank(
    query="如何写好调研类文章",
    top_k=10,
    top_n=5,
    source_filter=doc_names,
)
print(f"检索到 {len(query_chunks)} 个相关章节")

# 4. 构建context
from writer import ArticleWriter
writer = ArticleWriter()

context_parts = []
for c in query_chunks:
    src = c['metadata'].get('source', '')
    ver = c['metadata'].get('version', 1)
    content = c['content'][:800]
    context_parts.append(f"【来源：{src}，版本：{ver}】\n{content}")

context = "\n\n---\n\n".join(context_parts)
print(f"Context长度: {len(context)} 字符")

# 5. 生成prompt
prompt = writer.build_writing_prompt(
    topic="如何写好调研类文章",
    article_type="工作总结",
    context=context,
    writing_style="论述充分",
)
print(f"Prompt长度: {len(prompt)} 字符")

# 6. 生成文章
print("\n开始生成文章（约30-60秒）...")
try:
    article = writer.generate(prompt)
    print(f"\n生成成功! 文章长度: {len(article)} 字符")
    print("\n" + "="*50)
    print("文章内容（前500字）:")
    print("="*50)
    print(article[:500])
except Exception as e:
    print(f"生成失败: {e}")
    import traceback
    traceback.print_exc()
