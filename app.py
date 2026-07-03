import time
import os

# ⚠️ 关键熔断：Streamlit 主进程绝不加载 torch/FlagEmbedding。
# 实测在当前 Windows 环境，主进程 import FlagEmbedding(底层 torch 2.4.1+cu121)
# 会触发 ntdll.dll 堆损坏(异常 0xc000071c)，整个 python.exe 崩溃退出，
# 导致页面 "Connection error"、后台 .bat 弹出 pause。
# 设置此开关后，retrieval.get_reranker() 会直接返回 None，
# 检索降级为纯向量排序，主进程从此不碰 torch，崩溃从根上消除。
os.environ["WRITER_NO_RERANKER"] = "1"

import streamlit as st
import yaml
from splitter import process_document, read_uploaded_file
from config_loader import get_split_config, load_config, CONFIG_PATH
from db import (
    save_chunk, save_chunks_batch, get_all_chunks, get_chunk,
    update_chunk, delete_chunk, restore_chunk,
    get_documents, get_documents_by_tags, get_all_tags,
    update_document_tags, update_chunk_tags,
    delete_document, restore_document,
)
from writer import (
    save_article, get_articles, delete_article,
    spawn_generation, check_generation_result,
)

st.set_page_config(page_title="公文知识库系统", layout="wide")
st.title("公文知识库系统")

# Ollama 连接检查 — 只在首次执行，结果存入 session_state
from writer import _ollama_generate
if "_ollama_ok" not in st.session_state:
    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        models = r.json().get("models", [])
        st.session_state["_ollama_ok"] = True
        st.session_state["_ollama_models"] = [m["name"] for m in models]
        st.session_state["_ollama_model_count"] = len(models)
    except Exception:
        st.session_state["_ollama_ok"] = False
        st.session_state["_ollama_models"] = []
        st.session_state["_ollama_model_count"] = 0

if st.session_state["_ollama_ok"]:
    st.sidebar.success(f"✅ Ollama 已连接（{st.session_state['_ollama_model_count']} 个模型）")
else:
    st.sidebar.error("❌ Ollama 未连接，写作功能不可用")

st.sidebar.title("导航")
page = st.sidebar.radio(
    "选择功能",
    ["📄 文档入库", "📚 知识库管理", "🏷️ 标签管理", "⚙️ 模型配置", "✍️ 写文章", "🔬 版本验证", "📜 文章历史"],
)

ITEMS_PER_PAGE = 15


def render_doc_table(documents, key_prefix, show_checkbox=False, checkbox_key=None):
    if not documents:
        st.info("没有文档")
        return [], documents

    sort_by = st.radio(
        "排序方式",
        options=["created_at", "doc_name", "total_chars"],
        format_func=lambda x: {"doc_name": "按文档名称", "created_at": "按录入时间", "total_chars": "按文档大小"}[x],
        horizontal=True,
        key=f"{key_prefix}_sort",
        index=0,
    )
    reverse = st.checkbox("降序", value=True, key=f"{key_prefix}_reverse")
    sorted_docs = sorted(documents, key=lambda x: x.get(sort_by, ""), reverse=reverse)

    total = len(sorted_docs)
    total_pages = (total + ITEMS_PER_PAGE - 1) // ITEMS_PER_PAGE

    if f"{key_prefix}_page" not in st.session_state:
        st.session_state[f"{key_prefix}_page"] = 1

    col_info, col_page = st.columns([2, 1])
    with col_info:
        st.markdown(f"共 **{total}** 个文档，**{total_pages}** 页")
    with col_page:
        page_num = st.number_input(
            "页码",
            min_value=1,
            max_value=max(total_pages, 1),
            value=st.session_state[f"{key_prefix}_page"],
            key=f"{key_prefix}_page_input",
        )
        st.session_state[f"{key_prefix}_page"] = page_num

    start_idx = (page_num - 1) * ITEMS_PER_PAGE
    end_idx = min(start_idx + ITEMS_PER_PAGE, total)
    page_docs = sorted_docs[start_idx:end_idx]

    selected_list = []
    select_all = False
    if show_checkbox:
        select_all_prev_key = f"{key_prefix}_select_all_prev"
        select_all_old = st.session_state.get(select_all_prev_key, False)
        select_all = st.checkbox("全选当前页", key=f"{key_prefix}_select_all")

        # 当全选状态发生变化时，同步所有当前页文档的复选框状态
        if select_all != select_all_old:
            for doc in page_docs:
                chk_key = f"{key_prefix}_chk_{doc['doc_name']}"
                st.session_state[chk_key] = select_all

        # 记录当前全选状态供下次对比
        st.session_state[select_all_prev_key] = select_all

    header_cols = st.columns([3, 2, 1])
    with header_cols[0]:
        st.markdown("**文档名称**")
    with header_cols[1]:
        st.markdown("**录入时间**")
    with header_cols[2]:
        st.markdown("**文档大小**")

    for doc in page_docs:
        doc_name = doc["doc_name"]
        created_at = doc.get("created_at", "N/A")
        total_chars = doc.get("total_chars", 0)
        tags = doc.get("tags", [])
        tags_str = f" `{', '.join(tags[:2])}`" if tags else ""

        if show_checkbox:
            is_checked = st.checkbox(
                f"{doc_name[:30]}{'...' if len(doc_name) > 30 else ''}",
                value=select_all,
                key=f"{key_prefix}_chk_{doc_name}",
            )
        else:
            is_checked = False

        col1, col2, col3 = st.columns([3, 2, 1])
        with col1:
            st.markdown(f"{doc_name[:35]}{'...' if len(doc_name) > 35 else ''}{tags_str}")
        with col2:
            st.markdown(f"{created_at}")
        with col3:
            st.markdown(f"{total_chars} 字")

        if is_checked:
            selected_list.append(doc)

    return selected_list, sorted_docs


if page == "📄 文档入库":
    st.header("📄 文档入库")
    st.markdown("上传公文文档（支持 .txt / .md / .docx / .doc），系统将自动清洗并结构化切分。")

    uploaded_files = st.file_uploader(
        "选择文件（支持多选）",
        type=["txt", "md", "docx", "doc"],
        accept_multiple_files=True,
        help="支持纯文本和Word文档格式，可一次上传多个文件",
    )

    st.markdown("---")
    st.subheader("⚙️ 切分设置")

    col_marker, col_max, col_min = st.columns(3)
    with col_marker:
        _default_markers = get_split_config("custom_markers", ["****"])
        _default_marker = _default_markers[0] if _default_markers else "****"
        custom_marker = st.text_input(
            "自定义分隔符",
            value=_default_marker,
            placeholder="例如：**** 或 ========== 或 ————",
            help="导入文档时，遇到此分隔符会自动切分为新章节。也可在编辑章节时手动插入此分隔符进行拆分。",
        )
    with col_max:
        _default_max_len = get_split_config("max_section_length", 1200)
        max_section_len = st.number_input(
            "最大章节长度（字）",
            min_value=100,
            max_value=10000,
            value=_default_max_len,
            step=100,
            help="超过此长度的章节将按句子边界自动切分",
        )
    with col_min:
        _default_min_len = get_split_config("min_section_length", 300)
        min_section_len = st.number_input(
            "最小章节长度（字）",
            min_value=0,
            max_value=5000,
            value=_default_min_len,
            step=50,
            help="低于此长度的章节将自动合并到下一章节",
        )

    _default_ctx = get_split_config("max_context_chars", 32000)
    max_ctx_chars = st.number_input(
        "参考章节字数上限",
        min_value=4000,
        max_value=128000,
        value=_default_ctx,
        step=2000,
        help="写入文章时，传递给模型的参考章节总字数上限。调大可容纳更多章节，但需模型支持长上下文。Qwen3-8B 建议不超过 32000。",
    )

    with st.expander("🧠 智能切分规则", expanded=False):
        st.caption("当文档没有编号标题时，系统会用以下规则自动识别无编号标题。")
        _rules = get_split_config("smart_rules", {})
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            smart_max_title = st.number_input(
                "标题最大长度（字）",
                min_value=10,
                max_value=200,
                value=_rules.get("max_title_length", 50),
                help="超过此长度的行不视为标题",
            )
            smart_exclude_body = st.checkbox(
                "排除正文起始词",
                value=_rules.get("exclude_body_starters", True),
                help='以"的、了、在、是"等开头的行不视为标题',
            )
        with col_r2:
            smart_min_title = st.number_input(
                "标题最小长度（字）",
                min_value=1,
                max_value=20,
                value=_rules.get("min_title_length", 3),
                help="低于此长度的行不视为标题",
            )
            smart_exclude_numbered = st.checkbox(
                "排除数字序号行",
                value=_rules.get("exclude_numbered_lines", True),
                help="以数字/括号开头的行不视为标题",
            )
        smart_exclude_comma = st.checkbox(
            "排除逗号结尾行",
            value=_rules.get("exclude_comma_endings", True),
            help="以逗号/顿号/分号结尾的行不视为标题",
        )

    # 保存所有切分设置到 config.yaml（仅在值变化时写入）
    cfg = load_config()
    split_cfg = cfg.setdefault("split", {})
    new_split = {
        "custom_markers": [custom_marker] if custom_marker else ["****"],
        "max_section_length": max_section_len,
        "min_section_length": min_section_len,
        "max_context_chars": max_ctx_chars,
        "smart_rules": {
            "max_title_length": smart_max_title,
            "min_title_length": smart_min_title,
            "exclude_body_starters": smart_exclude_body,
            "exclude_numbered_lines": smart_exclude_numbered,
            "exclude_comma_endings": smart_exclude_comma,
        },
    }
    if split_cfg != new_split:
        split_cfg.update(new_split)
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)
            try:
                st.cache_data.clear()
            except Exception:
                pass
        except Exception:
            pass

    if uploaded_files:
        if "upload_sections" not in st.session_state or st.session_state.get("upload_files_hash") != [f.name for f in uploaded_files]:
            all_sections = {}
            for uploaded_file in uploaded_files:
                with st.spinner(f"正在读取 {uploaded_file.name}..."):
                    raw_text = read_uploaded_file(uploaded_file)
                source = uploaded_file.name.rsplit(".", 1)[0]
                with st.spinner(f"正在清洗与切分 {source}..."):
                    sections = process_document(raw_text, source=source)
                all_sections[source] = sections
            st.session_state["upload_sections"] = all_sections
            st.session_state["upload_files_hash"] = [f.name for f in uploaded_files]
        else:
            all_sections = st.session_state["upload_sections"]

        total_sections = sum(len(s) for s in all_sections.values())
        st.success(f"切分完成，共 {len(uploaded_files)} 个文档，{total_sections} 个章节")

        existing_tags = [t["name"] for t in get_all_tags()]
        selected_tags = st.multiselect(
            "为这些文档添加标签（可选）",
            options=existing_tags,
            key="upload_tags",
        )
        new_tag = st.text_input("或输入新标签（多个用逗号分隔）", key="new_tag_input")
        if new_tag:
            for tag in new_tag.split(","):
                tag = tag.strip()
                if tag and tag not in selected_tags:
                    selected_tags.append(tag)

        st.markdown("---")

        col_left, col_right = st.columns([1, 2])

        with col_left:
            st.subheader("文档列表")
            doc_names = list(all_sections.keys())
            selected_doc = st.radio(
                "选择文档查看章节",
                options=doc_names,
                key="upload_doc_select",
            )

            st.markdown("---")
            all_selected_count = 0
            all_selected_data = []
            for doc_name, sections in all_sections.items():
                for i, section in enumerate(sections):
                    if st.checkbox(
                        f"{doc_name[:15]}... | {section['title'][:20] if section['title'] else '无标题'}",
                        value=True,
                        key=f"sel_{doc_name}_{i}",
                    ):
                        all_selected_count += 1
                        all_selected_data.append((doc_name, section))

            st.info(f"已选中 {all_selected_count} 个章节")

            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("📥 入库选中章节", use_container_width=True):
                    success_names = []
                    fail_list = []
                    for doc_name, section in all_selected_data:
                        try:
                            save_chunk(section, tags=selected_tags)
                            title = section.get("title", "")
                            success_names.append(f"{doc_name}/{title[:15]}" if title else doc_name)
                        except Exception as e:
                            title = section.get("title", "")
                            fail_list.append(f"{doc_name}/{title[:15]}: {e}" if title else f"{doc_name}: {e}")
                    if success_names:
                        st.toast(f"✅ 入库成功 {len(success_names)} 个: {', '.join(success_names[:5])}{'...' if len(success_names) > 5 else ''}", icon="✅")
                    if fail_list:
                        st.error(f"❌ 入库失败 {len(fail_list)} 个:\n" + "\n".join(fail_list))
                    if not fail_list:
                        st.rerun()
            with col_b:
                if st.button("📥 入库全部", use_container_width=True):
                    success_names = []
                    fail_list = []
                    for doc_name, sections in all_sections.items():
                        for section in sections:
                            try:
                                save_chunk(section, tags=selected_tags)
                                title = section.get("title", "")
                                success_names.append(f"{doc_name}/{title[:15]}" if title else doc_name)
                            except Exception as e:
                                title = section.get("title", "")
                                fail_list.append(f"{doc_name}/{title[:15]}: {e}" if title else f"{doc_name}: {e}")
                    if success_names:
                        st.toast(f"✅ 入库成功 {len(success_names)} 个: {', '.join(success_names[:5])}{'...' if len(success_names) > 5 else ''}", icon="✅")
                    if fail_list:
                        st.error(f"❌ 入库失败 {len(fail_list)} 个:\n" + "\n".join(fail_list))
                    if not fail_list:
                        st.rerun()

        with col_right:
            if selected_doc:
                st.subheader(f"📄 {selected_doc}")
                sections = all_sections[selected_doc]

                METHOD_LABELS = {
                    "marker": "📌 标记切分",
                    "structure": "🔤 结构切分",
                    "smart": "🧠 智能切分",
                    "fallback": "📝 句子兜底",
                }

                for i, section in enumerate(sections):
                    method = section.get("split_method", "structure")
                    method_label = METHOD_LABELS.get(method, method)
                    is_splitting = st.session_state.get(f"split_editing_{selected_doc}_{i}", False)

                    with st.container():
                        col_t, col_m, col_l = st.columns([4, 1, 1])
                        with col_t:
                            new_title = st.text_input(
                                "标题",
                                value=section.get("title", ""),
                                key=f"title_{selected_doc}_{i}",
                                label_visibility="collapsed",
                                placeholder="章节标题",
                            )
                            if new_title != section.get("title", ""):
                                all_sections[selected_doc][i]["title"] = new_title
                        with col_m:
                            st.caption(f"{len(section['content'])} 字")
                        with col_l:
                            st.caption(method_label)

                        if is_splitting:
                            st.info(f"请在需要拆分的位置输入分隔符 `{custom_marker}`，然后点击「✅ 执行拆分」")
                            edit_content = st.text_area(
                                "内容（可编辑）",
                                value=section["content"],
                                height=250,
                                key=f"edit_content_{selected_doc}_{i}",
                            )
                            col_exec, col_save_c, col_cancel = st.columns([1, 1, 1])
                            with col_exec:
                                if st.button("✅ 执行拆分", key=f"exec_split_{selected_doc}_{i}", use_container_width=True):
                                    if custom_marker and custom_marker in edit_content:
                                        parts = edit_content.split(custom_marker)
                                        title = section.get("title", "")
                                        new_sections = []
                                        for pi, part in enumerate(parts):
                                            stripped = part.strip()
                                            if stripped:
                                                suffix = f" (第{pi+1}部分)" if len(parts) > 1 else ""
                                                new_sections.append({
                                                    "title": f"{title}{suffix}" if title else f"段落{pi+1}",
                                                    "content": stripped,
                                                    "split_method": "manual",
                                                })
                                        if new_sections:
                                            all_sections[selected_doc] = (
                                                all_sections[selected_doc][:i] + new_sections + all_sections[selected_doc][i + 1:]
                                            )
                                        del st.session_state[f"split_editing_{selected_doc}_{i}"]
                                        st.toast(f"已拆分为 {len(new_sections)} 个章节", icon="✂️")
                                        st.rerun()
                                    else:
                                        st.warning(f"未找到分隔符「{custom_marker}」，请在内容中插入分隔符后再执行拆分")
                            with col_save_c:
                                if st.button("💾 保存修改", key=f"save_edit_{selected_doc}_{i}", use_container_width=True):
                                    all_sections[selected_doc][i]["content"] = edit_content
                                    del st.session_state[f"split_editing_{selected_doc}_{i}"]
                                    st.toast("内容已保存", icon="✅")
                                    st.rerun()
                            with col_cancel:
                                if st.button("❌ 取消", key=f"cancel_split_{selected_doc}_{i}", use_container_width=True):
                                    del st.session_state[f"split_editing_{selected_doc}_{i}"]
                                    st.rerun()
                        else:
                            st.text_area(
                                "内容",
                                section["content"],
                                height=120,
                                disabled=True,
                                key=f"view_{selected_doc}_{i}",
                            )

                            col_edit, col_save_content, col_split, col_del = st.columns([1, 1, 1, 1])
                            with col_edit:
                                if st.button("✏️ 编辑", key=f"edit_{selected_doc}_{i}", use_container_width=True):
                                    st.session_state[f"split_editing_{selected_doc}_{i}"] = True
                                    st.rerun()
                            with col_save_content:
                                if st.button("✂️ 拆分", key=f"split_{selected_doc}_{i}", use_container_width=True):
                                    st.session_state[f"split_editing_{selected_doc}_{i}"] = True
                                    st.rerun()
                            with col_split:
                                if st.button("🗑️ 删除", key=f"del_section_{selected_doc}_{i}", use_container_width=True):
                                    all_sections[selected_doc].pop(i)
                                    if not all_sections[selected_doc]:
                                        del all_sections[selected_doc]
                                    st.toast("已删除", icon="🗑️")
                                    st.rerun()

                        st.markdown("---")

elif page == "📚 知识库管理":
    st.header("📚 知识库管理")

    search_query = st.text_input("🔍 搜索文档", placeholder="输入文档名称关键词...")

    all_tags = [t["name"] for t in get_all_tags()]
    selected_filter_tags = st.multiselect(
        "按标签筛选",
        options=all_tags,
        key="filter_tags",
    )

    status_options = {"active": "✅ 已启用", "deprecated": "🚫 已弃用"}
    selected_status = st.radio(
        "筛选状态",
        options=list(status_options.keys()),
        format_func=lambda x: status_options[x],
        horizontal=True,
    )

    if selected_filter_tags:
        documents = get_documents_by_tags(selected_filter_tags)
    else:
        documents = get_documents()

    if selected_status == "deprecated":
        all_chunks = get_all_chunks(status_filter="deprecated")
        doc_map = {}
        for chunk in all_chunks:
            source = chunk["metadata"].get("source", "unknown")
            if source not in doc_map:
                doc_map[source] = []
            doc_map[source].append(chunk)
        documents = [
            {
                "doc_name": source,
                "chunk_count": len(chunks),
                "tags": list(set(t for c in chunks for t in c["metadata"].get("tags", []))),
                "created_at": chunks[0]["metadata"].get("created_at", "") if chunks else "",
                "chunks": chunks,
                "total_chars": sum(len(c.get("content", "")) for c in chunks),
            }
            for source, chunks in doc_map.items()
        ]

    if search_query:
        documents = [d for d in documents if search_query.lower() in d["doc_name"].lower()]

    if not documents:
        st.info("没有找到匹配的文档")
    else:
        col_list, col_detail = st.columns([1, 2])

        with col_list:
            st.subheader("文档列表")
            selected_docs_for_action, sorted_docs = render_doc_table(
                documents, "km", show_checkbox=True, checkbox_key="km"
            )

            st.markdown("---")
            st.info(f"已选中 {len(selected_docs_for_action)} 个文档")

            tags_to_add = st.multiselect(
                "批量添加标签",
                options=all_tags,
                key="batch_tags",
            )
            new_batch_tag = st.text_input("或输入新标签", key="new_batch_tag")
            if new_batch_tag:
                for tag in new_batch_tag.split(","):
                    tag = tag.strip()
                    if tag and tag not in tags_to_add:
                        tags_to_add.append(tag)

            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("🏷️ 批量打标签", use_container_width=True, disabled=not selected_docs_for_action or not tags_to_add):
                    try:
                        for doc in selected_docs_for_action:
                            existing = doc.get("tags", [])
                            new_tags = list(set(existing + tags_to_add))
                            update_document_tags(doc["doc_name"], new_tags)
                        st.toast(f"已为 {len(selected_docs_for_action)} 个文档添加标签", icon="🏷️")
                        st.rerun()
                    except Exception as e:
                        st.error(f"操作失败: {e}")
            with col_b:
                if st.button("🚫 批量删除", use_container_width=True, disabled=not selected_docs_for_action):
                    try:
                        count = 0
                        for doc in selected_docs_for_action:
                            count += delete_document(doc["doc_name"])
                        st.toast(f"已弃用 {count} 个章节", icon="🚫")
                        st.rerun()
                    except Exception as e:
                        st.error(f"操作失败: {e}")

        with col_detail:
            if selected_docs_for_action:
                st.subheader(f"选中文档详情（{len(selected_docs_for_action)} 个）")
                for doc in selected_docs_for_action:
                    with st.expander(f"📄 {doc['doc_name']}（{doc['chunk_count']} 个章节, {doc.get('total_chars', 0)} 字）", expanded=False):
                        st.markdown(f"**标签**: {', '.join(doc.get('tags', [])) or '无'}")
                        st.markdown(f"**创建时间**: {doc.get('created_at', 'N/A')}")

                        # 限制一次性显示的章节数量，避免大量 text_area 渲染导致 UI 卡顿
                        _chunks = doc.get("chunks", [])
                        _max_display = 15
                        _show_all = st.checkbox(
                            "📖 显示全部章节",
                            key=f"show_all_{doc['doc_name']}",
                            value=False,
                        )
                        _display_chunks = _chunks if _show_all else _chunks[:_max_display]

                        if not _show_all and len(_chunks) > _max_display:
                            st.info(f"仅显示前 {_max_display} 个章节（共 {len(_chunks)} 个），勾选上方可显示全部")

                        for chunk in _display_chunks:
                            meta = chunk["metadata"]
                            chunk_id = chunk["chunk_id"]
                            st.markdown(f"**{meta.get('title', '(无标题)')[:40]}** | v{meta.get('version', 1)} | {meta.get('status', '')}")
                            st.text_area(
                                "内容",
                                chunk["content"],
                                height=100,
                                disabled=True,
                                key=f"detail_{chunk_id}",
                            )

                            if selected_status == "active":
                                col1, col2 = st.columns(2)
                                with col1:
                                    new_title = st.text_input("标题", value=meta.get('title', ''), key=f"et_{chunk_id}")
                                    new_content = st.text_area("内容", value=chunk["content"], height=80, key=f"ec_{chunk_id}")
                                    if st.button("💾 保存", key=f"up_{chunk_id}"):
                                        try:
                                            update_chunk(chunk_id, new_content, new_title)
                                            st.toast("已更新", icon="✅")
                                            st.rerun()
                                        except Exception as e:
                                            st.error(f"失败: {e}")
                                with col2:
                                    if st.button("🚫 弃用", key=f"del_{chunk_id}"):
                                        try:
                                            delete_chunk(chunk_id)
                                            st.toast("已弃用", icon="🚫")
                                            st.rerun()
                                        except Exception as e:
                                            st.error(f"失败: {e}")
                            elif selected_status == "deprecated":
                                if st.button("♻️ 恢复", key=f"res_{chunk_id}"):
                                    try:
                                        restore_chunk(chunk_id)
                                        st.toast("已恢复", icon="♻️")
                                        st.rerun()
                                    except Exception as e:
                                        st.error(f"失败: {e}")
            else:
                st.info("请在左侧选择文档查看详情")

elif page == "🏷️ 标签管理":
    st.header("🏷️ 标签管理")

    all_tags = get_all_tags()

    st.subheader("创建新标签")
    new_tag_name = st.text_input("标签名称", key="new_tag_name")
    if st.button("➕ 创建标签", key="create_tag"):
        if not new_tag_name:
            st.warning("请输入标签名称")
        elif any(t["name"] == new_tag_name for t in all_tags):
            st.warning("标签已存在")
        else:
            st.toast(f"标签 `{new_tag_name}` 已创建", icon="🏷️")
            st.rerun()

    st.subheader("现有标签")
    if not all_tags:
        st.info("暂无标签")
    else:
        for tag in all_tags:
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.markdown(f"**{tag['name']}**")
            with col2:
                st.markdown(f"{tag['doc_count']} 个文档, {tag['chunk_count']} 个章节")
            with col3:
                if st.button("🗑️ 删除", key=f"del_tag_{tag['name']}"):
                    st.info("标签将在下次刷新后消失（需手动移除相关文档的标签）")

elif page == "⚙️ 模型配置":
    st.header("⚙️ 模型配置")
    st.markdown("切换模型后需重启应用，更换 Embedding 模型后建议重新向量化知识库。")

    from config_loader import get_current_model, get_candidates, save_model_config

    col_refresh, _ = st.columns([1, 4])
    with col_refresh:
        if st.button("🔄 从 Ollama 刷新模型列表", use_container_width=True):
            try:
                import requests
                r = requests.get("http://localhost:11434/api/tags", timeout=3)
                models = r.json().get("models", [])
                st.session_state["_ollama_models"] = [m["name"] for m in models]
                st.toast(f"已获取 {len(models)} 个模型", icon="🔄")
                st.rerun()
            except Exception as e:
                st.error(f"无法连接 Ollama: {e}")

    model_types = {
        "embedding": "Embedding 模型",
        "reranker": "Reranker 模型",
        "llm": "LLM 模型",
    }

    for model_type, label in model_types.items():
        st.subheader(label)
        current = get_current_model(model_type)
        candidates = get_candidates(model_type)

        ollama_models = st.session_state.get("_ollama_models", [])
        if st.session_state.get("_ollama_ok") and model_type in ("llm", "embedding"):
            merged = list(dict.fromkeys(ollama_models + candidates))
            candidates = merged

        st.markdown(f"**当前模型**: `{current}`")

        selected = st.selectbox(
            f"选择 {label}",
            options=candidates,
            index=candidates.index(current) if current in candidates else 0,
            key=f"select_{model_type}",
        )

        if st.button(f"💾 保存 {label}", key=f"save_{model_type}"):
            save_model_config(model_type, selected)
            st.success(f"{label}已更新为 `{selected}`，请重启应用生效。")

    st.markdown("---")
    st.subheader("🔄 重新向量化知识库")
    st.warning("更换 Embedding 模型后，建议执行此操作。将清空 ChromaDB 并用新模型重新生成向量。")

    if st.button("🔄 开始重新向量化"):
        from db import rebuild_vectorstore
        with st.spinner("正在重新向量化知识库..."):
            rebuild_vectorstore()
        st.success("重新向量化完成！")

elif page == "✍️ 写文章":
    st.header("✍️ 写文章")
    st.markdown("基于知识库撰写公文：**第一步**检索相关章节 → **第二步**查看/编辑章节 → **第三步**生成文章。")

    documents = get_documents()
    all_tags = [t["name"] for t in get_all_tags()]

    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("选择参考文档")

        filter_mode = st.radio(
            "筛选方式",
            options=["all", "tag", "manual"],
            format_func=lambda x: {"all": "全部文档", "tag": "按标签筛选", "manual": "手动选择"}[x],
            horizontal=True,
        )

        selected_docs = []

        if filter_mode == "all":
            selected_docs = [d["doc_name"] for d in documents]
            st.info(f"已选择全部 {len(selected_docs)} 个文档")

        elif filter_mode == "tag":
            selected_tags = st.multiselect("选择标签", options=all_tags)
            if selected_tags:
                filtered_docs = get_documents_by_tags(selected_tags)
                selected_docs = [d["doc_name"] for d in filtered_docs]
                st.info(f"匹配到 {len(selected_docs)} 个文档")
            else:
                st.info("请选择至少一个标签")

        elif filter_mode == "manual":
            st.info("请在下方勾选需要的文档")
            selected_list, _ = render_doc_table(
                documents, "wa", show_checkbox=True, checkbox_key="wa"
            )
            selected_docs = [d["doc_name"] for d in selected_list]
            st.info(f"已选择 {len(selected_docs)} 个文档")

        if selected_docs:
            with st.expander("查看选中的文档"):
                for doc_name in selected_docs:
                    st.markdown(f"- {doc_name}")

        st.markdown("---")
        top_k = st.slider(
            "检索章节数量",
            min_value=1,
            max_value=30,
            value=10,
            help="重排序后保留的最相关章节数量",
        )

        search_mode = st.radio(
            "检索模式",
            options=["vector", "hybrid"],
            format_func=lambda x: {"vector": "🔤 向量检索（语义匹配）", "hybrid": "🔀 混合检索（语义+关键词）"}[x],
            horizontal=True,
            help="混合检索同时使用向量语义和 BM25 关键词匹配，对专有名词搜索更准确",
        )

    with col2:
        st.subheader("写作设置")
        st.markdown("以下信息填写得**越具体**，生成的文章越符合您的预期。")

        topic = st.text_input(
            "📌 写作主题 / 要求",
            placeholder="例如：2025年全市经济工作部署",
            help="核心主题。建议写明：背景+目标+范围，如「围绕2025年全市经济高质量发展，部署重点工作任务」",
        )
        article_type = st.text_input(
            "📋 文章类型",
            placeholder="例如：工作总结、实施方案、领导讲话、调研报告、通知",
            help="决定文章的体裁和行文规范。常见类型：工作总结、实施方案、领导讲话、调研报告等",
        )
        key_points = st.text_area(
            "📝 关键要点（可选）",
            placeholder="每行一个要点，例如：\n强调科技创新驱动\n突出民生保障措施\n明确责任分工和时间节点",
            height=100,
            help="写入您希望文章重点涵盖的具体内容点。每行写一个要点，模型会优先围绕这些内容展开",
        )
        writing_style = st.radio(
            "🎨 写作风格",
            options=["", "正式规范", "务实简练", "论述充分", "提纲要点"],
            format_func=lambda x: {"": "默认（正式规范）", "正式规范": "正式规范", "务实简练": "务实简练", "论述充分": "论述充分", "提纲要点": "提纲要点"}.get(x, x),
            horizontal=True,
            index=0,
            help="影响文章的语言风格和展开方式",
        )

        st.markdown("---")

        # ── 生成状态锁：防止重复提交 / 重复触发并发请求 ──
        if "gen_state" not in st.session_state:
            st.session_state["gen_state"] = None
        is_running = st.session_state["gen_state"] == "running"

        # ── 正在生成中：轮询子进程结果 ──
        if is_running:
            article, err = check_generation_result()
            if err:
                st.session_state["gen_state"] = "error"
                st.error(f"生成失败: {err}")
                st.caption("详情可查看 data/_worker_debug.log")
            elif article is not None:
                st.session_state["gen_state"] = "done"
                if article.strip():
                    st.session_state["writer_article"] = article
                    st.success("文章生成完成！")
                else:
                    st.warning("模型返回了空内容")
                st.rerun()
            else:
                st.info("⏳ 后台正在撰写文章，请勿重复点击，完成后会自动展示…")
                time.sleep(3)
                st.rerun()

        # ── 第一步：检索按钮 ──
        if st.button("🔍 检索章节", use_container_width=True, disabled=is_running):
            if not topic or not article_type:
                st.warning("请填写主题和文章类型")
            elif not selected_docs:
                st.warning("请至少选择一个参考文档")
            else:
                st.session_state["writer_topic"] = topic
                st.session_state["writer_article_type"] = article_type
                try:
                    with st.spinner("正在检索相关章节..."):
                        if search_mode == "hybrid":
                            from retrieval import HybridRetriever
                            retriever = HybridRetriever()
                            query_chunks = retriever.retrieve_and_rerank(
                                query=topic, top_k=top_k, top_n=top_k,
                                source_filter=selected_docs, hybrid=True, alpha=0.6,
                            )
                        else:
                            from retrieval import Retriever
                            retriever = Retriever()
                            query_chunks = retriever.retrieve_and_rerank(
                                query=topic, top_k=top_k, top_n=top_k,
                                source_filter=selected_docs,
                            )

                    if not query_chunks:
                        st.warning("未检索到相关章节")
                    else:
                        from retrieval import clear_reranker
                        clear_reranker()
                        st.session_state["retrieved_chunks"] = query_chunks
                        st.session_state["retrieval_done"] = True
                        st.success(f"检索到 {len(query_chunks)} 个相关章节，请在下方查看并编辑")
                        st.rerun()
                except Exception as e:
                    st.error(f"检索失败: {e}")

        st.caption("💡 检索约 2-5 秒；生成约 30-90 秒。使用后台子进程生成，不会卡死页面。")

    # ── 第二步：展示检索到的章节（全宽区域，方便编辑） ──
    if st.session_state.get("retrieval_done") and st.session_state.get("retrieved_chunks"):
        st.markdown("---")
        st.subheader("📋 检索到的章节")
        st.info("勾选需要参与写作的章节，展开可编辑标题和内容并保存到知识库。")

        chunks = st.session_state["retrieved_chunks"]

        # 全选/全不选控制
        col_all, col_count = st.columns([1, 3])
        with col_all:
            select_all = st.checkbox(
                "全选/全不选",
                value=st.session_state.get("chunk_select_all", True),
                key="chunk_select_all_cb",
            )
            st.session_state["chunk_select_all"] = select_all
        with col_count:
            # 初始化选中状态
            if "chunk_selected" not in st.session_state:
                st.session_state["chunk_selected"] = {i: True for i in range(len(chunks))}
            # 全选时同步
            if select_all:
                for i in range(len(chunks)):
                    st.session_state["chunk_selected"][i] = True

        selected_indices = []
        for i, chunk in enumerate(chunks):
            meta = chunk["metadata"]
            source = meta.get("source", "")
            title = meta.get("title", "(无标题)")
            version = meta.get("version", 1)
            rerank_score = chunk.get("rerank_score", "N/A")
            score_str = f"{rerank_score:.4f}" if isinstance(rerank_score, (int, float)) else "N/A"
            checked = st.session_state["chunk_selected"].get(i, True)

            col_chk, col_exp = st.columns([0.1, 1])
            with col_chk:
                new_checked = st.checkbox(
                    "",
                    value=checked,
                    key=f"chunk_chk_{i}",
                )
                st.session_state["chunk_selected"][i] = new_checked
                if new_checked:
                    selected_indices.append(i)

            with col_exp:
                with st.expander(
                    f"{'✅' if new_checked else '⬜'} {source} — {title[:40]}{'...' if len(title) > 40 else ''}  |  v{version}  |  相关度: {score_str}",
                    expanded=False,
                ):
                    st.markdown(f"**来源**: `{source}` | **版本**: v{version} | **相关度**: {score_str}")
                    st.markdown(f"**chunk_id**: `{chunk['chunk_id']}`")

                    edit_title = st.text_input(
                        "标题",
                        value=meta.get("title", ""),
                        key=f"edit_title_{i}",
                    )
                    edit_content = st.text_area(
                        "内容",
                        value=chunk["content"],
                        height=200,
                        key=f"edit_content_{i}",
                    )

                    col_save, col_del = st.columns([1, 1])
                    with col_save:
                        if st.button("💾 保存修改到知识库", key=f"save_chunk_{i}", use_container_width=True):
                            try:
                                new_hash = update_chunk(chunk["chunk_id"], edit_content, edit_title)
                                st.session_state["retrieved_chunks"][i] = {
                                    "chunk_id": new_hash,
                                    "content": edit_content,
                                    "metadata": {
                                        **meta,
                                        "title": edit_title,
                                        "version": meta.get("version", 1) + 1,
                                        "hash": new_hash,
                                    },
                                    "rerank_score": chunk.get("rerank_score"),
                                }
                                for key in [f"edit_title_{i}", f"edit_content_{i}"]:
                                    if key in st.session_state:
                                        del st.session_state[key]
                                st.toast(f"已保存并升级到 v{meta.get('version', 1) + 1}", icon="✅")
                                st.rerun()
                            except Exception as e:
                                st.error(f"保存失败: {e}")
                    with col_del:
                        if st.button("🚫 从知识库删除此章节", key=f"del_chunk_{i}", use_container_width=True):
                            try:
                                delete_chunk(chunk["chunk_id"])
                                st.session_state["retrieved_chunks"].pop(i)
                                # 清理选中状态
                                st.session_state["chunk_selected"].pop(i, None)
                                if not st.session_state["retrieved_chunks"]:
                                    st.session_state["retrieval_done"] = False
                                st.toast("已删除", icon="🚫")
                                st.rerun()
                            except Exception as e:
                                st.error(f"删除失败: {e}")

        st.markdown("---")

        # ── 第三步：基于选中的章节生成文章 ──
        st.subheader("🚀 生成文章")
        if selected_indices:
            st.caption(f"将使用上方 {len(selected_indices)} 个选中章节（含您的修改）作为参考资料生成公文。")
        else:
            st.warning("请至少勾选一个章节")

        if st.button("🚀 生成文章", use_container_width=True, disabled=is_running or not selected_indices, type="primary"):
            _gen_topic = st.session_state.get("writer_topic", topic)
            _gen_article_type = st.session_state.get("writer_article_type", article_type)
            if not _gen_topic or not _gen_article_type:
                st.warning("请填写主题和文章类型")
            else:
                try:
                    from writer import ArticleWriter
                    writer = ArticleWriter()
                    context_parts = []
                    src_list = []
                    selected_chunks = [chunks[i] for i in selected_indices]
                    ref_list = []
                    for idx, c in enumerate(selected_chunks):
                        src = c["metadata"].get("source", "")
                        title = c["metadata"].get("title", "")
                        ver = c["metadata"].get("version", 1)
                        src_list.append(src)
                        context_parts.append(f"【引用{idx+1}—来源：{src}，章节：{title}，版本：{ver}】\n{c['content'][:800]}")
                        ref_list.append({"source": src, "title": title, "version": ver})
                    prompt = writer.build_writing_prompt(
                        topic=_gen_topic, article_type=_gen_article_type,
                        context="\n\n---\n\n".join(context_parts),
                        key_points=key_points, writing_style=writing_style,
                    )
                    spawn_generation(
                        prompt=prompt, model=writer.model,
                        topic=_gen_topic, article_type=_gen_article_type,
                        key_points=key_points, writing_style=writing_style,
                        source_docs=list(set(src_list)),
                        references=ref_list,
                    )
                    st.session_state["gen_state"] = "running"
                    st.rerun()
                except Exception as e:
                    st.session_state["gen_state"] = "error"
                    st.error(f"操作失败: {e}")

    # ── 展示生成结果 ──
    saved_article = st.session_state.get("writer_article")
    if saved_article:
        st.markdown("---")
        st.subheader("📄 生成结果")
        st.markdown(saved_article)
        st.download_button(
            "📥 下载文章", data=saved_article,
            file_name=f"{st.session_state.get('writer_article_type', 'article')}_{st.session_state.get('writer_topic', '')[:10]}.md",
            mime="text/markdown",
        )

elif page == "🔬 版本验证":
    st.header("🔬 版本验证")
    st.markdown("对比不同版本知识库生成的文章，验证修正效果。")

    topic = st.text_input("写作主题", placeholder="例如：2025年全市经济工作部署", key="verify_topic")
    article_type = st.text_input("文章类型", placeholder="例如：工作总结", key="verify_type")

    use_version = st.radio(
        "知识库版本",
        options=["latest", "specific"],
        format_func=lambda x: "最新版本" if x == "latest" else "指定版本",
        horizontal=True,
    )

    version_number = None
    if use_version == "specific":
        version_number = st.number_input("版本号", min_value=1, value=1, step=1)

    if st.button("🚀 生成文章", key="verify_generate"):
        if not topic or not article_type:
            st.warning("请填写主题和文章类型")
        else:
            from writer import ArticleWriter
            writer = ArticleWriter()

            with st.spinner("正在生成文章..."):
                article = writer.write_article(
                    topic, article_type, version_filter=version_number
                )

            st.subheader("生成结果")
            st.markdown(article)

            st.download_button(
                label="📥 下载文章",
                data=article,
                file_name=f"{article_type}_v{version_number or 'latest'}.md",
                mime="text/markdown",
            )

            with st.expander("🔍 查看引用来源"):
                chunks = writer.retriever.retrieve_and_rerank(
                    query=topic, top_k=10, top_n=4, version_filter=version_number
                )
                if not chunks:
                    st.info("没有检索到相关资料")
                else:
                    for c in chunks:
                        meta = c["metadata"]
                        rerank_score = c.get('rerank_score')
                        score_str = f"{rerank_score:.4f}" if isinstance(rerank_score, (int, float)) else "N/A"
                        st.markdown(
                            f"**{meta.get('source', '')}** v{meta.get('version', 1)} "
                            f"(rerank: {score_str})"
                        )
                        st.text(
                            c["content"][:200] + "..."
                            if len(c["content"]) > 200
                            else c["content"]
                        )
                        st.markdown("---")

elif page == "📜 文章历史":
    st.header("📜 文章历史")
    st.markdown("浏览之前撰写的公文文章，可重新下载或删除。")

    articles = get_articles(limit=100)

    if not articles:
        st.info("暂无历史文章。请在「✍️ 写文章」页面生成文章后，它们会自动出现在这里。")
    else:
        st.markdown(f"共 **{len(articles)}** 篇历史文章")

        search_hist = st.text_input("🔍 搜索历史文章", placeholder="输入主题关键词...")
        if search_hist:
            articles = [
                a for a in articles
                if search_hist.lower() in a.get("topic", "").lower()
                or search_hist.lower() in a.get("article_type", "").lower()
            ]

        for article in articles:
            aid = article.get("id")
            if not aid:
                continue  # 跳过格式不正确的记录
            topic = article.get("topic", "无主题")
            article_type = article.get("article_type", "未知类型")
            created = article.get("created_at", "")[:19].replace("T", " ")
            content = article.get("article", "")
            source_docs = article.get("source_docs", [])

            with st.expander(f"📄 {article_type} — {topic[:40]}{'...' if len(topic) > 40 else ''}", expanded=False):
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    st.markdown(f"**主题**: {topic}")
                    st.markdown(f"**类型**: {article_type}")
                    st.markdown(f"**生成时间**: {created}")
                with col2:
                    if source_docs:
                        st.markdown(f"**参考文档数**: {len(set(source_docs))}")
                with col3:
                    st.download_button(
                        "📥 下载",
                        data=content,
                        file_name=f"{article_type}_{aid}.md",
                        mime="text/markdown",
                        key=f"dl_{aid}",
                    )
                    if st.button("🗑️ 删除", key=f"del_{aid}"):
                        delete_article(aid)
                        st.toast("已删除", icon="🗑️")
                        st.rerun()

                st.markdown("---")
                st.markdown(content[:2000] + ("..." if len(content) > 2000 else ""))
                st.markdown("---")