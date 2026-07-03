"""
独立子进程脚本：读取任务 → 调用 Ollama → 保存文章 → 写入结果文件
完全不依赖 Streamlit，崩溃不影响主进程。
"""
import json
import os
import sys
from datetime import datetime
import traceback

import requests


def log(msg):
    try:
        with open("data/_worker_debug.log", "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] {msg}\n")
    except Exception:
        pass


def main():
    log("WORKER STARTED")
    task_path = sys.argv[1]
    log(f"task_path={task_path}")

    try:
        with open(task_path, "r", encoding="utf-8") as f:
            task = json.load(f)
        log("task loaded")
    except Exception as e:
        log(f"load task failed: {e}")
        sys.exit(2)

    result_file = task["result_file"]
    articles_dir = task["articles_dir"]
    model = task["model"]
    log(f"model={model}, result_file={result_file}")

    try:
        # 流式调用 Ollama，降低单次阻塞时长
        log("calling ollama (stream)...")
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": task["prompt"],
                "stream": True,
                "keep_alive": "5m",
                "options": {"temperature": 0.3, "num_predict": 8192, "repeat_penalty": 1.05},
            },
            timeout=120,
            stream=True,
        )
        log(f"ollama response status={resp.status_code}")
        resp.raise_for_status()

        content_chunks = []
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            try:
                data = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            chunk = data.get("response", "")
            if chunk:
                content_chunks.append(chunk)
            if data.get("done"):
                break

        article = "".join(content_chunks)
        log(f"article length={len(article)}")

        # 后处理：检测重复/元内容，截断清理
        if article and article.strip():
            lines = article.split("\n")
            truncate_at = len(lines)

            # 策略 1：元关键词检测（文档自我讨论）
            meta_keywords = ["不再", "无需", "以上即为", "文档已按要求", "文档编写完成", "文档至此", "文档已经按照", "文档已完整", "文档已完成", "文档撰写完毕", "文档编写完毕", "不再进行", "不再添加", "不再需要", "不再做", "即可结束", "到此结束", "全文结束", "请根据要求调整"]
            meta_count = 0
            for li, line in enumerate(lines):
                stripped = line.strip()
                if len(stripped) < 10:
                    meta_count = 0
                    continue
                found = sum(1 for kw in meta_keywords if kw in stripped)
                if found:
                    meta_count += found
                    if meta_count >= 2:
                        truncate_at = li
                        log(f"detected meta content at line {li}")
                        break
                else:
                    meta_count = 0

            # 策略 2：段落级查重（同一段落出现两次即截断）
            seen_paras = {}
            for li, line in enumerate(lines):
                stripped = line.strip()
                if len(stripped) < 40:
                    continue
                # 取前 60 个字作为段落指纹
                fingerprint = stripped[:60]
                if fingerprint in seen_paras and li <= truncate_at:
                    truncate_at = li
                    log(f"detected paragraph repetition at line {li}")
                    break
                seen_paras[fingerprint] = li
                if li >= truncate_at:
                    break

            if truncate_at < len(lines):
                article = "\n".join(lines[:truncate_at])

        if article and article.strip():
            os.makedirs(articles_dir, exist_ok=True)
            now = datetime.now()
            references = task.get("references", [])
            if references:
                ref_lines = []
                for i, ref in enumerate(references):
                    source = ref.get('source', '')
                    title = ref.get('title', '')
                    ver = ref.get('version', 1)
                    ref_lines.append(f"[{i+1}] 来源：{source}，章节：{title}，版本：{ver}")
                references_text = "\n\n---\n## 参考资料\n\n" + "\n\n".join(ref_lines)
            else:
                references_text = ""

            record = {
                "id": now.strftime("%Y%m%d_%H%M%S"),
                "topic": task.get("topic", ""),
                "article_type": task.get("article_type", ""),
                "article": article + references_text,
                "source_docs": task.get("source_docs", []),
                "references": references,
                "key_points": task.get("key_points", ""),
                "writing_style": task.get("writing_style", ""),
                "created_at": now.isoformat(),
            }
            path = os.path.join(articles_dir, f"{record['id']}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
            log(f"saved to {path}")

        # 原子写：先写到 tmp 再 rename，避免主进程读到半截文件
        tmp_file = result_file + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump({"article": article + references_text, "error": ""}, f, ensure_ascii=False)
        os.replace(tmp_file, result_file)
        log("result file written - SUCCESS")
        sys.exit(0)

    except Exception as e:
        tb = traceback.format_exc()
        log(f"ERROR: {e}")
        log(f"TRACEBACK:\n{tb}")
        try:
            with open(result_file, "w", encoding="utf-8") as f:
                json.dump({"article": "", "error": f"{e}", "traceback": tb}, f, ensure_ascii=False)
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()