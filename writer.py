import os
import json
import logging
import warnings
import requests
import streamlit as st
from datetime import datetime

from config_loader import get_current_model, get_split_config
from retrieval import Retriever

# 抑制 HuggingFace/Transformers 非关键警告（避免用户困惑）
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=UserWarning, module="FlagEmbedding")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("data/writer.log", encoding="utf-8"),
        logging.StreamHandler() if os.environ.get("WRITER_DEBUG") else logging.NullHandler(),
    ],
)
logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = get_split_config("max_context_chars", 32000)
# 缩短 LLM 调用超时：避免"等待 3 分钟"的体验
OLLAMA_TIMEOUT = 180
# 限制最大生成 token 数（公文通常 500-1500 字就够用了）
MAX_PREDICT_TOKENS = 8192
ARTICLES_DIR = "data/articles"


def _ensure_articles_dir():
    os.makedirs(ARTICLES_DIR, exist_ok=True)


def save_article(topic: str, article_type: str, article: str, source_docs: list[str] = None,
                 key_points: str = "", writing_style: str = "", references: list[dict] = None):
    """保存生成的文章到本地"""
    _ensure_articles_dir()
    now = datetime.now()
    record = {
        "id": now.strftime("%Y%m%d_%H%M%S"),
        "topic": topic,
        "article_type": article_type,
        "article": article,
        "source_docs": source_docs or [],
        "references": references or [],
        "key_points": key_points,
        "writing_style": writing_style,
        "created_at": now.isoformat(),
    }
    path = os.path.join(ARTICLES_DIR, f"{record['id']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    try:
        st.cache_data.clear()
    except Exception:
        pass
    return record["id"]


@st.cache_data(ttl=60)
def get_articles(limit: int = 50) -> list[dict]:
    """获取文章历史，按时间倒序"""
    _ensure_articles_dir()
    articles = []
    for fname in os.listdir(ARTICLES_DIR):
        if fname.endswith(".json"):
            path = os.path.join(ARTICLES_DIR, fname)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    articles.append(json.load(f))
            except (json.JSONDecodeError, OSError):
                continue
    articles.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return articles[:limit]


def delete_article(article_id: str) -> bool:
    """删除文章"""
    path = os.path.join(ARTICLES_DIR, f"{article_id}.json")
    if os.path.exists(path):
        os.remove(path)
        try:
            st.cache_data.clear()
        except Exception:
            pass
        return True
    return False


def _truncate_context(context: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """截断参考资料到最大字符数，从末尾裁剪"""
    if len(context) <= max_chars:
        return context
    logger.warning(f"参考资料过长（{len(context)} 字符），已截断至 {max_chars} 字符")
    return context[:max_chars] + "\n\n……（因长度限制，后续参考资料已省略）……"


def _check_ollama_model(model: str) -> bool:
    """检查 Ollama 中是否存在指定模型"""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        available = [m["name"] for m in models]
        if model not in available:
            logger.error(f"Ollama 中未找到模型 '{model}'，可用模型: {available}")
            return False
        return True
    except Exception as e:
        logger.warning(f"无法查询 Ollama 模型列表: {e}")
        return True  # 查不到时不阻塞，让后续调用自然报错


def _ollama_generate(model: str, prompt: str, timeout: int = OLLAMA_TIMEOUT) -> str:
    """
    调用 Ollama API 生成文本。使用流式模式（stream=True）逐步拼接，
    这样：1) 降低单次阻塞时长；2) 一旦服务卡住可提前感知。
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "5m",
        "options": {
            "temperature": 0.3,
            "num_predict": MAX_PREDICT_TOKENS,
            "repeat_penalty": 1.05,
        },
    }
    try:
        logger.info(f"正在调用 Ollama 模型（流式）: {model}（超时: {timeout}s）")
        resp = requests.post(url, json=payload, timeout=timeout, stream=True)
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
        result = "".join(content_chunks)
        logger.info(f"生成成功，输出 {len(result)} 字符")
        return result
    except requests.exceptions.Timeout:
        raise TimeoutError(f"Ollama 请求超时（{timeout}秒），模型：{model}。请检查本地服务或切换更小模型。")
    except requests.exceptions.ConnectionError:
        raise ConnectionError(f"无法连接 Ollama（http://localhost:11434），请确认 Ollama 已启动。")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Ollama 请求失败: {e}")


class ArticleWriter:
    def __init__(self):
        self.model = get_current_model("llm")
        self._model_checked = False

    def generate(self, prompt: str) -> str:
        """调用 Ollama LLM 生成文本"""
        if not self._model_checked:
            if not _check_ollama_model(self.model):
                raise RuntimeError(
                    f"Ollama 中未找到模型 '{self.model}'。"
                    f"请运行: ollama pull {self.model}"
                )
            self._model_checked = True

        logger.info(f"开始生成文章，模型: {self.model}")
        return _ollama_generate(self.model, prompt)

    def build_writing_prompt(
        self, topic: str, article_type: str, context: str,
        key_points: str = "", writing_style: str = ""
    ) -> str:
        """构建严格的公文写作 Prompt"""
        context = _truncate_context(context)

        note = ""

        # 关键要点段落
        key_points_section = ""
        if key_points and key_points.strip():
            key_points_section = f"\n【关键要点】\n请重点围绕以下内容展开写作：\n{key_points.strip()}\n"

        # 写作风格指示
        style_map = {
            "正式规范": "语言正式规范，使用官方公文术语，句式严谨。",
            "务实简练": "语言务实简练，直奔主题，避免空话套话。",
            "论述充分": "论述充分详实，论点论据完整展开，内容丰满。",
            "提纲要点": "以提纲要点形式呈现，每条简明扼要，层次清晰。",
        }
        style_instruction = style_map.get(writing_style, "")
        style_requirement = f"\n5. 写作风格：{style_instruction}" if style_instruction else ""

        return f"""你是资深公文写作人员。
请严格依据【参考资料】撰写《{article_type}》。{note}
要求：
1. 全文结构清晰，层次分明，用语规范正式，避免冗余。
2. 每一段内容必须来自参考资料，禁止编造。
3. 在每段末尾用[编号]标注引用，例如[1]、[2]等，不要写具体来源信息。
4. 若参考资料不足以支撑某个要点的完整写作，直接跳过该要点，不要在文章中标注"依据不足"等提示语。
5. 全文控制在5-8个段落，写完后自然收尾即可。{style_requirement}

【参考资料】：
{context}

【写作主题】：{topic}
{key_points_section}"""

    def write_article(
        self, topic: str, article_type: str, version_filter: int = None,
        source_docs: list[str] = None,
    ) -> str:
        """检索相关资料并生成文章。"""
        chunks = self.retriever.retrieve_and_rerank(
            query=topic,
            top_k=10,
            top_n=4,
            version_filter=version_filter,
            source_filter=source_docs,
        )

        context_parts = []
        ref_list = []
        for idx, c in enumerate(chunks):
            source = c["metadata"].get("source", "未知来源")
            title = c["metadata"].get("title", "")
            version = c["metadata"].get("version", 1)
            content = c["content"]
            context_parts.append(
                f"【引用{idx+1}—来源：{source}，章节：{title}，版本：{version}】\n{content}"
            )
            ref_list.append({"source": source, "title": title, "version": version})

        if not context_parts:
            return "知识库中没有相关资料，无法撰写文章。"

        context = "\n\n---\n\n".join(context_parts)
        prompt = self.build_writing_prompt(topic, article_type, context)
        article = self.generate(prompt)

        ref_lines = []
        for i, r in enumerate(ref_list):
            ref_lines.append(f"[{i+1}] 来源：{r['source']}，章节：{r['title']}，版本：{r['version']}")
        references_text = "\n\n---\n## 参考资料\n\n" + "\n\n".join(ref_lines)

        save_article(
            topic, article_type, article + references_text,
            source_docs=[c["metadata"].get("source", "") for c in chunks],
            references=ref_list,
        )
        return article + references_text


# ──────────────────────────────────────────
# 独立子进程生成（不阻塞 Streamlit 主线程）
# ──────────────────────────────────────────

_GEN_RESULT_FILE = "data/_gen_result.json"


def spawn_generation(prompt: str, model: str, topic: str, article_type: str,
                     key_points: str, writing_style: str, source_docs: list[str],
                     references: list[dict] = None):
    """写入任务文件并启动独立 Python 子进程执行生成（跨平台）。"""
    import subprocess
    import sys

    # 清理旧结果
    for f in [_GEN_RESULT_FILE]:
        try:
            if os.path.exists(f):
                os.remove(f)
        except OSError:
            pass

    task = {
        "prompt": prompt, "model": model,
        "topic": topic, "article_type": article_type,
        "key_points": key_points, "writing_style": writing_style,
        "source_docs": source_docs,
        "references": references or [],
        "articles_dir": os.path.abspath(ARTICLES_DIR),
        "result_file": os.path.abspath(_GEN_RESULT_FILE),
    }
    task_path = os.path.abspath("data/_gen_task.json")
    with open(task_path, "w", encoding="utf-8") as f:
        json.dump(task, f, ensure_ascii=False)

    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_worker.py")

    # 子进程输出重定向到日志文件（不再用 DEVNULL 吞掉，便于排错）
    worker_log_path = os.path.abspath("data/_worker_output.log")
    worker_log_fp = open(worker_log_path, "a", encoding="utf-8")

    # 跨平台 Popen 构造：Windows 用 CREATE_NO_WINDOW；Unix 用 start_new_session
    popen_kwargs = {
        "stdout": worker_log_fp,
        "stderr": worker_log_fp,
        "close_fds": True,
    }
    if sys.platform.startswith("win"):
        # Windows：隐藏子进程窗口
        CREATE_NO_WINDOW = 0x08000000
        popen_kwargs["creationflags"] = CREATE_NO_WINDOW
    else:
        # Unix：创建新 session，避免与前端 shell 绑定
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen([sys.executable, worker_script, task_path], **popen_kwargs)
        logger.info(f"子进程已启动: {model}，task_path={task_path}, pid={proc.pid}")
    except Exception as e:
        logger.error(f"启动生成子进程失败: {e}")
        worker_log_fp.close()
        raise RuntimeError(f"无法启动生成子进程: {e}")
    finally:
        # 子进程已继承该文件句柄，父进程侧关闭自己的引用，避免句柄泄漏
        try:
            worker_log_fp.close()
        except Exception:
            pass


def check_generation_result() -> tuple[str | None, str | None]:
    """检查子进程是否已完成。返回 (article, error)。"""
    if not os.path.exists(_GEN_RESULT_FILE):
        return None, None
    try:
        with open(_GEN_RESULT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        err = data.get("error", "")
        if err:
            return None, err
        return data.get("article", ""), None
    except Exception as e:
        return None, str(e)