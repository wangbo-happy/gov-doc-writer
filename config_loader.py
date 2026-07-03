import os
import yaml
import streamlit as st

CONFIG_PATH = "config.yaml"

# 内置默认配置——当 config.yaml 缺失或损坏时不崩
_DEFAULT_CONFIG = {
    "models": {
        "embedding": {"candidates": ["bge-m3:latest", "bge-large-zh-v1.5"], "current": "bge-m3:latest"},
        "reranker": {"candidates": ["models/bge-reranker-base"], "current": "models/bge-reranker-base"},
        "llm": {"candidates": ["qwen2.5:7b", "qwen3:8b", "qwen2.5:0.5b"], "current": "qwen2.5:7b"},
    },
    "split": {
        "custom_markers": ["****", "=========="],
        "smart_heading_detection": True,
        "max_section_length": 1200,
        "min_section_length": 300,
        "max_context_chars": 32000,
        "overlap_length": 150,
        "smart_rules": {
            "max_title_length": 50,
            "min_title_length": 3,
            "exclude_body_starters": True,
            "exclude_numbered_lines": True,
            "exclude_comma_endings": True,
        },
    },
}


@st.cache_data(ttl=300)
def load_config():
    if not os.path.exists(CONFIG_PATH):
        # 回退到内置默认，避免崩溃
        return _DEFAULT_CONFIG
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict) or "models" not in cfg:
            return _DEFAULT_CONFIG
        return cfg
    except (yaml.YAMLError, OSError):
        return _DEFAULT_CONFIG


def get_current_model(model_type: str) -> str:
    cfg = load_config()
    try:
        return cfg["models"][model_type]["current"]
    except (KeyError, TypeError):
        try:
            return _DEFAULT_CONFIG["models"][model_type]["current"]
        except KeyError:
            return "none"


def get_candidates(model_type: str) -> list:
    cfg = load_config()
    try:
        return list(cfg["models"][model_type]["candidates"])
    except (KeyError, TypeError):
        try:
            return list(_DEFAULT_CONFIG["models"][model_type]["candidates"])
        except KeyError:
            return []


def save_model_config(model_type: str, model_name: str):
    cfg = load_config()
    cfg.setdefault("models", {})
    cfg["models"].setdefault(model_type, {"candidates": [], "current": ""})
    cfg["models"][model_type]["current"] = model_name
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)
        try:
            st.cache_data.clear()
        except Exception:
            pass
    except OSError:
        pass


def get_split_config(key: str = None, default=None):
    """读取 split 配置段。key=None 返回整个 split 字典。"""
    cfg = load_config()
    split_cfg = cfg.get("split", _DEFAULT_CONFIG.get("split", {}))
    if key is None:
        return split_cfg
    return split_cfg.get(key, default)