import hashlib
import re
from config_loader import get_split_config

MAX_SECTION_LENGTH = get_split_config("max_section_length", 1200)
OVERLAP_LENGTH = get_split_config("overlap_length", 150)

# 正文起始词（用于智能标题检测排除正文行）
_BODY_STARTERS = frozenset(
    "的了在是有和与对为将要被把从到通过根据按照"
    "由于因为所以但是然而因此可以应该必须需要"
    "一是二是三是四是五是六是七是八是九是十是"
)


def clean_text(text: str, markers: list[str] = None) -> str:
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned.append("")
            continue
        if re.match(r"^第\s*\d+\s*页$", stripped):
            continue
        if re.match(r"^第\s*\d+\s*页\s*共\s*\d+\s*页$", stripped):
            continue
        if re.match(r"^-\s*\d+\s*-$", stripped):
            continue
        if re.match(r"^\d+\s*/\s*\d+$", stripped):
            continue
        if markers and any(stripped == m for m in markers):
            cleaned.append(stripped)
            continue
        if re.match(r"^[-=_*]{3,}$", stripped):
            continue
        if re.match(r"^[.]{3,}$", stripped):
            continue
        if re.match(r"^[_]{3,}$", stripped):
            continue
        cleaned.append(stripped)

    result = "\n".join(cleaned)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def split_by_custom_markers(text: str, markers: list[str] = None) -> list[dict]:
    if not markers:
        return [{"title": "", "content": text, "split_method": "marker"}]

    for marker in markers:
        if marker in text:
            parts = re.split(re.escape(marker), text)
            sections = []
            for part in parts:
                stripped = part.strip()
                if stripped:
                    lines = stripped.split("\n")
                    title = lines[0].strip()[:50] if lines else ""
                    sections.append({
                        "title": title,
                        "content": stripped,
                        "split_method": "marker",
                    })
            if len(sections) > 1:
                return sections

    return [{"title": "", "content": text, "split_method": "marker"}]


def split_by_structure(text: str) -> list[dict]:
    heading_pattern = re.compile(
        r"^(?:"
        r"(?:第[一二三四五六七八九十百千]+[章节篇部编])\s*"
        r"|(?:第[一二三四五六七八九十百千]+条)\s*"
        r"|(?:（[一二三四五六七八九十]+）)\s*"
        r"|(?:[一二三四五六七八九十]+[、.．])\s*"
        r"|(?:\d+[、])\s*"
        r"|(?:\d+(?:\.\d+)*[、.．])\s*"
        r"|(?:#{1,4}\s+)"
        r")"
    )

    lines = text.split("\n")
    sections = []
    current_title = ""
    current_content_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            current_content_lines.append("")
            continue

        if heading_pattern.match(stripped):
            if current_content_lines or current_title:
                content = "\n".join(current_content_lines).strip()
                if content:
                    sections.append({
                        "title": current_title,
                        "content": content,
                        "split_method": "structure",
                    })
            current_title = stripped
            current_content_lines = []
        else:
            current_content_lines.append(line)

    if current_content_lines or current_title:
        content = "\n".join(current_content_lines).strip()
        if content:
            sections.append({
                "title": current_title,
                "content": content,
                "split_method": "structure",
            })

    return sections


def split_by_smart_headings(text: str) -> list[dict]:
    rules = get_split_config("smart_rules", {})
    max_title_len = rules.get("max_title_length", 50)
    min_title_len = rules.get("min_title_length", 3)
    exclude_body = rules.get("exclude_body_starters", True)
    exclude_numbered = rules.get("exclude_numbered_lines", True)
    exclude_comma = rules.get("exclude_comma_endings", True)

    lines = text.split("\n")
    heading_candidates = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue

        if len(stripped) >= max_title_len:
            continue

        if len(stripped) < min_title_len:
            continue

        if exclude_body:
            first_char = stripped[0]
            if first_char in _BODY_STARTERS:
                continue

        if exclude_numbered:
            if re.match(r"^[\d（(一二三四五六七八九十]+", stripped):
                continue

        if exclude_comma:
            if stripped[-1] in "，、；":
                continue

        period_count = stripped.count("。") + stripped.count(".") + stripped.count("！") + stripped.count("？")
        if period_count > 1:
            continue

        next_non_empty = ""
        for j in range(i + 1, min(i + 3, len(lines))):
            s = lines[j].strip()
            if s:
                next_non_empty = s
                break

        if next_non_empty and len(next_non_empty) < len(stripped) * 0.3:
            continue

        heading_candidates.append(i)

    if len(heading_candidates) < 2:
        return [{"title": "", "content": text, "split_method": "smart"}]

    sections = []
    for idx, heading_line_idx in enumerate(heading_candidates):
        title = lines[heading_line_idx].strip()
        start = heading_line_idx + 1
        end = heading_candidates[idx + 1] if idx + 1 < len(heading_candidates) else len(lines)
        content = "\n".join(lines[start:end]).strip()
        if content:
            sections.append({
                "title": title,
                "content": content,
                "split_method": "smart",
            })

    return sections if sections else [{"title": "", "content": text, "split_method": "smart"}]


def split_by_sentences(text: str, max_length: int) -> list[str]:
    sentence_endings = re.compile(r'([。！？；\n])')
    parts = sentence_endings.split(text)

    sentences = []
    for i in range(0, len(parts) - 1, 2):
        sentences.append(parts[i] + parts[i + 1])
    if len(parts) % 2 == 1 and parts[-1].strip():
        sentences.append(parts[-1])

    chunks = []
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) > max_length and current_chunk:
            chunks.append(current_chunk.strip())
            overlap = current_chunk[-OVERLAP_LENGTH:] if len(current_chunk) > OVERLAP_LENGTH else ""
            current_chunk = overlap + sentence
        else:
            current_chunk += sentence
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def split_long_sections(sections: list[dict]) -> list[dict]:
    result = []
    for section in sections:
        content = section["content"]
        if len(content) <= MAX_SECTION_LENGTH:
            result.append(section)
            continue

        chunks = split_by_sentences(content, MAX_SECTION_LENGTH)
        title = section["title"]
        split_method = section.get("split_method", "sentence")

        for i, chunk in enumerate(chunks):
            suffix = f" (第{i+1}部分)" if len(chunks) > 1 else ""
            result.append({
                "title": f"{title}{suffix}" if title else f"段落{i+1}",
                "content": chunk,
                "split_method": split_method,
            })

    return result


def split_content_fallback(text: str, source: str = "") -> list[dict]:
    if len(text) <= MAX_SECTION_LENGTH:
        return [{"title": "", "content": text, "split_method": "fallback"}]

    chunks = split_by_sentences(text, MAX_SECTION_LENGTH)
    sections = []
    for i, chunk in enumerate(chunks):
        sections.append({
            "title": f"段落{i+1}",
            "content": chunk,
            "split_method": "fallback",
        })

    return sections


def _split_long_sections_with_smart(sections: list[dict]) -> list[dict]:
    """对超长章节（≥MAX_SECTION_LENGTH）内部用智能标题检测二次切分"""
    if not get_split_config("smart_heading_detection", True):
        return sections
    result = []
    for section in sections:
        content = section["content"]
        if len(content) < MAX_SECTION_LENGTH:
            result.append(section)
            continue
        smart = split_by_smart_headings(content)
        if len(smart) > 1:
            for s in smart:
                s["split_method"] = "smart"
            result.extend(smart)
        else:
            result.append(section)
    return result


def _merge_short_sections(sections: list[dict], min_length: int = 300) -> list[dict]:
    """合并短章节到相邻章节"""
    if not sections:
        return sections

    merged = []
    for i, sec in enumerate(sections):
        content = sec.get("content", "")
        title = sec.get("title", "")
        method = sec.get("split_method", "")

        if len(content) < min_length and i + 1 < len(sections):
            next_sec = sections[i + 1]
            next_title = next_sec.get("title", "")
            next_method = next_sec.get("split_method", "")

            merged_content = content
            if next_title and not next_title.startswith(title):
                merged_content = content + "\n\n" + next_title + "\n" + next_sec.get("content", "")
            else:
                merged_content = content + "\n\n" + next_sec.get("content", "")

            sections[i + 1]["content"] = merged_content
            if title:
                sections[i + 1]["title"] = title
            sections[i + 1]["split_method"] = method or next_method

        elif len(content) < min_length and i + 1 >= len(sections) and merged:
            last = merged[-1]
            last_content = last.get("content", "")
            if title:
                last["content"] = last_content + "\n\n" + title + "\n" + content
            else:
                last["content"] = last_content + "\n\n" + content

        else:
            merged.append(dict(sec))

    return merged if merged else [dict(s) for s in sections]


def compute_hash_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def process_document(text: str, source: str = "") -> list[dict]:
    markers = get_split_config("custom_markers", ["****"])

    marker_sections = split_by_custom_markers(text, markers)

    # 如果找到了自定义分隔符，直接使用标记切分的结果，不做任何二次切分
    if len(marker_sections) > 1:
        all_sections = marker_sections
        for section in all_sections:
            section["content"] = clean_text(section["content"], markers=markers)
    else:
        # 没有找到自定义分隔符，使用智能切分管道
        all_sections = []
        for part in marker_sections:
            cleaned = clean_text(part["content"], markers=markers)
            sections = split_by_structure(cleaned)
            if not sections:
                sections = split_content_fallback(cleaned, source)
            all_sections.extend(sections)
        all_sections = _split_long_sections_with_smart(all_sections)
        min_len = get_split_config("min_section_length", 300)
        all_sections = _merge_short_sections(all_sections, min_length=min_len)
        all_sections = split_long_sections(all_sections)

    for section in all_sections:
        full_text = (section["title"] + "\n" + section["content"]).strip()
        section["hash_id"] = compute_hash_id(full_text)
        section["source"] = source

    return all_sections


def read_uploaded_file(uploaded_file) -> str:
    name = uploaded_file.name.lower()

    if name.endswith((".txt", ".md")):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    if name.endswith(".docx"):
        import docx
        import io
        content = uploaded_file.read()
        doc = docx.Document(io.BytesIO(content))
        return "\n".join([p.text for p in doc.paragraphs])

    if name.endswith(".doc"):
        import subprocess
        import tempfile
        import os
        content = uploaded_file.read()
        with tempfile.NamedTemporaryFile(suffix=".doc", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            result = subprocess.run(
                ["antiword", tmp_path],
                capture_output=True, text=True, encoding="utf-8", errors="ignore"
            )
            if result.returncode == 0:
                return result.stdout
            return content.decode("utf-8", errors="ignore")
        except FileNotFoundError:
            return content.decode("utf-8", errors="ignore")
        finally:
            os.unlink(tmp_path)

    return uploaded_file.read().decode("utf-8", errors="ignore")
