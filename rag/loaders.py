from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup

SUPPORTED_TYPES = ("json", "markdown", "txt", "html", "pdf")

_TYPE_BY_SUFFIX = {
    ".json": "json",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "txt",
    ".html": "html",
    ".htm": "html",
    ".pdf": "pdf",
}


class UnsupportedFormatError(ValueError):
    pass


class EmptyContentError(ValueError):
    pass


def load_file(path: str | Path) -> tuple[str, str]:
    path = Path(path)
    file_type = _TYPE_BY_SUFFIX.get(path.suffix.lower())
    if file_type is None:
        raise UnsupportedFormatError(
            f"暂不支持的文件格式: {path.suffix or path.name}（目前只支持 {', '.join(SUPPORTED_TYPES)}，图片暂不支持）"
        )
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    return _load(path, file_type), file_type


def load_text(text: str, file_type: str = "txt") -> tuple[str, str]:
    if file_type not in SUPPORTED_TYPES:
        raise UnsupportedFormatError(
            f"暂不支持的类型: {file_type}（目前只支持 {', '.join(SUPPORTED_TYPES)}，图片暂不支持）"
        )
    if file_type == "pdf":
        raise UnsupportedFormatError("PDF 只能通过文件路径导入")
    return _load_text_type(text, file_type), file_type


def _load(path: Path, file_type: str) -> str:
    if file_type == "pdf":
        return _load_pdf(path)
    return _load_text_type(_read_text_file(path), file_type)


def _load_text_type(text: str, file_type: str) -> str:
    if file_type == "json":
        return json_to_text(json.loads(text))
    if file_type == "html":
        return html_to_text(text)
    return text


def _read_text_file(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _load_pdf(path: Path) -> str:
    with pymupdf.open(path) as doc:
        return "\n".join(page.get_text() for page in doc)


def json_to_text(value) -> str:
    lines: list[str] = []

    def walk(node, key: str | None) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{key}[{i}]" if key else None)
        elif node is None:
            return
        else:
            lines.append(f"{key}: {node}" if key else str(node))

    walk(value, None)
    return "\n".join(lines)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    return soup.get_text("\n")
