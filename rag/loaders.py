from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup

SUPPORTED_TYPES = ("json", "markdown", "txt", "html", "pdf")

# Images smaller than this on either side are treated as icons or formula fragments and not extracted
MIN_IMAGE_SIZE = 64
MAX_CAPTION_CHARS = 500
MAX_STACK_GAP = 40
_CAPTION_START = re.compile(r"^\s*(Figure|Fig\.?|图)\s*\d+", re.IGNORECASE)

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
    return parse_file(path)[:2]


def parse_file(path: str | Path) -> tuple[str, str, list[PdfImage]]:
    """Return (text, file_type, images extracted from the PDF); for PDFs the text has in-image text and captions removed."""
    path = Path(path)
    file_type = _TYPE_BY_SUFFIX.get(path.suffix.lower())
    if file_type is None:
        raise UnsupportedFormatError(
            f"Unsupported file format: {path.suffix or path.name} (supported: {', '.join(SUPPORTED_TYPES)}; standalone images are not supported)"
        )
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if file_type == "pdf":
        raw, images = load_pdf(path)
    else:
        raw, images = _load_text_type(_read_text_file(path), file_type), []
    return raw, file_type, images


def load_text(text: str, file_type: str = "txt") -> tuple[str, str]:
    if file_type not in SUPPORTED_TYPES:
        raise UnsupportedFormatError(
            f"Unsupported type: {file_type} (supported: {', '.join(SUPPORTED_TYPES)}; standalone images are not supported)"
        )
    if file_type == "pdf":
        raise UnsupportedFormatError("PDFs can only be imported by file path")
    return _load_text_type(text, file_type), file_type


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


@dataclass(frozen=True)
class PdfImage:
    data: bytes  # PNG
    page: int  # 1-based
    caption: str


def load_pdf(path: str | Path) -> tuple[str, list[PdfImage]]:
    """Return (text with in-image text and captions removed, [(image, caption), ...]).

    On each page, images are located first together with the caption directly below them: a caption is a text
    line, separate from the body text, that starts with Figure/Fig./图 followed by a number; everything from
    that line to the end of its text block counts as the caption. When several bitmaps share one caption they
    are merged into a single image (rendering the page area they occupy).
    """
    pages, images, seen = [], [], set()
    with pymupdf.open(path) as doc:
        for page in doc:
            lines = [
                (pymupdf.Rect(l["bbox"]), "".join(s["text"] for s in l["spans"]), bi, li)
                for bi, b in enumerate(page.get_text("dict")["blocks"])
                if b["type"] == 0
                for li, l in enumerate(b["lines"])
            ]
            boxes = []
            for i in page.get_image_info(xrefs=True):
                xref = i.get("xref")
                if not xref or xref in seen or i["width"] < MIN_IMAGE_SIZE or i["height"] < MIN_IMAGE_SIZE:
                    continue
                seen.add(xref)
                boxes.append((xref, pymupdf.Rect(i["bbox"])))
            captions = [_find_caption(lines, boxes, n) for n in range(len(boxes))]
            groups: dict[int | None, list[int]] = {}
            for n, (_, box) in enumerate(boxes):
                # A centered caption may not overlap two side-by-side sub-figures horizontally; images on the same row (>=50% vertical overlap) share it
                same_row = [
                    m for m in range(len(boxes))
                    if captions[m] is not None and m != n
                    and min(box.y1, boxes[m][1].y1) - max(box.y0, boxes[m][1].y0) >= 0.5 * min(box.height, boxes[m][1].height)
                ]
                key = captions[same_row[0]] if captions[n] is None and same_row else captions[n]
                groups.setdefault(key, []).append(n)
            removed = set()
            for start, members in groups.items():
                if start is None:
                    caption = ""
                else:
                    caption_lines = [l for l in lines if l[2] == lines[start][2] and l[3] >= lines[start][3]]
                    removed.update(id(l) for l in caption_lines)
                    caption = " ".join(" ".join(l[1] for l in caption_lines).split())[:MAX_CAPTION_CHARS]
                rect = boxes[members[0]][1]
                for m in members[1:]:
                    rect |= boxes[m][1]
                # Labels like "(a) ..." sandwiched between merged sub-figures are in-image text too
                if len(members) > 1:
                    removed.update(id(l) for l in lines if rect.contains(l[0]))
                images.append(PdfImage(_page_png(page, rect, [boxes[m][0] for m in members]), page.number + 1, caption))
            # Text on a full-page background image is not in-image text
            foreground = [box for _, box in boxes if box.get_area() <= 0.5 * page.rect.get_area()]
            removed.update(id(l) for l in lines if any(box.contains(l[0]) for box in foreground))
            pages.append("".join(l[1] + "\n" for l in lines if id(l) not in removed))
    return "\n".join(pages), images


def extract_pdf_images(path: str | Path) -> list[PdfImage]:
    return load_pdf(path)[1]


def _find_caption(lines, boxes, n: int) -> int | None:
    """Return the index of the caption's first line in lines, or None when there is no caption."""
    box = boxes[n][1]
    best, best_gap = None, None
    for j, (rect, _, bi, li) in enumerate(lines):
        if rect.y0 < box.y1 - 5 or rect.x1 < box.x0 or rect.x0 > box.x1:
            continue
        # A sub-figure stacked directly below shares the caption; if another, farther image sits in between, the caption belongs to that one
        band = pymupdf.Rect(box.x0, box.y1, box.x1, rect.y0)
        if any(o != box and o.y0 > box.y1 + MAX_STACK_GAP and o.intersects(band) for _, o in boxes):
            continue
        if not _CAPTION_START.match(" ".join(l[1] for l in lines if l[2] == bi and l[3] >= li)):
            continue
        if best_gap is None or rect.y0 - box.y1 < best_gap:
            best, best_gap = j, rect.y0 - box.y1
    return best


def _page_png(page: pymupdf.Page, rect: pymupdf.Rect, xrefs: list[int]) -> bytes:
    if len(xrefs) == 1:
        try:
            pix = pymupdf.Pixmap(page.parent, xrefs[0])
            if pix.n - pix.alpha >= 4:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            if pix.alpha:
                pix = pymupdf.Pixmap(pix, 0)
            return pix.tobytes("png")
        except Exception:
            pass
    return page.get_pixmap(clip=rect & page.rect, dpi=150).tobytes("png")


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
