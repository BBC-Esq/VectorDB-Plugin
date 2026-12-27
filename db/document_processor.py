import os
import io
import re
import csv
import json
import codecs
import logging
import warnings
import datetime
import hashlib
import threading
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import fitz
from bs4 import BeautifulSoup

from core.text_utils import normalize_text
from core.pdf_ocr_gate import text_is_garbled, corrupt_fraction, control_fraction
from core.constants import SUPPORTED_EXTENSIONS, PIPELINE_PRESETS
from db.text_splitter import Document, FixedSizeTextSplitter, add_pymupdf_page_metadata

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

THREADS_PER_PROCESS = 4


def _get_ingest_params():
    try:
        from core.config import get_config
        preset_name = get_config().database.pipeline_preset
    except Exception:
        preset_name = "normal"
    preset = PIPELINE_PRESETS.get(preset_name, PIPELINE_PRESETS["normal"])
    return preset["ingest_threads"], preset["ingest_processes"]

logger = logging.getLogger(__name__)


def compute_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def compute_file_hash(file_path):
    hash_sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()


def extract_document_metadata(file_path, content_hash=None):
    file_path = os.path.realpath(file_path)
    file_name = os.path.basename(file_path)
    file_type = os.path.splitext(file_path)[1].lower()
    creation_date = datetime.datetime.fromtimestamp(os.path.getctime(file_path)).isoformat()
    modification_date = datetime.datetime.fromtimestamp(os.path.getmtime(file_path)).isoformat()
    file_hash = content_hash if content_hash else compute_file_hash(file_path)

    return {
        "file_path": file_path,
        "file_type": file_type,
        "file_name": file_name,
        "creation_date": creation_date,
        "modification_date": modification_date,
        "hash": file_hash,
        "document_type": "document",
    }


def _ocr_text_for_garbled_page(page) -> Optional[str]:
    visible, hidden = [], []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = line["spans"]
            visible.append("".join(span["text"] for span in spans if span.get("alpha") != 0))
            hidden.append("".join(span["text"] for span in spans if span.get("alpha") == 0))
    hidden_text = "\n".join(t for t in hidden if t.strip())
    if hidden_text and text_is_garbled("\n".join(t for t in visible if t.strip())):
        return hidden_text
    return None


OCR_TEXT_VARIABLE = "VECTORDB_OCR_TEXT"
_ocr_text = None
_ocr_text_lock = threading.Lock()


def _ocr_pages(file_path) -> dict:
    global _ocr_text
    if _ocr_text is None:
        with _ocr_text_lock:
            if _ocr_text is None:
                loaded = {}
                handoff = os.environ.get(OCR_TEXT_VARIABLE)
                if handoff:
                    try:
                        with open(handoff, "r", encoding="utf-8") as f:
                            loaded = json.load(f)
                    except (OSError, ValueError) as e:
                        logger.error(f"Could not load the OCR text: {e}")
                _ocr_text = loaded
    if not _ocr_text:
        return {}
    return _ocr_text.get(os.path.normcase(os.path.realpath(file_path))) or {}


def _load_pdf(file_path: Path) -> Optional[str]:
    full_content = []
    ocr_pages = _ocr_pages(file_path)
    with fitz.open(str(file_path)) as doc:
        for page in doc:
            text = ocr_pages.get(str(page.number + 1))
            if text is not None:
                text = text.rstrip() + "\n"
            else:
                text = page.get_text()
                if corrupt_fraction(text) or control_fraction(text):
                    text = _ocr_text_for_garbled_page(page) or text
            if text.strip():
                full_content.append(f"[[page{page.number + 1}]]{text}")
    return "".join(full_content) if full_content else None


_DOCX_FALLBACK = re.compile(rb"<mc:Fallback\b.*?</mc:Fallback>", re.DOTALL)


def _load_docx(file_path: Path) -> Optional[str]:
    import zipfile
    from docx2txt.docx2txt import xml2text

    def part_text(zf, name):
        return xml2text(_DOCX_FALLBACK.sub(b"", zf.read(name)))

    notes = []
    with zipfile.ZipFile(str(file_path)) as zf:
        names = zf.namelist()
        headers = [name for name in names if re.match("word/header[0-9]*.xml", name)]
        footers = [name for name in names if re.match("word/footer[0-9]*.xml", name)]
        text = "".join(part_text(zf, name) for name in headers + ["word/document.xml"] + footers).strip()
        for part, label in (("word/footnotes.xml", "Footnotes"), ("word/endnotes.xml", "Endnotes")):
            if part in names:
                note_text = part_text(zf, part).strip()
                if note_text:
                    notes.append(f"{label}:\n{note_text}")
    if notes:
        text = "\n\n".join(([text] if text else []) + notes)
    return text if text and text.strip() else None


_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
)


def _cp1252_for_invalid_bytes(error):
    raw = error.object[error.start:error.end]
    try:
        return raw.decode("cp1252"), error.end
    except UnicodeDecodeError:
        return raw.decode("latin-1"), error.end


codecs.register_error("cp1252_for_invalid_bytes", _cp1252_for_invalid_bytes)


def _decode_mostly_utf8(data: bytes) -> Optional[str]:
    kept = data.decode("utf-8", errors="ignore")
    invalid = len(data.decode("utf-8", errors="replace")) - len(kept)
    valid = len(kept) - len(kept.encode("ascii", errors="ignore"))
    if valid <= invalid:
        return None
    return data.decode("utf-8", errors="cp1252_for_invalid_bytes")


def _decode_text(data: bytes, declared: Optional[str] = None, translate_newlines: bool = True) -> str:
    text = None
    for bom, enc in _BOMS:
        if data.startswith(bom):
            text = data[len(bom):].decode(enc, errors="replace")
            break
    if text is None and b"\x00" in data[:4096]:
        sample = data[:4096]
        even, odd = sample[0::2], sample[1::2]
        if odd and odd.count(0) > 0.3 * len(odd) and even.count(0) < 0.05 * len(even):
            text = data.decode("utf-16-le", errors="replace")
        elif even and even.count(0) > 0.3 * len(even) and odd.count(0) < 0.05 * len(odd):
            text = data.decode("utf-16-be", errors="replace")
    if text is None:
        candidates = ["utf-8"]
        if declared:
            try:
                name = codecs.lookup(declared).name
            except LookupError:
                name = None
            if name and name not in ("iso8859-1", "ascii"):
                candidates.append(name)
        candidates.append("cp1252")
        for enc in candidates:
            try:
                text = data.decode(enc)
                break
            except UnicodeDecodeError:
                if enc == "utf-8":
                    text = _decode_mostly_utf8(data)
                    if text is not None:
                        break
                continue
        else:
            text = data.decode("latin-1")
    if translate_newlines:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _load_txt(file_path: Path) -> Optional[str]:
    text = _decode_text(Path(file_path).read_bytes())
    return text if text and text.strip() else None


def _load_csv(file_path: Path) -> Optional[str]:
    csv.field_size_limit(2**31 - 1)
    text = _decode_text(Path(file_path).read_bytes(), translate_newlines=False)
    rows = [" ".join(row) for row in csv.reader(io.StringIO(text, newline=""))]
    return "\n".join(rows) if rows else None


def _load_html(file_path: Path) -> Optional[str]:
    from bs4.dammit import EncodingDetector
    data = Path(file_path).read_bytes()
    markup = _decode_text(data, EncodingDetector.find_declared_encoding(data, is_html=True))
    soup = BeautifulSoup(markup, "lxml")
    title = " ".join(soup.title.get_text().split()) if soup.title else ""
    text = "\n".join(filter(None, (title, _html_text(soup, space_elements=True))))
    return text or None


_HTML_BLOCKS = {"p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "table", "ul", "ol", "dl",
                "dt", "dd", "pre", "hr", "section", "article", "header", "footer", "center",
                "main", "nav", "aside", "figure", "figcaption", "form", "fieldset", "legend", "address", "details",
                "summary", "caption", "dialog", "option"}
_HTML_SKIPPED = {"head", "script", "style", "title"}


def _one_line_cell(cell) -> bool:
    breaks, outer = 0, set()
    for tag in cell.find_all(True):
        if tag.name == "br":
            return False
        if tag.name in _HTML_BLOCKS:
            breaks += 1
            parent = tag.parent
            while parent is not cell and parent.name not in _HTML_BLOCKS:
                parent = parent.parent
            outer.add(id(parent))
    outer.discard(id(cell))
    return breaks - len(outer) == 1


def _html_text(soup, space_elements: bool = False) -> str:
    from bs4 import NavigableString, Tag

    pieces = []
    closed = adjacent = False
    stack = [(soup, False, False)]
    while stack:
        node, in_pre, one_line = stack.pop()
        if node is None:
            closed, adjacent = True, False
        elif isinstance(node, str) and not isinstance(node, NavigableString):
            pieces.append(node)
        elif isinstance(node, Tag):
            if node.name in _HTML_SKIPPED:
                continue
            if node.name in ("td", "th"):
                one_line = _one_line_cell(node)
                edge = " "
            else:
                breaks = node.name in _HTML_BLOCKS or node.name == "br"
                edge = (" " if one_line else "\n") if breaks else ""
            if edge:
                pieces.append(edge)
                stack.append((edge, False, False))
            in_pre = in_pre or node.name == "pre"
            if space_elements and not in_pre:
                adjacent = adjacent or closed
                stack.append((None, False, False))
            stack.extend((child, in_pre, one_line) for child in reversed(node.contents))
        elif type(node) is NavigableString and node:
            if adjacent and pieces[-1][-1:].isalnum() and node[0].isalnum():
                pieces.append(" ")
            closed = adjacent = False
            pieces.append(str(node) if in_pre else re.sub(r"\s+", " ", node))
    lines = [" ".join(line.split()) for line in "".join(pieces).split("\n")]
    return "\n".join(line for line in lines if line)


_EXCHANGE_ADDRESS = re.compile(r"\s*<?/O=[^<>;,]*>?", re.IGNORECASE)


def _email_header(sender, to, cc, date, subject, attachments) -> str:
    if isinstance(date, datetime.datetime):
        text = f"{date:%A, %B} {date.day}, {date.year} {date.hour % 12 or 12}{date::%M %p}"
        date = f"{text} ({date.tzname()})" if date.tzinfo else text
    sender, to, cc = (_EXCHANGE_ADDRESS.sub("", str(value or "")) for value in (sender, to, cc))
    fields = (("From", sender), ("To", to), ("Cc", cc), ("Date", date), ("Subject", subject),
              ("Attachments", "; ".join(attachments)))
    lines = []
    for name, value in fields:
        value = " ".join(str(value or "").split())
        if value:
            lines.append(f"{name}: {value}")
    return "\n".join(lines)


def _is_embedded_image(content_id, html) -> bool:
    content_id = (content_id or "").strip().strip("<>").lower()
    return bool(content_id) and f"cid:{content_id}" in html


def _eml_field(msg, name) -> str:
    try:
        return str(msg.get(name) or "")
    except Exception:
        return next((str(value) for key, value in msg.raw_items() if key.lower() == name.lower()), "")


def _eml_date(msg):
    from email.utils import parsedate_to_datetime

    value = _eml_field(msg, "Date")
    try:
        return parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return value


def _eml_leaf_parts(part):
    if part.is_multipart() and part.get_content_maintype() != "message":
        for child in part.iter_parts():
            yield from _eml_leaf_parts(child)
    else:
        yield part


def _eml_attachments(msg) -> list:
    from urllib.parse import unquote

    parts = list(_eml_leaf_parts(msg))
    html = unquote("".join(_eml_part_text(part) for part in parts if part.get_content_type() == "text/html")).lower()
    names = []
    for part in parts:
        name = part.get_filename()
        if not name and part.get_content_type() == "message/rfc822":
            inner = part.get_payload()
            name = _eml_field(inner[0], "Subject") if isinstance(inner, list) and inner else ""
        if name and not _is_embedded_image(_eml_field(part, "Content-ID"), html):
            names.append(name)
    return names


def _eml_header(msg) -> str:
    try:
        attachments = _eml_attachments(msg)
    except Exception as e:
        logger.warning(f"Could not list an email's attachments: {type(e).__name__}: {e}")
        attachments = []
    return _email_header(_eml_field(msg, "From"), _eml_field(msg, "To"), _eml_field(msg, "Cc"), _eml_date(msg),
                         _eml_field(msg, "Subject"), attachments)


def _eml_part_text(part) -> str:
    data = part.get_payload(decode=True)
    if not isinstance(data, bytes):
        try:
            content = part.get_content()
        except Exception:
            return ""
        return content if isinstance(content, str) else ""
    charset = part.get_content_charset()
    try:
        if charset and codecs.lookup(charset).name not in ("iso8859-1", "ascii"):
            return data.decode(charset)
    except (LookupError, UnicodeDecodeError):
        pass
    return _decode_text(data, charset, translate_newlines=False)


def _collect_eml_text(part, parts):
    if part.get_content_maintype() == "message":
        payload = part.get_payload()
        for inner in payload if isinstance(payload, list) else []:
            if part.get_content_type() == "message/rfc822":
                header = _eml_header(inner)
                if header:
                    parts.append(header)
            _collect_eml_text(inner, parts)
        return
    if part.is_multipart():
        if part.get_content_subtype() == "alternative":
            for kind in ("plain", "html"):
                body = part.get_body(preferencelist=(kind,))
                if body is not None and body is not part:
                    found = []
                    _collect_eml_text(body, found)
                    if found:
                        parts.extend(found)
                        return
            return
        for child in part.iter_parts():
            _collect_eml_text(child, parts)
        return
    content_type = part.get_content_type()
    if content_type not in ("text/plain", "text/html"):
        return
    text = _eml_part_text(part)
    if content_type == "text/html":
        text = _html_text(BeautifulSoup(text, "lxml"))
    if text.strip():
        parts.append(text)


def _load_eml(file_path: Path) -> Optional[str]:
    import email
    from email import policy

    with open(file_path, "rb") as f:
        msg = email.message_from_binary_file(f, policy=policy.default)

    header = _eml_header(msg)
    parts = [header] if header else []
    _collect_eml_text(msg, parts)

    return "\n".join(parts) if parts else None


def _msg_string(msg, prop, folder=None) -> str:
    def stream(kind):
        name = f"__substg1.0_{prop}{kind}"
        return msg.getStream([folder, name] if folder else name)

    data = stream("001F")
    if data:
        try:
            return data.decode("utf-16-le").rstrip("\x00")
        except UnicodeDecodeError:
            return _decode_text(data, translate_newlines=False).rstrip("\x00")
    data = stream("001E")
    if not data:
        return ""
    declared = None
    try:
        if msg.getPropertyVal("3FFD0003"):
            declared = msg.stringEncoding
    except Exception:
        pass
    return _decode_text(data, declared, translate_newlines=False).rstrip("\x00")


def _msg_number(msg, tag, folder) -> int:
    data = msg.getStream([folder, "__properties_version1.0"]) or b""
    for start in range(8, len(data) - 15, 16):
        if int.from_bytes(data[start:start + 4], "little") == tag:
            return int.from_bytes(data[start + 8:start + 12], "little")
    return 0


def _msg_folders(msg, prefix) -> list:
    return sorted({entry[0] for entry in msg.listDir(streams=True, storages=False) if entry[0].startswith(prefix)})


def _msg_address(name, *addresses) -> str:
    address = next((a for a in addresses if "@" in a), "")
    if name and address and name.lower() != address.lower():
        return f"{name} <{address}>"
    return address or name


def _msg_recipients(msg, kind) -> str:
    found = []
    for folder in _msg_folders(msg, "__recip_version1.0_"):
        if _msg_number(msg, 0x0C150003, folder) & 0xF == kind:
            found.append(_msg_address(*(_msg_string(msg, prop, folder) for prop in ("3001", "39FE", "3003"))))
    return "; ".join(filter(None, found))


def _msg_attachments(msg) -> list:
    from urllib.parse import unquote

    html = unquote(_msg_html(msg)).lower()
    names = []
    for folder in _msg_folders(msg, "__attach_version1.0_"):
        name = next(filter(None, (_msg_string(msg, prop, folder) for prop in ("3707", "3704", "3001"))), "")
        hidden = _msg_number(msg, 0x7FFE000B, folder) & 1
        if name and not hidden and not _is_embedded_image(_msg_string(msg, "3712", folder), html):
            names.append(name)
    return names


def _msg_date(msg):
    for prop in ("00390040", "0E060040"):
        value = msg.getPropertyVal(prop)
        if isinstance(value, datetime.datetime):
            return value
    return ""


def _msg_header(msg) -> str:
    from email import message_from_string, policy

    def attempt(read, *args):
        try:
            return read(*args)
        except Exception as e:
            logger.warning(f"Could not read part of an Outlook message header: {type(e).__name__}: {e}")
            return ""

    internet = message_from_string(_msg_string(msg, "007D"), policy=policy.default)
    sender = _msg_address(*(attempt(_msg_string, msg, prop) for prop in ("0C1A", "5D01", "0C1F")))
    return _email_header(
        _eml_field(internet, "From") or sender,
        _eml_field(internet, "To") or attempt(_msg_recipients, msg, 1),
        _eml_field(internet, "Cc") or attempt(_msg_recipients, msg, 2),
        _eml_date(internet) or attempt(_msg_date, msg),
        _msg_string(msg, "0037"),
        attempt(_msg_attachments, msg) or [],
    )


def _msg_html(msg) -> str:
    from bs4.dammit import EncodingDetector

    data = msg.getStream("__substg1.0_10130102")
    if not data:
        return _msg_string(msg, "1013")
    declared = EncodingDetector.find_declared_encoding(data, is_html=True)
    if not declared:
        codepage = msg.getPropertyVal("3FDE0003")
        declared = f"cp{codepage}" if codepage else None
    return _decode_text(data, declared)


def _msg_body(msg) -> str:
    text = _msg_string(msg, "1000")
    if text.strip():
        return text
    html = _msg_html(msg)
    if html.strip():
        text = _html_text(BeautifulSoup(html, "lxml"))
        if text:
            return text
    data = msg.getStream("__substg1.0_10090102")
    if data:
        import compressed_rtf

        return _rtf_text(_decode_text(compressed_rtf.decompress(data)))
    return ""


def _load_msg(file_path: Path) -> Optional[str]:
    import extract_msg

    parts = []
    with extract_msg.Message(str(file_path), delayAttachments=True) as msg:
        header = _msg_header(msg)
        if header:
            parts.append(header)
        try:
            body = _msg_body(msg)
        except Exception as e:
            logger.error(f"Could not read the body of {Path(file_path).name}: {type(e).__name__}: {e}")
            body = ""
        if body.strip():
            parts.append(body)
    return "\n".join(parts) if parts else None


def _xls_cell_text(cell, datemode) -> str:
    import xlrd

    value = cell.value
    if cell.ctype == xlrd.XL_CELL_DATE:
        try:
            return str(xlrd.xldate_as_datetime(value, datemode))
        except Exception:
            return str(value)
    if cell.ctype == xlrd.XL_CELL_NUMBER and float(value).is_integer():
        return str(int(value))
    if cell.ctype == xlrd.XL_CELL_BOOLEAN:
        return str(bool(value))
    return str(value)


def _load_xls(file_path: Path) -> Optional[str]:
    import xlrd

    workbook = xlrd.open_workbook(str(file_path))
    parts = []
    for sheet in workbook.sheets():
        for row_idx in range(sheet.nrows):
            row_values = []
            for col_idx in range(sheet.ncols):
                cell = sheet.cell(row_idx, col_idx)
                if cell.value is not None and str(cell.value).strip():
                    row_values.append(_xls_cell_text(cell, workbook.datemode))
            if row_values:
                parts.append(" ".join(row_values))
    return "\n".join(parts) if parts else None


def _load_xlsx(file_path: Path) -> Optional[str]:
    from openpyxl import load_workbook

    wb = load_workbook(str(file_path), data_only=True, read_only=True)
    parts = []
    for ws in wb.worksheets:
        ws.reset_dimensions()
        for row in ws.iter_rows():
            row_values = []
            for cell in row:
                if cell.value is not None and str(cell.value).strip():
                    row_values.append(str(cell.value))
            if row_values:
                parts.append(" ".join(row_values))
    wb.close()
    return "\n".join(parts) if parts else None


def _split_rtf_footnotes(rtf: str):
    body, notes, pos = [], [], 0
    for match in re.finditer(r"\{\\footnote(?![a-zA-Z])", rtf):
        if match.start() < pos:
            continue
        depth, end = 0, match.start()
        while end < len(rtf):
            ch = rtf[end]
            if ch == "\\":
                end += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        body.append(rtf[pos:match.start()])
        notes.append("{" + rtf[match.end():end + 1])
        pos = end + 1
    body.append(rtf[pos:])
    return "".join(body), notes


def _rtf_text(rtf_content: str) -> str:
    from striprtf.striprtf import rtf_to_text

    body, notes = _split_rtf_footnotes(rtf_content)
    text = rtf_to_text(body)
    note_texts = [t.strip() for t in (rtf_to_text("{\\rtf1 " + n + "}") for n in notes) if t.strip()]
    if note_texts:
        text = text.rstrip() + "\n\nFootnotes:\n" + "\n".join(note_texts)
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _load_rtf(file_path: Path) -> Optional[str]:
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc) as f:
                rtf_content = f.read()
            text = _rtf_text(rtf_content)
            return text if text and text.strip() else None
        except UnicodeDecodeError:
            continue
    return None


def _load_md(file_path: Path) -> Optional[str]:
    text = _decode_text(Path(file_path).read_bytes())
    return text if text and text.strip() else None


LOADER_MAP = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
    ".csv": _load_csv,
    ".html": _load_html,
    ".htm": _load_html,
    ".eml": _load_eml,
    ".msg": _load_msg,
    ".xls": _load_xls,
    ".xlsx": _load_xlsx,
    ".xlsm": _load_xlsx,
    ".rtf": _load_rtf,
    ".md": _load_md,
}


def _safe_print(message):
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", "replace").decode("ascii"))


def load_single_document(file_path: Path) -> Optional[Document]:
    file_extension = file_path.suffix.lower()
    loader_fn = LOADER_MAP.get(file_extension)

    if not loader_fn:
        _safe_print(f"\033[91mFailed---> {file_path.name} (extension: {file_extension})\033[0m")
        logger.error(f"Unsupported file type: {file_path.name} (extension: {file_extension})")
        return None

    try:
        content = loader_fn(file_path)

        if not content:
            _safe_print(f"\033[91mFailed---> {file_path.name} (No content extracted)\033[0m")
            logger.error(f"No content extracted: {file_path.name}")
            return None

        content_hash = compute_content_hash(content)
        metadata = extract_document_metadata(file_path, content_hash)
        _safe_print(f"Loaded---> {file_path.name}")
        return Document(page_content=content, metadata=metadata)

    except (OSError, UnicodeDecodeError) as e:
        _safe_print(f"\033[91mFailed---> {file_path.name} (Access/encoding error)\033[0m")
        logger.error(f"File access/encoding error - File: {file_path.name} - Error: {str(e)}")
        return None
    except Exception as e:
        _safe_print(f"\033[91mFailed---> {file_path.name} (Unexpected error)\033[0m")
        logger.error(f"Unexpected error processing file: {file_path.name} - Error: {type(e).__name__}: {str(e)}")
        logging.exception("Full traceback:")
        return None


def _extraction_worker_batch(file_paths, threads=THREADS_PER_PROCESS):
    results = []

    def _process_one(file_path):
        return load_single_document(file_path)

    n_threads = max(1, min(threads, len(file_paths)))
    with ThreadPoolExecutor(n_threads) as pool:
        futures = {pool.submit(_process_one, p): p for p in file_paths}
        for future in as_completed(futures):
            try:
                doc = future.result()
                if doc is not None:
                    results.append((doc.page_content, doc.metadata))
            except Exception as e:
                path = futures[future]
                logger.error(f"Error processing document {path}: {e}")

    return results


def load_documents(source_dir: Path) -> list:
    valid_extensions = set(SUPPORTED_EXTENSIONS)
    doc_paths = [f for f in source_dir.iterdir() if f.suffix.lower() in valid_extensions]

    docs = []

    if not doc_paths:
        return docs

    ingest_threads, ingest_processes = _get_ingest_params()

    if len(doc_paths) <= ingest_processes:
        n_workers = min(ingest_threads, max(len(doc_paths), 1))

        executor = None
        try:
            executor = ThreadPoolExecutor(n_workers)
            futures = [executor.submit(load_single_document, path) for path in doc_paths]
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result is not None:
                        docs.append(result)
                except Exception as e:
                    logger.error(f"Error processing document: {e}")
        except Exception as e:
            logger.error(f"Error in document loading executor: {e}")
            raise
        finally:
            if executor:
                executor.shutdown(wait=True, cancel_futures=True)
    else:
        n_procs = min(ingest_processes, len(doc_paths))
        threads_each = max(1, min(THREADS_PER_PROCESS, ingest_threads))
        logger.info(f"Loading {len(doc_paths)} documents with {n_procs} processes \u00b7 {threads_each} threads each")

        chunks = [[] for _ in range(n_procs)]
        for i, chunk in enumerate(doc_paths):
            chunks[i % n_procs].append(chunk)

        try:
            with ProcessPoolExecutor(n_procs) as executor:
                futures = [executor.submit(_extraction_worker_batch, chunk, threads_each) for chunk in chunks]
                for future in as_completed(futures):
                    try:
                        batch_results = future.result()
                        for content, metadata in batch_results:
                            docs.append(Document(page_content=content, metadata=metadata))
                    except BrokenProcessPool:
                        raise
                    except Exception as e:
                        logger.error(f"Error in extraction worker: {e}")
        except Exception as e:
            logger.error(f"Error in multi-process document loading: {e}")
            raise

    return docs


def split_documents(documents=None, text_documents_pdf=None, chunk_size=None, chunk_overlap=None):
    try:
        print("\nSplitting documents into chunks.")

        if chunk_size is None or chunk_overlap is None:
            from core.config import get_config
            config = get_config()
            chunk_size = chunk_size if chunk_size is not None else config.database.chunk_size
            chunk_overlap = chunk_overlap if chunk_overlap is not None else config.database.chunk_overlap

        text_splitter = FixedSizeTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        texts = []

        if documents:
            texts = text_splitter.split_documents(documents)

        if text_documents_pdf:
            processed_pdf_docs = []
            for doc in text_documents_pdf:
                chunked_docs = add_pymupdf_page_metadata(
                    doc,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                processed_pdf_docs.extend(chunked_docs)
            texts.extend(processed_pdf_docs)

        normalized = []
        for doc in texts:
            cleaned = normalize_text(doc.page_content, preserve_whitespace=True)
            if cleaned is None:
                logger.warning(f"Dropping chunk with empty content after normalization "
                               f"(source: {doc.metadata.get('file_name', 'unknown')})")
                continue
            doc.page_content = cleaned
            normalized.append(doc)

        texts = normalized
        print(f"Total chunks after splitting and normalization: {len(texts)}")

        return texts

    except Exception as e:
        logging.exception("Error during document splitting")
        logger.error(f"Error type: {type(e)}")
        raise
