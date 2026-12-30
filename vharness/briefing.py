"""One discovery command before the first model call: what is in the task container, as a compact Vietnamese text.

The text is appended to the instruction and resent with every model call, so it only holds what the model would
otherwise look up in its first steps: the file map, small session or token files, the full text of the documents
the instruction names, and the tools that exist. Discovery is generic: it looks at file types and at the paths that
occur in the instruction, never at what the task is about.

`DISCOVERY_SCRIPT` runs inside the container with the standard library and poppler only. It only reads, and its
output depends on nothing but the files and the instruction (sorted walks, no clock or temp names in the text).
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
import shlex
import zlib

ROOT = "/app"
KILL_GRACE_SEC = 4                  # Harbor's timeout minus the in-container one
PROBE_MARGIN_SEC = 8                # stop starting new file probes this long before the in-container timeout
MAX_INSTRUCTION_CHARS = 60_000      # one bash argument may not exceed 128 KB; this one is compressed on top

DISCOVERY_SCRIPT = r'''
import base64, importlib.util, json, os, re, shutil, stat, subprocess, sys, time, unicodedata, zipfile, zlib
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

CFG = json.loads(zlib.decompress(base64.b64decode(sys.argv[1])))
ROOT, LIMIT = CFG["root"].rstrip("/"), CFG["max_chars"]
OUTPUT = ROOT + "/output"
TEXT = unicodedata.normalize("NFC", CFG["instruction"])
STOP_AT = time.monotonic() + CFG["probe_sec"]     # safety net for pathological trees only

MAX_FILES = 5000            # files looked at
MAX_PROBES = 150            # files opened for page, sheet and line counts
MAX_NAMES = 500             # file names occurring in the instruction that are checked closely
MAX_DOCS = 30               # named documents opened for their text
MAX_MAP_LINES = 40
MAX_MAP_CHARS = 2500
GROUP_ABOVE = (8, 4, 1)     # collapse a type in a directory above this many files; next value if still too long
MAX_SECRET_BYTES, MAX_SECRETS = 512, 6
MAX_READ = 20_000_000       # bytes of one file or zip member read into memory
MAX_PDF_PAGES = 50
MIN_PAGE_CHARS = 20         # a page with less text than this counts as a scan
DATA_FULL, DATA_HEAD = 1500, 600    # named data files: whole when this short, else only the head
MIN_DOC = 300               # do not start a document in less room than this
IMAGES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
DATA = {".csv", ".tsv", ".log", ".jsonl", ".ndjson", ".json", ".sql", ".xml", ".html", ".htm"}
TOOLS = "pdftotext pdftoppm libreoffice xdotool import convert curl jq tesseract node sqlite3".split()
MODULES = "openpyxl docx PIL pypdf pandas".split()


def clean(text):
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text).replace("\r\n", "\n").replace("\r", "\n")
    return re.sub("[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff\ufeff]", "\ufffd", text.lstrip("\ufeff"))


def one_line(text, limit):
    text = " ".join(clean(text).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def human(size):
    if size < 1024:
        return "%d B" % size
    return "%d KB" % round(size / 1024) if size < 1024 * 1024 else "%.1f MB" % (size / 1048576)


def quote(path):
    return path if re.fullmatch(r"[\w@%+=:,./-]+", path) else "'" + path.replace("'", "'\\''") + "'"


# ---- files

class File:
    def __init__(self, path, size):
        self.path, self.size = path, size
        self.rel = path[len(ROOT) + 1:]
        self.folder, self.name = os.path.split(self.rel)
        self.ext = os.path.splitext(self.name)[1].lower()
        self.kind, self.note, self.named, self.secret = "", "", False, None
        self.pages, self.scan = [], False


def walk():
    """Regular files under ROOT (not the output), folders that are listed but not entered, and whether all were seen."""
    files, closed = [], []
    for folder, dirs, names in os.walk(ROOT):
        dirs.sort()
        for name in list(dirs):
            path = os.path.join(folder, name)
            if path == OUTPUT:
                dirs.remove(name)
            elif name.startswith(".") or name in ("node_modules", "__pycache__") or os.path.islink(path):
                dirs.remove(name)
                closed.append(path[len(ROOT) + 1:] + "/")
        for name in sorted(names):
            path = os.path.join(folder, name)
            try:
                info = os.stat(path)
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):      # opening a pipe or a device could block
                files.append(File(path, info.st_size))
            if len(files) >= MAX_FILES:
                return files, closed, False
    return files, closed, True


def is_named(file):
    """The instruction holds this file name, alone or after a path that ends the same way as the real one."""
    name, path = (unicodedata.normalize("NFC", s) for s in (file.name, "/" + file.path.lstrip("/")))
    bare = "." in name.strip(".")               # a bare name without extension may be an ordinary word
    for match in re.finditer(("" if bare else "(?<=/)") + re.escape(name) + r"(?![\w/-])(?!\.\w)", TEXT):
        before = TEXT[max(0, match.start() - 500):match.start()][::-1]
        if re.match(r"[\w.-]", before):
            continue
        prefix = re.match(r"[^\s`'\"“”‘’()<>\[\]{},;:|*]*", before)[0][::-1]
        if not prefix:
            return True
        written = re.sub(r"^(\.{0,2}/)+", "", prefix) + name
        if not prefix.startswith("//") and path.endswith(written) and path[-len(written) - 1] in "/ ":
            return True
    return False


def mark_named(files):
    """Sets `named`; returns whether every name was compared with the instruction."""
    checked = 0
    for file in files:
        if ("" if "." in file.name.strip(".") else "/") + unicodedata.normalize("NFC", file.name) not in TEXT:
            continue
        if checked >= MAX_NAMES or time.monotonic() > STOP_AT:
            return False
        checked += 1
        file.named = is_named(file)
    return True


def read(path, limit=MAX_READ):
    with open(path, "rb") as handle:
        return handle.read(limit)


def decode(data):
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace")
    return data.decode("utf-8", "replace")


def looks_like_text(data):
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return True
    return b"\0" not in data and decode(data).count("\ufffd") <= len(data) // 20 + 1


# ---- PDF

def pdf_pages(path):
    """Text of each page; [] when it cannot be read."""
    command = ["pdftotext", "-layout", "-enc", "UTF-8", "-l", str(MAX_PDF_PAGES), path, "-"]
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    return done.stdout.decode("utf-8", "replace").split("\f")[:-1]


def has_text(page):
    seen = re.sub(r"\s", "", page)
    # A font without a character map comes out as control or private-use characters.
    broken = len(re.findall("[\x00-\x1f\x7f-\x9f\ue000-\uf8ff\ufffd]", seen))
    return len(seen) >= MIN_PAGE_CHARS and broken <= len(seen) * 0.3


def pages_with_images(path):
    try:
        done = subprocess.run(["pdfimages", "-list", "-l", str(MAX_PDF_PAGES), path], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted({int(n) for n in re.findall(r"^\s*(\d+)\s+\d+\s+image", done.stdout.decode("utf-8", "replace"), re.M)})


def squeeze(page):
    """Shorten the blank runs of `pdftotext -layout` but keep columns aligned.

    Between two paragraphs of prose, the character columns that are blank in every line are reduced to at most two.
    """
    out, block = [], []

    def flush():
        width = max((len(line) for line in block), default=0)
        keep, run = [], 0
        for i in range(width):
            run = run + 1 if all(i >= len(line) or line[i] == " " for line in block) else 0
            if run <= 2 and not (run and not keep):
                keep.append(i)
        out.extend("".join(line[i] for i in keep if i < len(line)).rstrip() for line in block)
        block.clear()

    for line in page.expandtabs(8).split("\n"):
        line = line.rstrip()
        body = line.lstrip()
        if body and len(body) >= 40 and len(line) - len(body) < 8 and "  " not in body:
            flush()
            out.append(body)
        else:
            block.append(line)
    flush()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n")


# ---- office files (zip + XML)

def member(archive, name):
    with archive.open(name) as handle:
        return handle.read(MAX_READ)


def local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def xml_part(archive, name):
    return ET.fromstring(member(archive, name))


def get(node, name, default=None):
    """Attribute by local name; `node` may be None."""
    return next((v for k, v in node.attrib.items() if local(k) == name), default) if node is not None else default


def child(node, *path):
    for name in path:
        node = next((c for c in node if local(c.tag) == name), None) if node is not None else None
    return node


def switch(properties, *names):
    """On/off property such as <w:strike w:val="0"/>: True, False, or None when it is not there."""
    found = [get(child(properties, n), "val", "1") for n in names if child(properties, n) is not None]
    return any(v not in ("0", "false", "off") for v in found) if found else None


SYMBOLS = {"FC": "✓", "FE": "☑", "FB": "✗", "FD": "☒", "A8": "☐", "6F": "☐"}      # Wingdings
MARKS = {"strike": "~~%s~~ [gạch bỏ]", "deleted": "~~%s~~ [đã xoá]", "hidden": "[chữ ẩn: %s]"}


class OfficeText:
    """Text of docx and pptx parts, with what a reader of the page would see beside the plain characters.

    Struck, deleted and hidden text is marked, notes and comments stand where they are referenced. `gaps` collects
    what could not be turned into text. Both formats use the same local names for paragraphs, runs and tables.
    """

    def __init__(self):
        self.gaps, self.notes, self.used = [], {}, set()
        self.styles, self.bullets = {}, set()

    def gap(self, text):
        if text not in self.gaps:
            self.gaps.append(text)

    def load_styles(self, root):
        for style in root.iter():
            if local(style.tag) == "style":
                self.styles[get(style, "styleId")] = style

    def load_bullets(self, root):
        """(numId, level) of the lists that have a bullet instead of a number."""
        lists = {}
        for item in root:
            if local(item.tag) == "abstractNum":
                lists[get(item, "abstractNumId")] = {get(lvl, "ilvl") for lvl in item if local(lvl.tag) == "lvl"
                                                     and get(child(lvl, "numFmt"), "val") == "bullet"}
        for item in root:
            if local(item.tag) == "num" and child(item, "lvlOverride") is None:
                self.bullets |= {(get(item, "numId"), level) for level in lists.get(get(child(item, "abstractNumId"), "val"), ())}

    def styled(self, name, look):
        """First answer of `look(style)` along the basedOn chain."""
        for _ in range(20):
            style = self.styles.get(name)
            if style is None:
                return None
            found = look(style)
            if found is not None:
                return found
            name = get(child(style, "basedOn"), "val")
        return None

    def run_mark(self, properties, paragraph_style):
        for mark, names in (("strike", ("strike", "dstrike")), ("hidden", ("vanish",))):
            found = switch(properties, *names)
            for style in (get(child(properties, "rStyle"), "val"), paragraph_style):
                if found is None:
                    found = self.styled(style, lambda s: switch(child(s, "rPr"), *names))
            if found:
                return mark
        return "strike" if get(properties, "strike") in ("sngStrike", "dblStrike") else None       # pptx

    def list_label(self, properties, style):
        if child(properties, "buAutoNum") is not None:      # pptx
            number = ("", "")
        else:
            node = child(properties, "numPr")
            if node is None:
                node = self.styled(style, lambda s: child(s, "pPr", "numPr"))
            number = (get(child(node, "numId"), "val", "0"), get(child(node, "ilvl"), "val", "0"))
        if number[0] == "0":
            return ""
        if number in self.bullets:
            return "- "
        self.gap("số thứ tự tự động chỉ ghi được là \"#.\"")
        return "#. "

    def runs(self, node, style, mark, out):
        """Appends (mark, text) pieces of a paragraph."""
        for item in node:
            name = local(item.tag)
            if name in ("t", "delText"):
                out.append((mark, item.text or ""))
            elif name == "r":
                self.runs(item, style, mark or self.run_mark(child(item, "rPr"), style), out)
            elif name in ("del", "moveFrom"):
                self.runs(item, style, "deleted", out)
            elif name in ("tab", "br", "cr", "noBreakHyphen"):
                out.append((mark, {"tab": "\t", "noBreakHyphen": "-"}.get(name, "\n")))
            elif name == "sym":
                code = (get(item, "char") or "").upper()
                known = SYMBOLS.get(code[-2:]) if get(item, "font") == "Wingdings" else None
                out.append((mark, known or "[ký hiệu %s %s]" % (get(item, "font"), code)))
            elif name in ("footnoteReference", "endnoteReference", "commentReference"):
                key = (name[:-9], get(item, "id"))
                if key in self.notes:
                    self.used.add(key)
                    out.append((None, " " + self.notes[key]))
                else:
                    self.gap("có chú thích hoặc bình luận không đọc được")
            elif name == "txbxContent":
                inner = []
                self.blocks(item, mark, inner)
                out.append((None, " [khung chữ: %s]" % " / ".join(t for t in inner if t.strip())))
            elif name not in ("pPr", "rPr", "instrText", "delInstrText", "Fallback"):
                if name == "oMath":
                    self.gap("có công thức toán, chữ có thể sai cấu trúc")
                self.runs(item, style, mark, out)

    def paragraph(self, node, mark):
        properties, pieces = child(node, "pPr"), []
        style = get(child(properties, "pStyle"), "val")
        self.runs(node, style, mark, pieces)
        merged = []
        for kind, text in pieces:
            if merged and merged[-1][0] == kind:
                merged[-1][1] += text
            else:
                merged.append([kind, text])
        text = ""
        for kind, part in merged:
            core = part.strip()
            if kind and core:
                start = part.index(core)
                part = part[:start] + MARKS[kind] % core + part[start + len(core):]
            text += part
        return (self.list_label(properties, style) + text if text.strip() else "").rstrip()

    def row(self, node, mark):
        if child(node, "trPr", "del") is not None:
            mark = "deleted"
        cells = []

        def collect(parent):
            for cell in parent:
                if local(cell.tag) != "tc":
                    if local(cell.tag) in ("sdt", "sdtContent", "customXml", "ins"):
                        collect(cell)
                    continue
                inner, properties = [], child(cell, "tcPr")
                self.blocks(cell, "deleted" if child(properties, "cellDel") is not None else mark, inner)
                text = " / ".join(" ".join(t.split()) for t in inner if t.strip())
                merge = child(properties, "vMerge")
                if not text and (merge is not None and get(merge, "val") != "restart" or get(cell, "vMerge") == "1"):
                    text = "(như trên)"
                span = get(child(properties, "gridSpan"), "val", "1")
                cells.extend([text] + [""] * (min(int(span), 50) - 1 if span.isdigit() else 0))
        collect(node)
        return " | ".join(cells)

    def blocks(self, node, mark, out):
        """Paragraphs as lines, table rows as `a | b`."""
        for item in node:
            name = local(item.tag)
            if name == "p":
                out.append(self.paragraph(item, mark))
            elif name == "tr":
                out.append(self.row(item, mark))
            elif name not in ("Fallback", "tblPr", "tcPr", "sectPr", "sdtPr"):
                if name == "altChunk":
                    self.gap("có tài liệu lồng bên trong")
                self.blocks(item, mark, out)

    def flat(self, node):
        out = []
        self.blocks(node, None, out)
        return " / ".join(" ".join(t.split()) for t in out if t.strip())

    def part(self, archive, name, use):
        """`use(root)` for a part; a damaged one becomes a gap instead of losing the document."""
        try:
            use(xml_part(archive, name))
        except Exception:
            self.gap("không đọc được " + name)


def docx_text(archive, names, reader):
    def parts(pattern):
        return sorted(n for n in names if re.fullmatch(r"word/(%s)\d*\.xml" % pattern, n))

    def load_notes(root):
        for note in root:
            kind = local(note.tag)
            if kind not in ("footnote", "endnote", "comment") or get(note, "type", "normal") != "normal":
                continue
            text = reader.flat(note)
            label = {"footnote": "chú thích", "endnote": "chú thích cuối"}.get(kind) or \
                "bình luận" + (" của " + get(note, "author") if get(note, "author") else "")
            if text:
                reader.notes[kind, get(note, "id")] = "[%s: %s]" % (label, text)
            else:
                reader.notes[kind, get(note, "id")] = ""
    for name in parts("styles"):
        reader.part(archive, name, reader.load_styles)
    for name in parts("numbering"):
        reader.part(archive, name, reader.load_bullets)
    for name in parts("footnotes|endnotes|comments"):
        reader.part(archive, name, load_notes)
    out, edges = [], []
    for pattern, label in (("header", "đầu trang"), ("footer", "chân trang")):
        for name in parts(pattern):
            reader.part(archive, name, lambda root: edges.append("[%s: %s]" % (label, reader.flat(root))))
    out += [e for i, e in enumerate(edges) if e not in edges[:i] and not e.endswith(": ]")]
    main = parts("document")
    for name in main:
        reader.blocks(xml_part(archive, name), None, out)
    return out + [text for key, text in reader.notes.items() if key not in reader.used and text] if main else []


def pptx_text(archive, names, reader):
    def related(name):
        """(kind, part) of every relationship of a part, in file order."""
        folder, base = name.rsplit("/", 1)
        rels = "%s/_rels/%s.rels" % (folder, base)
        found = {}
        if rels in names:
            for rel in xml_part(archive, rels):
                target = get(rel, "Target", "")
                path = target.lstrip("/") if target.startswith("/") else os.path.normpath(folder + "/" + target)
                found[get(rel, "Id")] = (get(rel, "Type", "").rsplit("/", 1)[-1], path)
        return found

    slides = []
    if "ppt/presentation.xml" in names:
        targets = related("ppt/presentation.xml")
        for item in xml_part(archive, "ppt/presentation.xml").iter():
            if local(item.tag) == "sldId":          # carries two ids; the relationship is the namespaced one
                key = next((v for k, v in item.attrib.items() if k.endswith("}id")), None)
                if key in targets:
                    slides.append(targets[key][1])
    if not slides:
        slides = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                        key=lambda n: int(re.findall(r"\d+", n)[0]))
    out = []

    def notes(root):
        shapes = [s for s in root.iter() if local(s.tag) == "sp"]
        texts = [reader.flat(s) for s in shapes
                 if not any(local(x.tag) == "ph" and get(x, "type") in ("sldNum", "dt", "hdr", "ftr") for x in s.iter())]
        if any(texts):
            out.append("[ghi chú của slide: %s]" % " / ".join(t for t in texts if t))

    def comments(root):
        for item in root.iter():
            text = item.text if local(item.tag) == "text" else reader.flat(item) if local(item.tag) == "txBody" else ""
            if text and text.strip():
                out.append("[bình luận: %s]" % " ".join(text.split()))
    for i, name in enumerate(slides, 1):
        def slide(root):
            out.append("--- slide %d%s ---" % (i, " (ẩn)" if get(root, "show") in ("0", "false") else ""))
            reader.blocks(root, None, out)
        reader.part(archive, name, slide)
        for kind, part in related(name).values():
            if kind == "notesSlide":
                reader.part(archive, part, notes)
            elif kind == "comments":
                reader.part(archive, part, comments)
    return out


def office_text(path):
    """(text, what the text lacks)"""
    reader = OfficeText()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        slides = any(n.startswith("ppt/") for n in names)
        out = (pptx_text if slides else docx_text)(archive, names, reader)
        for pattern, label in (("media", "ảnh nhúng"), ("charts", "biểu đồ"), ("diagrams", "sơ đồ"), ("embeddings", "tệp nhúng")):
            count = sum(1 for n in names if re.fullmatch(r"(word|ppt)/%s/%s[^/]+" % (pattern, {
                "charts": r"chart\d+\.", "diagrams": r"data\d+\."}.get(pattern, "")), n))
            if count:
                reader.gap("có %d %s" % (count, label))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip(), reader.gaps


def pdf_has_annotations(path):
    """Comments, stamps, strike-outs or form fields that a PDF reader shows on top of the text layer."""
    data = read(path)
    chunks, room = [data], MAX_READ
    for match in re.finditer(rb"/ObjStm\b", data):          # objects may sit in compressed streams
        start = data.find(b"stream", match.end(), match.end() + 1000)
        if start < 0 or room <= 0:
            continue
        start += 6
        start += 2 if data[start:start + 2] == b"\r\n" else 1
        try:
            chunks.append(zlib.decompressobj().decompress(data[start:], min(room, 2_000_000)))
            room -= len(chunks[-1])
        except zlib.error:
            pass
    kinds = rb"/Subtype\s*/(Text|FreeText|StrikeOut|Highlight|Underline|Squiggly|Stamp|Ink|Caret|Redact|Line|Square|Circle|Polygon|PolyLine|Widget)\b"
    return any(re.search(kinds, chunk) for chunk in chunks)


def column_number(letters):
    value = 0
    for letter in letters:
        value = value * 26 + ord(letter) - 64
    return value


def sheet_list(path):
    """`name (A1:E96)` per sheet."""
    with zipfile.ZipFile(path) as archive:
        targets = {r.get("Id"): r.get("Target") for r in ET.fromstring(member(archive, "xl/_rels/workbook.xml.rels"))}
        found = []
        for sheet in ET.fromstring(member(archive, "xl/workbook.xml")).iter():
            if local(sheet.tag) != "sheet":
                continue
            target = next((targets.get(v) for k, v in sheet.attrib.items() if local(k) == "id"), None) or ""
            part = target.lstrip("/") if target.startswith("/") else "xl/" + target
            extent = ""
            if part in archive.namelist():
                xml = member(archive, part).decode("utf-8", "replace")
                match = re.search(r"<(?:\w+:)?dimension ref=\"([A-Z]+\d+:[A-Z]+\d+)\"", xml)
                extent = match[1] if match else ""
                if not extent:          # some writers leave the extent out
                    cells = re.findall(r"<(?:\w+:)?c r=\"([A-Z]+)(\d+)\"", xml)
                    if cells:
                        extent = "A1:%s%d" % (max({c for c, _ in cells}, key=column_number), max(int(r) for _, r in cells))
            hidden = ", ẩn" if sheet.get("state", "visible") != "visible" else ""
            found.append("%s (%s%s)" % (one_line(sheet.get("name", ""), 40), extent or "trống", hidden))
    return found


# ---- looking into the files

def probe(file):
    """Fills kind, note and, for PDFs, the page texts. Whatever goes wrong only loses the note."""
    try:
        if time.monotonic() > STOP_AT:
            return
        head = read(file.path, 4096)
        if file.ext in IMAGES:
            file.kind = "image"
        elif head.startswith(b"%PDF-"):
            file.kind = "pdf"
            file.pages = pdf_pages(file.path)
            if file.pages:
                file.scan = not any(has_text(p) for p in file.pages)
                count = len(file.pages)
                file.note = "%s%d trang%s" % ("≥" if count >= MAX_PDF_PAGES else "", count, ", scan" if file.scan else "")
        elif head.startswith(b"PK") and file.ext in (".xlsx", ".xlsm"):
            file.kind = "sheet"
            if file.size <= MAX_READ:
                sheets = sheet_list(file.path)
                file.note = "sheet: " + ", ".join(sheets[:8]) + (" và %d sheet nữa" % (len(sheets) - 8) if len(sheets) > 8 else "")
        elif head.startswith(b"PK") and file.ext in (".docx", ".docm", ".pptx", ".pptm"):
            file.kind = "office"
        elif head and looks_like_text(head):
            file.kind = "text"
            if file.size <= MAX_READ:
                text = decode(read(file.path))
                file.note = "%d dòng" % len(text.splitlines())
                if "\ufffd" in text:
                    file.note += ", không phải UTF-8"
                if file.ext in (".csv", ".tsv", ".txt", ".log") and not file.named:   # named: shown below
                    first = next((line for line in text.splitlines() if line.strip()), "")
                    file.note += ", dòng đầu: " + one_line(first, 160 if file.ext in (".csv", ".tsv") else 70)
                if file.name.startswith(".") and file.size <= MAX_SECRET_BYTES and "\ufffd" not in clean(text):
                    file.secret = clean(text).strip("\n")
        elif head and b"\0" not in head and file.ext in DATA | {".txt", ".md"}:
            file.kind, file.note = "legacy", "không phải UTF-8"
    except Exception:
        pass


# ---- the sections

def describe_group(files):
    sizes = sorted(f.size for f in files)
    low, high = human(sizes[0]), human(sizes[-1])
    if low[-2:] == high[-2:]:
        low = low.split()[0]
    size = high if low == high.split()[0] or sizes[0] == sizes[-1] else low + "–" + high
    text = "%d tệp %s, %s: %s … %s" % (len(files), files[0].ext or "không đuôi", size,
                                       one_line(files[0].name, 60), one_line(files[-1].name, 60))
    paged = [f for f in files if f.pages]
    if paged:
        counts = sorted({len(f.pages) for f in paged})
        text += "; %s trang/tệp" % (counts[0] if len(counts) == 1 else "%d–%d" % (counts[0], counts[-1]))
        scans = [f for f in paged if f.scan]
        if len(scans) == len(files):
            text += ", đều là scan"
        elif scans:
            plain = [f for f in paged if not f.scan]
            text += ", %d scan" % len(scans)
            for label, few in (("scan", scans), ("có chữ", plain)):
                if 0 < len(few) <= 4:
                    text += " (%s: %s)" % (label, ", ".join(one_line(f.name, 60) for f in few))
                    break
    notes = {f.note.split("dòng đầu: ", 1)[1] for f in files if "dòng đầu: " in f.note}
    if len(notes) == 1 and files[0].ext in (".csv", ".tsv"):
        text += "; cùng dòng đầu: " + notes.pop()
    return text


def file_map(files, group_above):
    lines = []
    folders = {}
    for file in files:
        folders.setdefault(file.folder, []).append(file)
    for folder in sorted(folders):
        inside = folders[folder]
        if group_above is None:
            kinds = {}
            for file in inside:
                kinds[file.ext or "không đuôi"] = kinds.get(file.ext or "không đuôi", 0) + 1
            lines.append("%s/: %d tệp (%s), %s" % (one_line(folder, 120) or ".", len(inside),
                         ", ".join("%s %d" % kv for kv in sorted(kinds.items())[:8]), human(sum(f.size for f in inside))))
            continue
        lines.append("%s/" % (one_line(folder, 120) or "."))
        groups = {}
        for file in inside:
            if not file.named:
                groups.setdefault(file.ext, []).append(file)
        done = set()
        for file in inside:
            group = groups.get(file.ext, [])
            if file.named or len(group) <= group_above:
                lines.append("- %s%s — %s%s" % ("[đề nêu] " if file.named else "", one_line(file.name, 100),
                                                human(file.size), ", " + file.note if file.note else ""))
            elif file.ext not in done:
                done.add(file.ext)
                lines.append("- " + describe_group(group))
    return lines


def map_section(files, closed, complete, room):
    listed = [f for f in files if f.secret is None]
    for level in GROUP_ABOVE + (None,):
        lines = file_map(listed, level)
        if len(lines) <= MAX_MAP_LINES and sum(len(s) + 1 for s in lines) <= room:
            break
    kept, used = [], 0
    for line in lines[:MAX_MAP_LINES]:
        used += len(line) + 1
        if used > room:
            break
        kept.append(line)
    if len(kept) < len(lines):
        kept.append("(đã cắt %d dòng; xem đủ: find %s -type f)" % (len(lines) - len(kept), quote(ROOT)))
    if closed:
        kept.append("Không liệt kê bên trong: " + ", ".join(one_line(c, 60) for c in closed[:8])
                    + (" và %d thư mục nữa" % (len(closed) - 8) if len(closed) > 8 else ""))
    if any(f.scan for f in listed):
        kept.append("PDF ghi \"scan\" không có lớp chữ: phải xem từng trang bằng view_image, \"<tệp>.pdf[0]\" là trang 1.")
    total = "%s%d tệp" % ("" if complete else "hơn ", len(files))
    return ["## Tệp trong %s (%s)" % (ROOT, total)] + kept + [output_line()]


def output_line():
    if not os.path.isdir(OUTPUT):
        return "output/ chưa tồn tại."
    found = []
    for folder, dirs, names in os.walk(OUTPUT):
        dirs.sort()
        inside = folder[len(OUTPUT) + 1:]
        found += [os.path.join(inside, n) for n in sorted(names)]
        if inside and not dirs and not names:
            found.append(inside + "/")
        if len(found) > 200:
            break
    found = sorted(one_line(f, 100) for f in found)
    if not found:
        return "output/ đã có, đang trống."
    return "output/ đã có: " + ", ".join(found[:10]) + (" và các mục khác" if len(found) > 10 else "")


def secret_section(files):
    lines = []
    secrets = [f for f in files if f.secret is not None]
    for file in secrets[:MAX_SECRETS]:
        path = quote(file.path)
        if "\n" in file.secret:
            lines += [path + ":", file.secret]
            continue
        lines.append("%s: %s" % (path, file.secret))
        if re.fullmatch(r"[\w.-]+=[^\s=;][^\s;]*", file.secret):
            lines.append("  nếu là cookie: curl -H \"Cookie: $(cat %s)\" URL" % path)
    if len(secrets) > MAX_SECRETS:
        lines.append("và %d tệp ẩn nhỏ khác (ls -la)" % (len(secrets) - MAX_SECRETS))
    return ["", "## Tệp ẩn nhỏ (nguyên văn)"] + lines if lines else []


def tool_section():
    def split(names, present):
        have = [n for n in names if present(n)]
        lack = [n for n in names if n not in have]
        return (", ".join(have) or "không có") + (" (thiếu: %s)" % ", ".join(lack) if lack else "")

    def importable(name):
        try:
            return importlib.util.find_spec(name) is not None
        except Exception:
            return False
    lines = ["", "## Công cụ", "Lệnh có: " + split(TOOLS, shutil.which), "Module Python có: " + split(MODULES, importable)]
    try:
        screens = sorted(re.findall(r"^X(\d+)$", "\n".join(os.listdir(CFG["x11"])), re.M), key=int)
    except OSError:
        screens = []
    lines.append("Màn hình X: " + (", ".join("DISPLAY=:" + s for s in screens) or "không có"))
    return lines


def document(file):
    """(text, how to read on, label when complete, what the text lacks) of a named file, None without text."""
    path = quote(file.path)
    if file.kind == "pdf":
        if not file.pages:
            return None
        blank = [i for i, page in enumerate(file.pages) if not has_text(page)]
        if len(blank) == len(file.pages):
            return None
        pages = [clean(squeeze(page)) for page in file.pages]
        text = pages[0]
        for i, page in enumerate(pages[1:], 2):
            text += "\n--- trang %d ---\n%s" % (i, page)
        gaps = []
        if blank:
            gaps.append("trang %s không có chữ, phải xem bằng view_image (\"%s[%d]\")" % (
                ", ".join(str(i + 1) for i in blank[:10]) + ("…" if len(blank) > 10 else ""), file.path, blank[0]))
        pictures = [n for n in pages_with_images(file.path) if n - 1 not in blank]
        if pictures:
            gaps.append("trang %s có hình ảnh, xem thêm bằng view_image (\"%s[%d]\")" % (
                ", ".join(map(str, pictures[:10])) + ("…" if len(pictures) > 10 else ""), file.path, pictures[0] - 1))
        if len(file.pages) >= MAX_PDF_PAGES:
            gaps.append("chỉ trích %d trang đầu" % MAX_PDF_PAGES)
        if pdf_has_annotations(file.path):
            gaps.append("có chú thích hoặc ô biểu mẫu, xem trang bằng view_image (\"%s[0]\"...)" % file.path)
        return text, "pdftotext -layout {page}%s -" % path, "đủ lớp chữ, không hiện nét gạch hay hình vẽ", gaps
    if file.kind == "office" and file.size <= MAX_READ:
        text, gaps = office_text(file.path)
        if gaps:
            gaps.append("phải mở tệp để xem, vd. chuyển sang PDF bằng libreoffice")
        whole = "toàn văn" if file.ext.startswith(".doc") else "đủ chữ trên slide, ghi chú, bình luận"
        return (text, "mở tệp bằng Python, gồm cả chú thích, bình luận và chữ bị gạch", whole, gaps) if text or gaps else None
    if file.kind == "text" and file.size <= MAX_READ:
        lines = [line.rstrip() for line in clean(decode(read(file.path))).split("\n")]
        text = "\n".join(lines).rstrip("\n")
        gaps = ["có byte không phải UTF-8 hoặc ký tự điều khiển, đã thay bằng \ufffd"] if "\ufffd" in text else []
        return text, "tail -n +{line} %s" % path, "toàn văn", gaps
    return None


def cut(text, room):
    """Whole lines that fit; a single line that does not fit is split."""
    if len(text) <= room:
        return text
    end = text.rfind("\n", 0, room + 1)
    return text[:end] if end > room // 2 else text[:room]


def document_section(files, room):
    lines = ["", "## Nội dung tài liệu đề nêu tên"]
    room -= sum(len(s) + 1 for s in lines)
    documents, skipped = [], []
    for file in files:
        if not file.named or file.secret is not None:
            continue
        if file.scan or file.kind == "image":
            continue        # the map says how to look at these
        if len(documents) >= MAX_DOCS or time.monotonic() > STOP_AT:
            skipped.append(file.path)
            continue
        try:
            found = document(file)
        except Exception:
            found = None
        if found:
            documents.append((file, *found))
        elif file.kind in ("pdf", "office", "legacy"):
            documents.append((file, "", "", "", ["không trích được chữ, hãy tự mở tệp"]))
    documents.sort(key=lambda d: (TEXT.find(unicodedata.normalize("NFC", d[0].name)), d[0].rel))
    wanted = []
    for file, text, _, _, gaps in documents:
        if file.ext in DATA and len(text) > DATA_FULL:
            text = cut(text, DATA_HEAD)
        # title, gaps and the note about a cut
        wanted.append((len(text), 2 * len(file.path) + sum(len(r) + 2 for r in gaps) + 150))
    # Short documents get all they need; the long ones share the rest evenly.
    share, left, open_count = {}, room, len(documents)
    for i in sorted(range(len(documents)), key=lambda i: (wanted[i][0], i)):
        size, extra = wanted[i]
        share[i] = max(0, min(size, left // open_count - extra))
        left -= share[i] + extra
        open_count -= 1
    for i, (file, text, more, complete, gaps) in enumerate(documents):
        part = text
        if share[i] < len(text):
            if share[i] < min(MIN_DOC, len(text)):
                skipped.append(file.path)
                continue
            part = cut(text, share[i])
        whole = len(part) == len(text)
        lacks = "; ".join(gaps)
        state = ("chưa đủ: " + lacks if lacks else complete) if whole else "trích" + ("; " + lacks if lacks else "")
        title = "### %s (%s)" % (file.path, state)
        block = [title] + ([part] if part else [])
        if not whole:
            page = part.count("\n--- trang ") + 1
            shown = re.sub(r"\n--- trang \d+ ---$", "", part)      # no heading of a page that is not there
            block[-1] = shown
            step = more.format(page="-f %d " % page if page > 1 else "", line=part.count("\n") + 1 if text[len(part)] != "\n"
                               else part.count("\n") + 2)
            block.append("[đã cắt: còn %d/%d ký tự; đọc tiếp: %s]" % (len(text) - len(part), len(text), step))
        lines += block
    if skipped:
        note = "Hết chỗ, chưa trích, phải tự đọc: "
        shown = ", ".join(skipped[:8]) + (" và %d tệp nữa" % (len(skipped) - 8) if len(skipped) > 8 else "")
        lines.append(note + shown)
    return lines if len(lines) > 2 else []


def main():
    if not os.path.isdir(ROOT):
        return ""
    files, closed, complete = walk()
    compared = mark_named(files)
    order = sorted(files, key=lambda f: (not f.named, not f.name.startswith("."), f.rel))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(probe, order[:MAX_PROBES]))
    head = ["# Khảo sát container lúc bắt đầu, trước mọi thay đổi của bạn (không cần dò lại; riêng tệp bạn đã sửa và %s "
            "thì phải đọc lại)" % OUTPUT]
    head += map_section(files, closed, complete, min(MAX_MAP_CHARS, LIMIT * 2 // 5))
    if not compared:
        head.append("(quá nhiều tệp: chưa đối chiếu hết tên tệp với đề)")
    head += secret_section(files) + tool_section()
    text = "\n".join(head)
    return text + "\n" + "\n".join(document_section(files, LIMIT - len(text) - 1))


result = main().strip().encode("utf-8", "replace")
print("VHBRIEF " + base64.b64encode(result).decode() + " VHEND")
'''

_RESULT = re.compile(r"VHBRIEF ([A-Za-z0-9+/=\s]*) VHEND")
_CUT_NOTE = "\n[đã cắt phần còn lại; tự xem bằng run_shell]"


def _pack(text: str) -> str:
    return base64.b64encode(zlib.compress(text.encode("utf-8", "replace"), 9)).decode()


def discovery_command(instruction: str, *, max_chars: int, limit_sec: int, root: str = ROOT,
                      x11_dir: str = "/tmp/.X11-unix") -> str:
    """The shell command; its output holds the briefing in base64 between markers, whatever is printed around it."""
    config = _pack(json.dumps({"root": root, "x11": x11_dir, "max_chars": max_chars,
                               "instruction": instruction[:MAX_INSTRUCTION_CHARS],
                               "probe_sec": max(1, limit_sec - PROBE_MARGIN_SEC)}))
    # -I: nothing in the working directory can shadow a standard module.
    loader = "import sys,zlib,base64;exec(zlib.decompress(base64.b64decode(sys.stdin.read())))"
    return (f"printf %s {_pack(DISCOVERY_SCRIPT)} | "
            f"timeout -k 2 {limit_sec} python3 -I -c {shlex.quote(loader)} {config} 2>/dev/null")


def parse_result(stdout: str | None, max_chars: int) -> str:
    match = _RESULT.search(stdout or "")
    if not match:
        return ""
    text = base64.b64decode(match[1]).decode("utf-8", "replace")
    if len(text) > max_chars:
        text = text[:max(0, max_chars - len(_CUT_NOTE))] + _CUT_NOTE
    return text[:max(0, max_chars)]


async def build_briefing(environment, instruction: str, *, max_chars: int = 8000, timeout_sec: int = 40) -> str:
    """What the container holds, in Vietnamese, or "" when it could not be found out. Runs one command.

    The text starts with a heading and has no blank lines around it: join it to the instruction with "\\n\\n".
    """
    try:
        limit = max(1, int(timeout_sec) - KILL_GRACE_SEC)
        command = discovery_command(instruction, max_chars=max_chars, limit_sec=limit)
        result = await asyncio.wait_for(environment.exec(command, timeout_sec=int(timeout_sec)), timeout_sec + 5)
        return parse_result(result.stdout, max_chars)
    except Exception:       # CancelledError is not an Exception
        return ""
