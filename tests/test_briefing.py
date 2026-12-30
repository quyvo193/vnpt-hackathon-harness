import asyncio
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace

from vharness.briefing import build_briefing, discovery_command, parse_result

BODY = "Điều 1. Khoản chi trên 5.000.000 đồng phải có chữ ký của trưởng phòng và kế toán."

# Stand-ins, so the tests need neither poppler nor coreutils. A fake PDF holds its text after the first line.
SHIMS = {
    "timeout": '#!/bin/bash\n[ "$1" = -k ] && shift 2\nshift\nexec "$@"\n',
    "pdftotext": '#!/bin/bash\nf="${@: -2:1}"\ntail -n +2 "$f"\n',
    "pdfimages": '#!/bin/bash\nf="${@: -1}"\necho "page num type"; echo "------"\n'
                 'grep -q HASIMAGE "$f" && echo "   1     0 image    100   100"\ntrue\n',
}


def zip_file(path: Path, members: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in members.items():
            archive.writestr(name, text)


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.root = self.temp / "app"
        self.root.mkdir()
        bin_dir = self.temp / "bin"
        bin_dir.mkdir()
        for name, body in SHIMS.items():
            (bin_dir / name).write_text(body)
            (bin_dir / name).chmod(0o755)
        self.env = {**os.environ, "PATH": f"{bin_dir}:{Path(sys.executable).parent}:{os.environ['PATH']}"}

    def put(self, rel: str, content: str | bytes = "x") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        return path

    def pdf(self, rel: str, *pages: str, extra: str = "") -> Path:
        return self.put(rel, f"%PDF-1.4 {extra}\n" + "".join(p + "\f" for p in pages))

    def brief(self, instruction: str = "", max_chars: int = 8000, x11: str = "/nonexistent") -> str:
        """`/app` in the instruction stands for the temporary root, and the other way round in the result."""
        command = discovery_command(instruction.replace("/app", str(self.root)), max_chars=max_chars, limit_sec=30,
                                    root=str(self.root), x11_dir=x11)
        done = subprocess.run(["bash", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env=self.env, cwd=self.root)
        text = parse_result(done.stdout, max_chars)
        self.assertLessEqual(len(text), max_chars)
        return text.replace(str(self.root), "/app")


class MapTest(Base):
    def test_empty_root_and_output(self):
        self.assertIn("output/ chưa tồn tại", self.brief())
        (self.root / "output").mkdir()
        text = self.brief()
        self.assertIn("output/ đã có, đang trống", text)
        self.assertLess(len(text), 700)
        self.put("output/x/a.json")
        (self.root / "output/kq").mkdir()
        self.assertIn("output/ đã có: kq/, x/a.json", self.brief())

    def test_missing_root(self):
        self.root.rmdir()
        self.env["PWD"] = str(self.temp)
        command = discovery_command("", max_chars=8000, limit_sec=30, root=str(self.root))
        done = subprocess.run(["bash", "-c", command], stdout=subprocess.PIPE, text=True, env=self.env)
        self.assertEqual(parse_result(done.stdout, 8000), "")

    def test_notes_and_no_dump_of_unnamed_files(self):
        self.put("files/kho.csv", "ma,ten\n1,BIMAT\n2,b\n")
        self.put("files/ghi_chu.txt", "Dòng một\nBIMAT\n")
        self.put("files/anh.png", b"\x89PNG" + b"\0" * 2044)
        self.pdf("files/a.pdf", BODY, BODY)
        self.pdf("files/scan.pdf", "", "")
        text = self.brief("Xem thư mục /app/files/")
        self.assertIn("- kho.csv — 19 B, 3 dòng, dòng đầu: ma,ten", text)
        self.assertIn("2 dòng, dòng đầu: Dòng một", text)
        self.assertIn("- anh.png — 2 KB\n", text)
        self.assertRegex(text, r"- a\.pdf — \d+ B, 2 trang\n")
        self.assertRegex(text, r"- scan\.pdf — \d+ B, 2 trang, scan\n")
        self.assertIn("view_image", text)
        self.assertNotIn("BIMAT", text)
        self.assertNotIn("Khoản chi", text)
        self.assertNotIn("## Nội dung", text)

    def test_grouping(self):
        for i in range(12):
            self.put(f"hoa_don/hd_{i:02d}.png", b"x" * (80 + i) * 1024)
            self.pdf(f"phieu/p_{i:02d}.pdf", BODY if i == 3 else "")
        text = self.brief("Đọc hd_05.png")
        self.assertIn("- 11 tệp .png, 80–91 KB: hd_00.png … hd_11.png", text)
        self.assertIn("- [đề nêu] hd_05.png — 85 KB", text)
        self.assertRegex(text, r"12 tệp \.pdf, .*1 trang/tệp, 11 scan \(có chữ: p_03\.pdf\)")

    def test_many_folders_stay_capped(self):
        for i in range(120):
            self.put(f"d{i:03d}/a.txt")
            self.put(f"d{i:03d}/b.txt")
        text = self.brief()
        self.assertLess(len(text), 3500)
        self.assertRegex(text, r"đã cắt \d+ dòng; xem đủ: find /app -type f")
        self.assertIn("240 tệp", text)

    def test_strange_entries(self):
        self.put(".git/config", "SECRETGIT")
        self.put("a\nb.txt", "x")
        os.mkfifo(self.root / "pipe")
        (self.root / "gone").symlink_to("/nonexistent/x")
        (self.root / "loop").symlink_to(self.root)
        self.put("rong.txt", "")
        self.put("bad.pdf", "%PDF-")
        self.put("bad.xlsx", "PKxx")
        text = self.brief("bad.pdf bad.xlsx rong.txt")
        self.assertNotIn("SECRETGIT", text)
        self.assertIn("Không liệt kê bên trong: .git/, loop/", text)
        self.assertIn("a b.txt", text)
        self.assertIn("rong.txt — 0 B", text)
        self.assertIn("không trích được chữ", text)

    def test_xlsx(self):
        book = ('<workbook xmlns="m" xmlns:r="rel"><sheets><sheet name="Doanh thu" sheetId="1" r:id="r1"/>'
                '<sheet name="Phụ" sheetId="2" state="hidden" r:id="r2"/></sheets></workbook>')
        rels = ('<Relationships xmlns="p"><Relationship Id="r1" Target="worksheets/s1.xml"/>'
                '<Relationship Id="r2" Target="/xl/worksheets/s2.xml"/></Relationships>')
        zip_file(self.put("files/data.xlsx"), {
            "xl/workbook.xml": book, "xl/_rels/workbook.xml.rels": rels,
            "xl/worksheets/s1.xml": '<worksheet><dimension ref="A1:E96"/></worksheet>',
            "xl/worksheets/s2.xml": '<worksheet><sheetData><row><c r="B2"/><c r="AA3"/></row></sheetData></worksheet>'})
        self.assertIn("sheet: Doanh thu (A1:E96), Phụ (A1:AA3, ẩn)", self.brief("/app/files/data.xlsx"))


class SecretTest(Base):
    def test_cookie_and_token(self):
        self.put(".session", "session=abc123")
        self.put(".token", "tok-xyz\n")
        self.put(".big", "y" * 600)
        self.put(".gitkeep", "")
        text = self.brief("cookie trong `/app/.session`")
        self.assertIn('/app/.session: session=abc123\n  nếu là cookie: curl -H "Cookie: $(cat /app/.session)" URL', text)
        self.assertIn("/app/.token: tok-xyz\n", text)
        self.assertEqual(text.count("Cookie:"), 1)
        self.assertNotIn("yyy", text.split("## Tệp ẩn")[1])
        self.assertNotIn("## Nội dung", text)


class DocumentTest(Base):
    def test_matching(self):
        for rel in ("files/a.txt", "files/xa.txt", "files/b.txt", "kho/data.txt", "files/c.txt", "files/note", "files/ten co cach.txt"):
            self.put(rel, f"NOIDUNG<{rel}>")
        text = self.brief("Đọc a.txt, `/app/files/b.txt.` và /app/files/ten co cach.txt; ghi /app/output/data.txt; "
                          "http://h.local/c.txt; note")
        found = re.findall(r"NOIDUNG<(.*?)>", text.split("## Nội dung")[1])
        self.assertEqual(sorted(found), ["files/a.txt", "files/b.txt", "files/ten co cach.txt"])

    def test_nfd_file_name(self):
        import unicodedata
        self.put(unicodedata.normalize("NFD", "quy_chế.txt"), "NOIDUNG")
        self.assertIn("NOIDUNG", self.brief("Theo quy_chế.txt").split("## Nội dung")[1])

    def test_pdf_layout_and_pages(self):
        table = ("            Chức danh                       Vùng A                 Vùng B\n\n"
                 " Trưởng phòng                          1.200.000              1.000.000\n\n"
                 " Nhân viên                                                      500.000\n")
        self.pdf("files/q.pdf", f"                 QUY CHẾ\n\n{BODY}\n{table}", f"{BODY} Hết.")
        text = self.brief("Theo `/app/files/q.pdf`.")
        self.assertIn("### /app/files/q.pdf (đủ lớp chữ, không hiện nét gạch hay hình vẽ)", text)
        self.assertIn("--- trang 2 ---", text)
        lines = text.split("\n")
        header = next(s for s in lines if "Vùng B" in s)
        row = next(s for s in lines if "Nhân viên" in s)
        self.assertLess(len(header), 50)
        dense = "Trưởng phòng, Phó trưởng phòng, Giám đốc  1.200.000  900.000"
        self.pdf("files/q.pdf", f"{BODY}\n{dense}")
        self.assertIn(dense, self.brief("q.pdf"))       # cells two blanks apart stay apart
        self.assertGreater(row.index("500.000"), header.index("Vùng A") + 6)     # still under the last column

    def test_scans_and_pictures(self):
        self.pdf("scan.pdf", "", "")
        self.pdf("mixed.pdf", BODY, "")
        self.pdf("pic.pdf", BODY, extra="HASIMAGE")
        self.pdf("broken.pdf", "\ue001\ue002" * 40)
        text = self.brief("scan.pdf mixed.pdf pic.pdf broken.pdf")
        self.assertRegex(text, r"\[đề nêu\] scan\.pdf — .*2 trang, scan")
        self.assertRegex(text, r"\[đề nêu\] broken\.pdf — .*1 trang, scan")
        self.assertIn('trang 2 không có chữ, phải xem bằng view_image ("/app/mixed.pdf[1]")', text)
        self.assertNotIn("đủ lớp chữ", text)
        self.assertIn('trang 1 có hình ảnh, xem thêm bằng view_image ("/app/pic.pdf[0]")', text)

    def test_docx(self):
        xml = ('<w:document xmlns:w="w"><w:body><w:p><w:pPr><w:tabs><w:tab w:val="left"/></w:tabs></w:pPr><w:r><w:t>Xin </w:t></w:r>'
               '<w:r><w:t>chào</w:t></w:r><w:del><w:r><w:delText>CU</w:delText></w:r></w:del></w:p>'
               '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>B</w:t></w:r></w:p>'
               '<w:p><w:r><w:t>C</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>')
        zip_file(self.put("m.docx"), {"word/document.xml": xml, "word/media/i.png": "x"})
        text = self.brief("m.docx")
        self.assertIn("\nXin chào~~CU~~ [đã xoá]\nA | B / C", text)
        self.assertIn("### /app/m.docx (chưa đủ: có 1 ảnh nhúng", text)
        self.assertIn("~~CU~~ [đã xoá]", text)

    def word(self, body: str, **parts: str) -> str:
        """The briefing's text of a Word file with this body; parts are added as word/<name>.xml."""
        members = {"word/document.xml": f'<w:document xmlns:w="w"><w:body>{body}</w:body></w:document>'}
        members |= {f"word/{name}.xml": text for name, text in parts.items()}
        zip_file(self.put("m.docx"), members)
        return self.brief("m.docx").split("### ")[1]

    def test_docx_notes_and_comments(self):
        body = ('<w:p><w:r><w:t>Tối đa 5.000.000 đ</w:t></w:r><w:r><w:footnoteReference w:id="1"/></w:r><w:r><w:t>.</w:t></w:r></w:p>'
                '<w:p><w:r><w:t>Điều 2.</w:t></w:r><w:r><w:commentReference w:id="4"/></w:r></w:p>')
        text = self.word(
            body,
            footnotes='<w:footnotes xmlns:w="w"><w:footnote w:type="separator" w:id="0"><w:p><w:r><w:t>SEP</w:t></w:r></w:p></w:footnote>'
                      '<w:footnote w:id="1"><w:p><w:r><w:t>giảm còn 3.000.000 đ</w:t></w:r></w:p></w:footnote></w:footnotes>',
            endnotes='<w:endnotes xmlns:w="w"><w:endnote w:id="7"><w:p><w:r><w:t>Cuối bài</w:t></w:r></w:p></w:endnote></w:endnotes>',
            comments='<w:comments xmlns:w="w"><w:comment w:id="4" w:author="Lan"><w:p><w:r><w:t>Bỏ điều 2</w:t></w:r></w:p></w:comment>'
                     '</w:comments>',
            header1='<w:hdr xmlns:w="w"><w:p><w:r><w:t>DỰ THẢO</w:t></w:r></w:p></w:hdr>',
            header2='<w:hdr xmlns:w="w"><w:p><w:r><w:t>DỰ THẢO</w:t></w:r></w:p></w:hdr>',
            footer1='<w:ftr xmlns:w="w"><w:p><w:r><w:t>Lần 2</w:t></w:r></w:p></w:ftr>')
        self.assertIn("(toàn văn)", text)
        self.assertIn("5.000.000 đ [chú thích: giảm còn 3.000.000 đ].", text)
        self.assertIn("Điều 2. [bình luận của Lan: Bỏ điều 2]", text)
        self.assertIn("[chú thích cuối: Cuối bài]", text)      # not referenced anywhere, still shown
        self.assertEqual(text.count("DỰ THẢO"), 1)
        self.assertIn("[chân trang: Lần 2]", text)
        self.assertNotIn("SEP", text)

    def test_docx_struck_deleted_inserted_hidden(self):
        def run(properties, value):
            return f"<w:r><w:rPr>{properties}</w:rPr><w:t>{value}</w:t></w:r>"
        body = ("<w:p>" + run("<w:strike/>", "Điều 2.") + run("<w:dstrike/>", " Vượt mức") + run('<w:strike w:val="0"/>', " còn")
                + "</w:p><w:p>" + run('<w:rStyle w:val="Con"/>', "theo kiểu") + run("<w:vanish/>", "ngầm") + "</w:p>"
                "<w:p><w:ins>" + run("", "thêm") + "</w:ins><w:moveFrom>" + run("", "dời") + "</w:moveFrom></w:p>"
                "<w:tbl><w:tr><w:trPr><w:del/></w:trPr><w:tc><w:p>" + run("", "dòng") + "</w:p></w:tc></w:tr></w:tbl>")
        text = self.word(body, styles='<w:styles xmlns:w="w"><w:style w:styleId="Cha"><w:rPr><w:strike/></w:rPr></w:style>'
                                      '<w:style w:styleId="Con"><w:basedOn w:val="Cha"/></w:style></w:styles>')
        for wanted in ("~~Điều 2. Vượt mức~~ [gạch bỏ] còn\n", "~~theo kiểu~~ [gạch bỏ]", "[chữ ẩn: ngầm]",
                       "\nthêm~~dời~~ [đã xoá]\n", "~~dòng~~ [đã xoá]"):
            self.assertIn(wanted, text)

    def test_docx_table_and_text_box(self):
        cell = "<w:tc><w:tcPr>{}</w:tcPr><w:p><w:r><w:t>{}</w:t></w:r></w:p></w:tc>".format
        box = "<w:txbxContent><w:p><w:r><w:t>KHẨN</w:t></w:r></w:p></w:txbxContent>"
        text = self.word("<w:tbl><w:tr>" + cell('<w:vMerge w:val="restart"/>', "A") + cell('<w:gridSpan w:val="2"/>', "B")
                         + cell("", "C") + "</w:tr><w:tr>" + cell("<w:vMerge/>", "") + cell("", "1") + cell("", "") + cell("", "3")
                         + "</w:tr></w:tbl><w:p><w:r><w:t>Gửi</w:t></w:r><w:r><mc:AlternateContent xmlns:mc='mc'><mc:Choice>" + box
                         + "</mc:Choice><mc:Fallback>" + box + "</mc:Fallback></mc:AlternateContent></w:r></w:p>")
        self.assertIn("\nA | B |  | C\n(như trên) | 1 |  | 3\nGửi [khung chữ: KHẨN]", text)

    def test_docx_says_what_is_missing(self):
        numbered = '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="{}"/></w:numPr></w:pPr><w:r><w:t>Mục</w:t></w:r></w:p>'
        numbering = ('<w:numbering xmlns:w="w"><w:abstractNum w:abstractNumId="5"><w:lvl w:ilvl="0"><w:numFmt w:val="bullet"/></w:lvl>'
                     '</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="5"/></w:num></w:numbering>')
        text = self.word(numbered.format(1), numbering=numbering)
        self.assertIn("(toàn văn)\n- Mục", text)
        text = self.word(numbered.format(2), numbering=numbering)
        self.assertNotIn("toàn văn", text)
        self.assertIn("#. Mục", text)
        self.assertIn("số thứ tự tự động", text)
        text = self.word("<w:p><w:r><w:t>Nội dung</w:t></w:r></w:p>", footnotes="<hỏng")
        self.assertIn("chưa đủ: không đọc được word/footnotes.xml", text)

    def test_pptx(self):
        slide = ('<p:sld xmlns:p="p" xmlns:a="a"{}><a:p><a:r><a:t>{}</a:t></a:r><a:r><a:rPr strike="sngStrike"/><a:t>cũ</a:t></a:r></a:p>'
                 "</p:sld>").format
        rel = '<R><Relationship Id="{}" Type="x/{}" Target="{}"/>{}</R>'.format
        zip_file(self.put("t.pptx"), {
            "ppt/presentation.xml": '<p:presentation xmlns:p="p" xmlns:r="r"><p:sldIdLst><p:sldId id="1" r:id="a"/><p:sldId id="2" r:id="b"/>'
                                    "</p:sldIdLst></p:presentation>",
            "ppt/_rels/presentation.xml.rels": rel("a", "slide", "slides/slide2.xml",
                                                   '<Relationship Id="b" Type="x/slide" Target="slides/slide1.xml"/>'),
            "ppt/slides/slide1.xml": slide(' show="0"', "SAU"), "ppt/slides/slide2.xml": slide("", "TRƯỚC"),
            "ppt/slides/_rels/slide2.xml.rels": rel("n", "notesSlide", "../notesSlides/notesSlide1.xml", ""),
            "ppt/notesSlides/notesSlide1.xml": '<p:notes xmlns:p="p" xmlns:a="a"><p:sp><a:p><a:r><a:t>Nhớ trừ 10%</a:t></a:r></a:p></p:sp>'
                                               '<p:sp><p:ph type="sldNum"/><a:p><a:fld><a:t>99</a:t></a:fld></a:p></p:sp></p:notes>'})
        text = self.brief("t.pptx").split("### ")[1]
        self.assertIn("--- slide 1 ---\nTRƯỚC~~cũ~~ [gạch bỏ]\n[ghi chú của slide: Nhớ trừ 10%]\n--- slide 2 (ẩn) ---\nSAU", text)
        self.assertNotIn("99", text)

    def test_pdf_annotations(self):
        self.pdf("a.pdf", BODY, extra="<</Type/Annot/Subtype /StrikeOut>>")
        packed = zlib.compress(b"<</Subtype/FreeText>>")
        self.put("b.pdf", b"%PDF-1.5 <</Type/ObjStm/Length 9>>stream\n" + packed + b"\nendstream\n"
                 + BODY.encode() + b"\f")
        self.pdf("c.pdf", BODY, extra="<</Subtype/Link>>")
        text = self.brief("a.pdf b.pdf c.pdf")
        self.assertEqual(text.count("có chú thích hoặc ô biểu mẫu"), 2)
        self.assertEqual(text.count("đủ lớp chữ,"), 1)

    def test_undecodable_text_is_not_whole(self):
        self.put("a.txt", b"Muc 1: x \xe1\n" + b"abc\n" * 20)
        self.assertIn("### /app/a.txt (chưa đủ: có byte không phải UTF-8", self.brief("a.txt"))

    def test_cut_says_where_to_read_on(self):
        self.put("dai.txt", "\n".join(f"dòng {i} " + "x" * 40 for i in range(1, 1001)))
        self.put("ngan.txt", "NGAN")
        self.pdf("q.pdf", *[f"P{n} {BODY}\n" * 30 for n in range(1, 9)])
        text = self.brief("dai.txt ngan.txt q.pdf")
        self.assertGreater(len(text), 7000)
        self.assertIn("NGAN", text)
        line = int(re.search(r"đọc tiếp: tail -n \+(\d+) /app/dai\.txt", text)[1])
        self.assertIn(f"\ndòng {line - 1} ", text)
        self.assertNotIn(f"\ndòng {line} ", text)
        self.assertRegex(text, r"đọc tiếp: pdftotext -layout (-f \d )?/app/q\.pdf -\]")

    def test_named_data_files_show_only_the_head(self):
        self.put("so.csv", "a,b\n" + "1,2\n" * 5000)
        self.put("nho.csv", "a,b\n1,2\n")
        text = self.brief("so.csv nho.csv")
        self.assertLess(len(text), 2500)
        self.assertIn("### /app/nho.csv (toàn văn)", text)
        self.assertRegex(text, r"đọc tiếp: tail -n \+\d+ /app/so\.csv")

    def test_hard_cap(self):
        for i in range(40):
            self.put(f"t{i:02d}.txt", f"{BODY}\n" * 40)
        names = " ".join(f"t{i:02d}.txt" for i in range(40))
        for limit in (0, 10, 300, 1000, 3000, 8000):
            self.brief(names, max_chars=limit)
        self.assertIn("chưa trích, phải tự đọc", self.brief(names))

    def test_cut_at_a_page_break(self):
        self.pdf("q.pdf", f"{BODY}\n" * 20, "y" * 9000)
        text = self.brief("q.pdf", max_chars=2700)
        self.assertNotIn("--- trang 2 ---", text)
        self.assertIn("pdftotext -layout -f 2 /app/q.pdf -", text)

    def test_other_encodings(self):
        self.put("cu.csv", "ma,ten\n1,\xe1\xe2\xe3\xe4\xe5\xe6\n".encode("latin-1"))
        self.put("u16.txt", "Đề cương".encode("utf-16"))
        text = self.brief("cu.csv u16.txt")
        self.assertIn("[đề nêu] cu.csv — 16 B, không phải UTF-8", text)
        self.assertIn("\nĐề cương", text)

    def test_control_characters(self):
        self.put("a.txt", "\ufeffx\x1b[31mđỏ\x1b[0m\r\ny\x07")
        text = self.brief("a.txt")
        self.assertIn("\nxđỏ\ny\ufffd", text)


class GeneralTest(Base):
    def test_header_says_the_content_is_from_the_start(self):
        head = self.brief().split("\n")[0]
        self.assertIn("lúc bắt đầu", head)
        self.assertIn("/app/output", head)
        self.assertIn("phải đọc lại", head)

    def test_many_short_names_in_a_long_instruction(self):
        for i in range(3000):
            self.put(f"{i // 100}/{i % 10 if i % 100 < 10 else i}")
        started = time.monotonic()
        text = self.brief("Ngày 1/1/2026, 0 1 2 3 4 5 6 7 8 9. /app/3/315 " * 600)
        self.assertLess(time.monotonic() - started, 10)
        self.assertIn("### /app/3/315 (toàn văn)", text)
        self.assertEqual(text.count("### "), 1)

    def test_name_matching_is_capped(self):
        names = [f"t{i:04d}.txt" for i in range(700)]
        for name in names:
            self.put(name)
        self.assertIn("chưa đối chiếu hết tên tệp với đề", self.brief(" ".join(names)))
        self.assertNotIn("chưa đối chiếu", self.brief("t0001.txt"))

    def test_tools_and_display(self):
        (self.temp / "x11").mkdir()
        self.assertIn("Màn hình X: không có", self.brief())
        (self.temp / "x11/X99").touch()
        text = self.brief(x11=str(self.temp / "x11"))
        self.assertIn("Màn hình X: DISPLAY=:99", text)
        self.assertRegex(text, r"Lệnh có: .*pdftotext")
        self.assertIn("Module Python có: ", text)

    def test_repeatable_and_read_only(self):
        for i in range(30):
            self.put(f"d{i % 3}/f{i}.txt", BODY)
        self.put("json.py", "raise SystemExit('shadowed')")
        before = sorted(str(p) for p in self.root.rglob("*"))
        self.assertEqual(len({self.brief("f1.txt f2.txt") for _ in range(3)}), 1)
        self.assertEqual(sorted(str(p) for p in self.root.rglob("*")), before)
        self.assertIn("json.py", self.brief())

    def test_command_size(self):
        command = discovery_command("Đề bài rất dài " * 10_000, max_chars=8000, limit_sec=30)
        self.assertLess(len(command), 100_000)


class BuildTest(unittest.IsolatedAsyncioTestCase):
    def env(self, stdout=None, error=None):
        calls = []

        async def run(command, cwd=None, env=None, timeout_sec=None, user=None):
            calls.append((command, timeout_sec))
            if error:
                raise error
            return SimpleNamespace(stdout=stdout, stderr=None, return_code=0)
        return SimpleNamespace(exec=run, calls=calls)

    async def test_result(self):
        import base64
        payload = base64.b64encode("Tệp".encode()).decode()
        env = self.env(f"time=.. level=warning\nVHBRIEF {payload} VHEND\nnoise")
        self.assertEqual(await build_briefing(env, "đề"), "Tệp")
        self.assertEqual(len(env.calls), 1)
        self.assertEqual(env.calls[0][1], 40)
        self.assertIn("timeout -k 2 36 python3", env.calls[0][0])

    async def test_failures(self):
        for env in (self.env(), self.env(""), self.env("bash: python3: not found"), self.env("VHBRIEF a VHEND"),
                    self.env(error=RuntimeError("Command timed out after 40 seconds")), self.env(error=asyncio.TimeoutError()),
                    SimpleNamespace()):
            self.assertEqual(await build_briefing(env, "x"), "")
        with self.assertRaises(asyncio.CancelledError):
            await build_briefing(self.env(error=asyncio.CancelledError()), "x")


if __name__ == "__main__":
    unittest.main()
