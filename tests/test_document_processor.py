import pytest
from db.document_processor import Document

from db.document_processor import FixedSizeTextSplitter


class TestFixedSizeTextSplitter:

    def test_basic_split(self):
        doc = Document(page_content="A" * 100, metadata={'file': 'test.txt'})
        splitter = FixedSizeTextSplitter(chunk_size=30, chunk_overlap=0)
        chunks = splitter.split_documents([doc])
        assert len(chunks) == 4

    def test_no_overlap_no_repeated_text(self):
        text = "ABCDEFGHIJ" * 10
        doc = Document(page_content=text, metadata={})
        splitter = FixedSizeTextSplitter(chunk_size=25, chunk_overlap=0)
        chunks = splitter.split_documents([doc])
        combined = "".join(c.page_content for c in chunks)
        assert combined == text

    def test_with_overlap(self):
        text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        doc = Document(page_content=text, metadata={})
        splitter = FixedSizeTextSplitter(chunk_size=10, chunk_overlap=3)
        chunks = splitter.split_documents([doc])
        assert len(chunks) >= 3
        assert chunks[0].page_content[-3:] == chunks[1].page_content[:3]

    def test_overlap_adds_no_chunk_that_only_repeats_the_end(self):
        for length in (451, 600, 700, 701, 901, 1150, 1151, 1600, 2500):
            text = "".join(chr(97 + i % 26) for i in range(length))
            chunks = FixedSizeTextSplitter(chunk_size=700, chunk_overlap=250).split_documents(
                [Document(page_content=text, metadata={})])
            pieces = [c.page_content for c in chunks]
            assert "".join([pieces[0]] + [piece[250:] for piece in pieces[1:]]) == text
            assert len(pieces) == max(1, -(-(length - 700) // 450) + 1)

    def test_pdf_overlap_adds_no_chunk_that_only_repeats_the_end(self):
        from db.text_splitter import add_pymupdf_page_metadata

        for length in (451, 600, 901, 1150, 1600):
            text = "[[page1]]" + "".join(chr(97 + i % 26) for i in range(length))
            pieces = [c.page_content for c in add_pymupdf_page_metadata(
                Document(page_content=text, metadata={}), chunk_size=700, chunk_overlap=250)]
            assert "".join([pieces[0]] + [piece[250:] for piece in pieces[1:]]) == text[9:]
            assert len(pieces) == max(1, -(-(length - 700) // 450) + 1)

    def test_single_chunk(self):
        doc = Document(page_content="Short text", metadata={})
        splitter = FixedSizeTextSplitter(chunk_size=100, chunk_overlap=0)
        chunks = splitter.split_documents([doc])
        assert len(chunks) == 1
        assert chunks[0].page_content == "Short text"

    def test_empty_document(self):
        doc = Document(page_content="", metadata={})
        splitter = FixedSizeTextSplitter(chunk_size=100, chunk_overlap=0)
        chunks = splitter.split_documents([doc])
        assert chunks == []

    def test_metadata_preserved(self):
        doc = Document(page_content="A" * 50, metadata={'file_name': 'test.txt', 'hash': 'abc'})
        splitter = FixedSizeTextSplitter(chunk_size=20, chunk_overlap=0)
        chunks = splitter.split_documents([doc])
        for chunk in chunks:
            assert chunk.metadata['file_name'] == 'test.txt'
            assert chunk.metadata['hash'] == 'abc'

    def test_metadata_independence(self):
        doc = Document(page_content="A" * 50, metadata={'key': 'value'})
        splitter = FixedSizeTextSplitter(chunk_size=20, chunk_overlap=0)
        chunks = splitter.split_documents([doc])
        chunks[0].metadata['key'] = 'changed'
        assert chunks[1].metadata['key'] == 'value'

    def test_multiple_documents(self):
        docs = [
            Document(page_content="A" * 30, metadata={'file': 'a'}),
            Document(page_content="B" * 30, metadata={'file': 'b'}),
            Document(page_content="C" * 30, metadata={'file': 'c'}),
        ]
        splitter = FixedSizeTextSplitter(chunk_size=20, chunk_overlap=0)
        chunks = splitter.split_documents(docs)
        assert len(chunks) == 6

    def test_exact_chunk_size(self):
        doc = Document(page_content="A" * 50, metadata={})
        splitter = FixedSizeTextSplitter(chunk_size=50, chunk_overlap=0)
        chunks = splitter.split_documents([doc])
        assert len(chunks) == 1


class TestEmailLoader:

    def _load(self, tmp_path, raw):
        from db.document_processor import _load_eml

        path = tmp_path / "message.eml"
        path.write_bytes(raw)
        return _load_eml(path)

    def test_html_body_is_read_when_the_plain_part_is_empty(self, tmp_path):
        raw = (b"Subject: Minutes\r\nMIME-Version: 1.0\r\n"
               b'Content-Type: multipart/alternative; boundary="b"\r\n\r\n'
               b"--b\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n \r\n"
               b"--b\r\nContent-Type: text/html; charset=utf-8\r\n\r\n"
               b"<html><body><p>The committee voted to repaint the lantern room.</p></body></html>\r\n--b--\r\n")
        text = self._load(tmp_path, raw)
        assert text.startswith("Subject: Minutes") and "voted to repaint the lantern room" in text

    def test_plain_part_is_preferred_when_it_has_text(self, tmp_path):
        raw = (b"Subject: Minutes\r\nMIME-Version: 1.0\r\n"
               b'Content-Type: multipart/alternative; boundary="b"\r\n\r\n'
               b"--b\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nPlain version.\r\n"
               b"--b\r\nContent-Type: text/html; charset=utf-8\r\n\r\n<p>HTML version.</p>\r\n--b--\r\n")
        text = self._load(tmp_path, raw)
        assert "Plain version." in text and "HTML version." not in text

    def test_the_header_fields_and_attachment_names_start_the_text(self, tmp_path):
        from email.message import EmailMessage

        message = EmailMessage()
        message["From"] = "José Doe <jose@example.com>"
        message["To"] = '"Roe, Lee" <lee@example.org>, sam@example.net'
        message["Cc"] = "Ada <ada@example.com>"
        message["Date"] = "Tue, 01 Dec 2026 14:05:00 -0500"
        message["Subject"] = "Lamp – invoice"
        message.set_content("See attached.")
        message.add_attachment(b"%PDF", maintype="application", subtype="pdf", filename="Résumé.pdf")
        message.add_attachment(b"PK", maintype="application", subtype="zip", filename="photos.zip")
        assert self._load(tmp_path, message.as_bytes()) == (
            'From: José Doe <jose@example.com>\nTo: "Roe, Lee" <lee@example.org>, sam@example.net\n'
            "Cc: Ada <ada@example.com>\nDate: Tuesday, December 1, 2026 2:05 PM (UTC-05:00)\n"
            "Subject: Lamp – invoice\nAttachments: Résumé.pdf; photos.zip\nSee attached.\n")

    def test_a_logo_in_the_body_is_not_listed_but_a_photo_is(self, tmp_path):
        from email.message import EmailMessage

        message = EmailMessage()
        message.set_content('<p>Hi</p><img src="cid:logo%40x">', subtype="html")
        message.add_related(b"P", "image", "png", cid="<logo@x>", filename="logo.png", disposition="inline")
        message.add_attachment(b"P", maintype="image", subtype="jpeg", cid="<photo@x>", filename="lamp.jpg",
                               disposition="inline")
        assert self._load(tmp_path, message.as_bytes()).startswith("Attachments: lamp.jpg\n")

    def test_an_attached_email_keeps_its_own_header(self, tmp_path):
        from email.message import EmailMessage

        inner, outer = EmailMessage(), EmailMessage()
        inner["From"], inner["Subject"] = "Sam <sam@example.net>", "Lens order"
        inner.set_content("Two lenses.")
        outer["From"], outer["Subject"] = "Ada <ada@example.com>", "Forwarding"
        outer.set_content("See below.")
        outer.add_attachment(inner)
        text = self._load(tmp_path, outer.as_bytes())
        assert text.startswith("From: Ada <ada@example.com>\nSubject: Forwarding\nAttachments: Lens order\nSee below.")
        assert "From: Sam <sam@example.net>\nSubject: Lens order\nTwo lenses." in text

    def test_html_keeps_the_lines_of_lists_and_tables(self, tmp_path):
        html = ("<html><head><title>T</title><style>p{color:red}</style></head><body><!-- note --><p>Hello\n there "
                "<b>bold</b>er,&nbsp;friend.</p><ul><li><p>One</p></li><li>Two</li></ul><table><tr><td><p>Rent</p></td>"
                "<td><div><p>$1,200</p></div></td></tr><tr><td>Water</td><td>Paid <p>$40</p></td></tr></table>"
                "<table><tr><td><p>First</p><p>Second<br>Third</p></td></tr></table></body></html>")
        raw = b"Subject: Rent\r\nContent-Type: text/html; charset=utf-8\r\n\r\n" + html.encode()
        assert self._load(tmp_path, raw) == (
            "Subject: Rent\nHello there bolder, friend.\nOne\nTwo\nRent $1,200\nWater Paid $40\nFirst\nSecond\nThird")

    def test_malformed_header_fields_do_not_lose_the_email(self, tmp_path):
        raw = b"From: <<broken@@>,;\r\nTo: \r\nDate: sometime soon\r\nSubject: Log\r\n\r\nBody text.\r\n"
        text = self._load(tmp_path, raw)
        assert "Date: sometime soon\nSubject: Log\nBody text." in text and "To:" not in text

    @pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
    def test_accented_letters_survive_a_missing_charset(self, tmp_path, encoding):
        body = "Señor Núñez ordered crème brûlée at the café."
        raw = b"Subject: Menu\r\nContent-Type: text/plain\r\nContent-Transfer-Encoding: 8bit\r\n\r\n" + body.encode(encoding)
        assert body in self._load(tmp_path, raw)

    @pytest.mark.parametrize("charset", ["iso-8859-1", "us-ascii", "utf-8", "no-such-charset"])
    def test_windows_punctuation_survives_a_wrong_charset(self, tmp_path, charset):
        body = "The keeper’s log – “café”"
        raw = (f"Subject: Log\r\nContent-Type: text/plain; charset={charset}\r\n"
               "Content-Transfer-Encoding: 8bit\r\n\r\n").encode() + body.encode("cp1252")
        assert body in self._load(tmp_path, raw)


class TestTextLoaders:

    def _html(self, tmp_path, body, head=""):
        from db.document_processor import _load_html

        path = tmp_path / "page.html"
        path.write_text(f"<html><head>{head}</head><body>{body}</body></html>", encoding="utf-8")
        return _load_html(path)

    def test_an_html_file_keeps_its_title_and_lines(self, tmp_path):
        body = ("<nav><a>Home</a><a>About</a></nav><main><h1>Lamps</h1><p>A <b>bold</b>er lamp,<br>lit nightly.</p>"
                "<ul><li>Oil</li><li>Wick</li></ul><table><tr><th>Part</th><th>Price</th></tr>"
                "<tr><td>Lens</td><td>$40</td></tr></table></main>")
        assert self._html(tmp_path, body, "<title>Lamp\n guide</title><style>p{}</style>") == (
            "Lamp guide\nHome About\nLamps\nA bolder lamp,\nlit nightly.\nOil\nWick\nPart Price\nLens $40")

    def test_highlighted_code_in_an_html_file_is_not_spaced_out(self, tmp_path):
        code = "<pre><span>log</span><span>.</span><span>info</span><span>(</span>x<span>)</span>\n<span>done</span></pre>"
        assert self._html(tmp_path, code) == "log.info(x)\ndone"

    def test_an_html_file_without_text_is_empty(self, tmp_path):
        assert self._html(tmp_path, "<script>var x</script>") is None

    def test_one_stray_byte_does_not_garble_a_utf8_file(self):
        from db.document_processor import _decode_text

        text = "The café’s résumé policy — naïve façade. " * 5
        damaged = text.encode("utf-8") + b"It\x92s final."
        assert _decode_text(damaged) == text + "It’s final."
        assert _decode_text(text.encode("utf-8")) == text

    def test_a_windows_1252_file_is_still_read_as_windows_1252(self):
        from db.document_processor import _decode_text

        text = "Señor Núñez ordered crème brûlée at the café."
        assert _decode_text(text.encode("cp1252")) == text

    def test_csv_with_a_very_long_cell_loads(self, tmp_path):
        from db.document_processor import _load_csv

        (tmp_path / "long.csv").write_text("id,notes\n1," + "word " * 40000 + "\n", encoding="utf-8")
        text = _load_csv(tmp_path / "long.csv")
        assert text.startswith("id notes") and len(text) > 200000

    def test_a_word_text_box_is_read_once(self, tmp_path):
        import zipfile

        from db.document_processor import _load_docx

        box = "<w:txbxContent><w:p><w:r><w:t>BOX TEXT</w:t></w:r></w:p></w:txbxContent>"
        document = (
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
            'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
            'xmlns:v="urn:schemas-microsoft-com:vml"><w:body><w:p><w:r><w:t>Before.</w:t></w:r></w:p><w:p><w:r>'
            f'<mc:AlternateContent><mc:Choice Requires="wps"><wps:txbx>{box}</wps:txbx></mc:Choice>'
            f"<mc:Fallback><v:textbox>{box}</v:textbox></mc:Fallback></mc:AlternateContent>"
            "</w:r></w:p></w:body></w:document>"
        )
        with zipfile.ZipFile(tmp_path / "box.docx", "w") as archive:
            archive.writestr("word/document.xml", document)
        text = _load_docx(tmp_path / "box.docx")
        assert "Before." in text and text.count("BOX TEXT") == 1


class TestSpreadsheetLoaders:

    ROWS = [["Supplier", "Item"], ["Halvorsen Marine", "bilge pump"], ["Okonkwo Textiles", "indigo dye"]]
    TEXT = "Supplier Item\nHalvorsen Marine bilge pump\nOkonkwo Textiles indigo dye"

    def _workbook(self, path, chart_sheet=False):
        from openpyxl import Workbook

        workbook = Workbook()
        for row in self.ROWS:
            workbook.active.append(row)
        if chart_sheet:
            from openpyxl.chart import BarChart, Reference

            chart = BarChart()
            chart.add_data(Reference(workbook.active, min_col=2, min_row=1, max_row=3))
            workbook.create_chartsheet("Chart").add_chart(chart)
        workbook.save(path)

    def test_xlsx_with_a_chart_sheet_still_loads_its_data(self, tmp_path):
        from db.document_processor import _load_xlsx

        self._workbook(tmp_path / "chart.xlsx", chart_sheet=True)
        assert _load_xlsx(tmp_path / "chart.xlsx") == self.TEXT

    def test_xlsx_with_a_wrong_size_tag_loads_every_row(self, tmp_path):
        import zipfile

        from db.document_processor import _load_xlsx

        self._workbook(tmp_path / "source.xlsx")
        with zipfile.ZipFile(tmp_path / "source.xlsx") as source, \
                zipfile.ZipFile(tmp_path / "small_tag.xlsx", "w", zipfile.ZIP_DEFLATED) as target:
            for item in source.infolist():
                data = source.read(item.filename)
                if item.filename == "xl/worksheets/sheet1.xml":
                    assert b'<dimension ref="A1:B3"' in data
                    data = data.replace(b'<dimension ref="A1:B3"', b'<dimension ref="A1"')
                target.writestr(item, data)
        assert _load_xlsx(tmp_path / "small_tag.xlsx") == self.TEXT

    def test_xls_numbers_and_dates_are_written_like_xlsx(self):
        import xlrd
        from types import SimpleNamespace

        from db.document_processor import _xls_cell_text

        def cell(ctype, value):
            return _xls_cell_text(SimpleNamespace(ctype=ctype, value=value), 0)

        assert cell(xlrd.XL_CELL_NUMBER, 1042.0) == "1042"
        assert cell(xlrd.XL_CELL_NUMBER, 2.5) == "2.5"
        assert cell(xlrd.XL_CELL_DATE, 45352.0) == "2024-03-01 00:00:00"
        assert cell(xlrd.XL_CELL_TEXT, "Invoice") == "Invoice"


class TestLoaderThreads:

    def _count_loaders(self, monkeypatch):
        import threading
        import time

        import db.document_processor as processor

        state = {"running": 0, "peak": 0}
        lock = threading.Lock()

        def slow_loader(path):
            with lock:
                state["running"] += 1
                state["peak"] = max(state["peak"], state["running"])
            time.sleep(0.05)
            with lock:
                state["running"] -= 1
            return Document(page_content=path.name, metadata={})

        monkeypatch.setattr(processor, "load_single_document", slow_loader)
        return processor, state

    def test_a_worker_uses_the_number_of_threads_it_is_given(self, tmp_path, monkeypatch):
        processor, state = self._count_loaders(monkeypatch)
        paths = [tmp_path / f"file{number}.txt" for number in range(6)]
        assert len(processor._extraction_worker_batch(paths, 1)) == 6
        assert state["peak"] == 1
        processor._extraction_worker_batch(paths, 3)
        assert state["peak"] == 3

    def test_the_minimal_preset_loads_one_file_at_a_time(self, tmp_path, monkeypatch):
        from concurrent.futures import Future

        processor, state = self._count_loaders(monkeypatch)

        class InlineExecutor:
            def __init__(self, workers):
                self.workers = workers

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def submit(self, function, *args):
                future = Future()
                future.set_result(function(*args))
                return future

        monkeypatch.setattr(processor, "ProcessPoolExecutor", InlineExecutor)
        monkeypatch.setattr(processor, "_get_ingest_params", lambda: (1, 1))
        for number in range(6):
            (tmp_path / f"file{number}.txt").write_text("text", encoding="utf-8")
        assert len(processor.load_documents(tmp_path)) == 6
        assert state["peak"] == 1
