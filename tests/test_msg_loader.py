import datetime
import struct

import pytest

from db.document_processor import _load_msg

UNICODE_FLAG = 0x40000


def filetime(text):
    moment = datetime.datetime.fromisoformat(text)
    return int((moment - datetime.datetime(1601, 1, 1, tzinfo=datetime.timezone.utc)).total_seconds()) * 10**7


def write_msg(path, strings=None, binaries=None, numbers=None, encoding=None, codepage=None, sent=None, folders=None):
    from extract_msg.ole_writer import OleWriter

    writer = OleWriter()
    numbers = {0x340D: 0 if encoding else UNICODE_FLAG, **(numbers or {})}
    if codepage:
        numbers[0x3FFD] = codepage
    entries = b"".join(struct.pack("<III4x", (tag << 16) | 0x0003, 6, value) for tag, value in numbers.items())
    kind = "001E" if encoding else "001F"
    for tag, text in {0x001A: "IPM.Note", **(strings or {})}.items():
        data = text.encode(encoding or "utf-16-le")
        writer.addEntry(f"__substg1.0_{tag:04X}{kind}", data)
        entries += struct.pack("<IIII", (tag << 16) | int(kind, 16), 6, len(data) + (1 if encoding else 2), 0)
    for tag, data in (binaries or {}).items():
        writer.addEntry(f"__substg1.0_{tag:04X}0102", data)
        entries += struct.pack("<IIII", (tag << 16) | 0x0102, 6, len(data), 0)
    if sent:
        entries += struct.pack("<IIQ", 0x00390040, 6, filetime(sent))
    writer.addEntry("__properties_version1.0", b"\0" * 32 + entries)
    for folder, (texts, values) in (folders or {}).items():
        writer.addEntry(folder, storage=True)
        for tag, text in texts.items():
            writer.addEntry(f"{folder}/__substg1.0_{tag:04X}001F", text.encode("utf-16-le"))
        properties = b"".join(struct.pack("<III4x", tag, 6, value) for tag, value in values.items())
        writer.addEntry(f"{folder}/__properties_version1.0", b"\0" * 8 + properties)
    writer.addEntry("__nameid_version1.0", storage=True)
    for stream in ("00020102", "00030102", "00040102"):
        writer.addEntry(f"__nameid_version1.0/__substg1.0_{stream}", b"")
    writer.write(str(path))
    return path


def compressed(rtf):
    import compressed_rtf

    return compressed_rtf.compress(rtf, compressed=True)


SUBJECT = {0x0037: "Lantern room – café"}
HTML = "<html><head><meta charset='{0}'></head><body><p>The keeper’s résumé — naïve.</p></body></html>"


def test_the_plain_body_is_preferred(tmp_path):
    path = write_msg(tmp_path / "m.msg", {**SUBJECT, 0x1000: "Plain body – naïve."}, {0x1013: b"<p>HTML body</p>"})
    assert _load_msg(path) == "Subject: Lantern room – café\nPlain body – naïve."


@pytest.mark.parametrize("encoding", ["utf-8", "windows-1252"])
def test_an_html_body_is_read_when_there_is_no_plain_text(tmp_path, encoding):
    path = write_msg(tmp_path / "m.msg", SUBJECT, {0x1013: HTML.format(encoding).encode(encoding)})
    text = _load_msg(path)
    assert text.startswith("Subject: Lantern room – café") and "The keeper’s résumé — naïve." in text


def test_an_undeclared_html_encoding_comes_from_the_message(tmp_path):
    html = "<p>Журнал смотрителя маяка</p>".encode("cp1251")
    path = write_msg(tmp_path / "m.msg", SUBJECT, {0x1013: html}, {0x3FDE: 1251})
    assert "Журнал смотрителя маяка" in _load_msg(path)


def test_a_blank_plain_body_falls_through_to_the_html(tmp_path):
    path = write_msg(tmp_path / "m.msg", {**SUBJECT, 0x1000: " \r\n"}, {0x1013: b"<p>HTML body</p>"})
    assert "HTML body" in _load_msg(path)


def test_a_rich_text_body_is_read_when_it_is_all_there_is(tmp_path):
    rtf = rb"{\rtf1\ansi\ansicpg1252\deff0{\fonttbl{\f0 Arial;}}\pard The keeper\'92s log\par Second paragraph\par}"
    text = _load_msg(write_msg(tmp_path / "m.msg", SUBJECT, {0x1009: compressed(rtf)}))
    assert "The keeper’s log\nSecond paragraph" in text


def test_html_kept_inside_rich_text_is_read_without_its_tags(tmp_path):
    rtf = (rb"{\rtf1\ansi\ansicpg1252\fromhtml1 \deff0{\fonttbl{\f0 Arial;}}{\*\htmltag64 <p>}Repaint the lantern "
           rb"room{\*\htmltag72 </p>}\htmlrtf \par\htmlrtf0 {\*\htmltag64 <p>}By March{\*\htmltag72 </p>}}")
    text = _load_msg(write_msg(tmp_path / "m.msg", SUBJECT, {0x1009: compressed(rtf)}))
    assert "Repaint the lantern room\nBy March" in text and "<p>" not in text


def test_text_in_another_encoding_than_the_message_declares(tmp_path):
    strings = {0x0037: "Café", 0x1000: "The keeper’s résumé."}
    path = write_msg(tmp_path / "m.msg", strings, encoding="cp1252", codepage=65001)
    assert _load_msg(path) == "Subject: Café\nThe keeper’s résumé."


def test_a_damaged_rich_text_body_keeps_the_subject(tmp_path):
    path = write_msg(tmp_path / "m.msg", SUBJECT, {0x1009: b"not compressed rich text"})
    assert _load_msg(path) == "Subject: Lantern room – café"


def test_a_message_with_only_a_subject(tmp_path):
    assert _load_msg(write_msg(tmp_path / "m.msg", SUBJECT)) == "Subject: Lantern room – café"


def recipient(number, name, address, kind):
    return f"__recip_version1.0_#{number:08X}", ({0x3001: name, 0x3003: address}, {0x0C150003: kind})


def attachment(number, name, content_id="", hidden=0):
    texts = {0x3707: name, **({0x3712: content_id} if content_id else {})}
    return f"__attach_version1.0_#{number:08X}", (texts, {0x7FFE000B: hidden})


def test_the_header_fields_come_from_the_internet_headers(tmp_path):
    headers = ('From: "Doe, Pat" <pat@example.com>\r\nTo: "Roe, Lee" <lee@example.org>, sam@example.net\r\n'
               "Date: Tue, 01 Dec 2026 10:15:00 -0500\r\nSubject: ignored\r\n\r\n")
    path = write_msg(tmp_path / "m.msg", {**SUBJECT, 0x007D: headers, 0x1000: "Body."})
    assert _load_msg(path) == (
        'From: "Doe, Pat" <pat@example.com>\nTo: "Roe, Lee" <lee@example.org>, sam@example.net\n'
        "Date: Tuesday, December 1, 2026 10:15 AM (UTC-05:00)\nSubject: Lantern room – café\nBody.")


def test_a_sent_email_without_internet_headers_keeps_its_fields(tmp_path):
    folders = dict([recipient(0, "Lee Roe", "lee@example.org", 1), recipient(1, "Ada", "/O=EXCHANGELABS/CN=ADA", 2)])
    strings = {**SUBJECT, 0x0C1A: "Pat Doe", 0x0C1F: "/O=EXCHANGELABS/OU=X/CN=PAT", 0x1000: "Body."}
    text = _load_msg(write_msg(tmp_path / "m.msg", strings, sent="2026-12-15T17:00:00+00:00", folders=folders))
    assert text.startswith("From: Pat Doe\nTo: Lee Roe <lee@example.org>\nCc: Ada\nDate: Tuesday, December 15, 2026 ")
    assert text.endswith("\nSubject: Lantern room – café\nBody.") and "EXCHANGELABS" not in text


def test_attachments_are_listed_without_the_images_in_the_body(tmp_path):
    folders = dict([attachment(0, "Lease – final.pdf"), attachment(1, "logo.png", "logo@x"),
                    attachment(2, "hidden.bin", hidden=1), attachment(3, "lamp.jpg", "photo@x")])
    path = write_msg(tmp_path / "m.msg", SUBJECT, {0x1013: b'<p>Hi</p><img src="cid:logo@x">'}, folders=folders)
    assert "\nAttachments: Lease – final.pdf; lamp.jpg\n" in _load_msg(path)
