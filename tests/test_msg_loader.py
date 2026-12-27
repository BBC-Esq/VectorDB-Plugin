import struct

import pytest

from db.document_processor import _load_msg

UNICODE_FLAG = 0x40000


def write_msg(path, strings=None, binaries=None, numbers=None, encoding=None, codepage=None):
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
    writer.addEntry("__properties_version1.0", b"\0" * 32 + entries)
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
