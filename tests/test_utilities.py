import contextlib
import os
import platform
import sys
from unittest.mock import patch

import pytest
import torch

import core.utilities as utilities
from core.utilities import (
    normalize_chat_text,
    normalize_text,
    format_citations,
    prepare_long_path,
    backend_packages,
    install_backend_packages,
    get_platform_info,
    get_python_version,
    get_embedding_batch_size,
    get_embedding_dtype_and_batch,
)


class TestNormalizeChatText:

    def test_section_symbol(self):
        assert 'section' in normalize_chat_text('See \u00a7 3.1')

    def test_doctor_abbreviation(self):
        result = normalize_chat_text('Dr. Smith said hello')
        assert 'Doctor' in result

    def test_mister_abbreviation(self):
        result = normalize_chat_text('Mr. Jones arrived')
        assert 'Mister' in result

    def test_ms_abbreviation(self):
        result = normalize_chat_text('Ms. Clark spoke')
        assert 'Miss' in result

    def test_mrs_abbreviation(self):
        result = normalize_chat_text('Mrs. Davis left')
        assert 'Mrs' in result

    def test_time_oclock(self):
        result = normalize_chat_text("It's 5:00 now")
        assert "5 o'clock" in result

    def test_time_oh_minutes(self):
        result = normalize_chat_text("At 3:05 PM")
        assert '3 oh 5' in result

    def test_time_normal_minutes(self):
        result = normalize_chat_text("At 3:15 PM")
        assert '3 15' in result

    def test_money_dollar_singular(self):
        result = normalize_chat_text("Costs $1 each")
        assert '1 dollar' in result

    def test_money_dollar_plural(self):
        result = normalize_chat_text("Costs $5 each")
        assert '5 dollars' in result

    def test_money_dollar_with_cents(self):
        result = normalize_chat_text("Price is $3.50")
        assert '3 dollars and 50 cents' in result

    def test_money_pound(self):
        result = normalize_chat_text("Costs \u00a35 each")
        assert '5 pounds' in result

    def test_grouped_numbers_and_large_amounts_are_spelled_out(self):
        assert normalize_chat_text("The file has 1,234 pages.") == "The file has one thousand two hundred and thirty four pages."
        assert normalize_chat_text("It cost $7,345.") == "It cost seven thousand three hundred and forty five dollars."
        assert normalize_chat_text("The fee is $1250.") == "The fee is one thousand two hundred and fifty dollars."
        assert normalize_chat_text("He owes $1,250.50 now.") == "He owes one thousand two hundred and fifty dollars and 50 cents now."
        assert normalize_chat_text("About 2,500,000 people.") == "About two million five hundred thousand people."
        assert normalize_chat_text("Paid £1,000 on January 1, 2024.") == "Paid one thousand pounds on January 1, 20 24."

    def test_year_hundreds(self):
        result = normalize_chat_text("In 1900 they")
        assert '19 hundred' in result

    def test_year_with_s(self):
        result = normalize_chat_text("The 1990s were")
        assert '19 90s' in result

    def test_decimal_point(self):
        result = normalize_chat_text("Value is 3.14 units")
        assert '3 point 1 4' in result

    def test_smart_quotes_replaced(self):
        text = '\u201cHello\u201d and \u2018world\u2019'
        result = normalize_chat_text(text)
        assert '\u201c' not in result
        assert '\u201d' not in result
        assert '\u2018' not in result
        assert '\u2019' not in result

    def test_whitespace_collapsed(self):
        result = normalize_chat_text("Hello\t  \t world")
        assert '\t' not in result
        assert '  ' not in result

    def test_strips_leading_nonalpha(self):
        result = normalize_chat_text("123. Hello world")
        assert result.startswith('Hello')

    def test_empty_string(self):
        result = normalize_chat_text("")
        assert result == ""

    def test_a_leading_letter_from_another_alphabet_is_kept(self):
        assert normalize_chat_text("École nationale: la réponse est oui.").startswith("École")
        assert normalize_chat_text("Ça dépend du contrat.").startswith("Ça")
        assert normalize_chat_text("这是一个句子。") == "这是一个句子。"
        assert normalize_chat_text("Привет, мир.").startswith("Привет")
        assert normalize_chat_text("... \"Quoted\" start") == "Quoted\" start"


class TestFormatCitations:

    def test_returns_html_ol(self, sample_metadata_list):
        result = format_citations(sample_metadata_list)
        assert result.startswith('<ol>')
        assert result.endswith('</ol>')

    def test_single_file(self):
        metadata = [{
            'file_path': '/docs/test.txt',
            'file_type': '.txt',
            'similarity_score': 0.85,
        }]
        result = format_citations(metadata)
        assert '<li>' in result
        assert 'test.txt' in result

    def test_multiple_files_produce_multiple_items(self, sample_metadata_list):
        result = format_citations(sample_metadata_list)
        assert result.count('<li>') == 2

    def test_pdf_pages_shown(self, sample_metadata_list):
        result = format_citations(sample_metadata_list)
        assert 'p.' in result

    def test_non_pdf_no_pages(self):
        metadata = [{
            'file_path': '/docs/test.txt',
            'file_type': '.txt',
            'similarity_score': 0.85,
        }]
        result = format_citations(metadata)
        assert 'p.' not in result

    def test_score_range_shown(self, sample_metadata_list):
        result = format_citations(sample_metadata_list)
        assert '-' in result or '0.' in result

    def test_single_score_no_range(self):
        metadata = [{
            'file_path': '/docs/test.txt',
            'file_type': '.txt',
            'similarity_score': 0.85,
        }]
        result = format_citations(metadata)
        assert '0.8500' in result


class TestPrepareLongPath:

    def test_short_path_unchanged(self):
        result = prepare_long_path("C:\\Users\\test", "file.txt")
        assert result == os.path.normpath("C:\\Users\\test\\file.txt")

    def test_long_path_gets_prefix_on_windows(self):
        if os.name != 'nt':
            pytest.skip("Windows-only test")
        long_dir = "C:\\" + "a" * 250
        result = prepare_long_path(long_dir, "file.txt")
        assert result.startswith("\\\\?\\")

    def test_path_normalization(self):
        result = prepare_long_path("C:/Users/test", "file.txt")
        assert "/" not in result or os.name != 'nt'


@pytest.fixture
def voice_packages(monkeypatch):
    import importlib.metadata
    import core.constants as constants

    installed = {}

    def version(name):
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(constants, "BACKEND_DEPENDENCIES", {
        "voice": {"exact": "1.2.0", "ranged": ">=1.0.0,<2", "from-git": "3.0.1"},
        "plain": {},
    })
    monkeypatch.setattr(constants, "BACKEND_PACKAGE_SOURCES", {"from-git": "git+https://example.test/from-git@v3.0.1"})
    return installed


class TestBackendPackages:

    def test_nothing_installed(self, voice_packages):
        assert backend_packages("voice") == (["exact", "ranged", "from-git"], [])

    def test_everything_current(self, voice_packages):
        voice_packages.update({"exact": "1.2.0", "ranged": "1.9.4", "from-git": "3.0.1"})
        assert backend_packages("voice") == ([], [])

    def test_wrong_versions_are_outdated(self, voice_packages):
        voice_packages.update({"exact": "1.1.0", "ranged": "2.0.0", "from-git": "3.0.0"})
        assert backend_packages("voice") == ([], ["exact", "ranged", "from-git"])

    def test_backend_without_packages(self, voice_packages):
        assert backend_packages("plain") == ([], [])
        assert backend_packages("unknown") == ([], [])


class TestInstallBackendPackages:

    @pytest.fixture
    def pip(self, monkeypatch):
        calls = []
        result = {"code": 0}

        def run(command, **kwargs):
            calls.append(command)
            return utilities.subprocess.CompletedProcess(command, result["code"], "", "no network")

        monkeypatch.setattr(utilities.subprocess, "run", run)
        return calls, result

    def test_installs_only_what_is_needed_in_one_call(self, voice_packages, pip):
        voice_packages.update({"exact": "1.1.0", "ranged": "1.5.0"})
        assert install_backend_packages("voice") is True
        assert pip[0] == [[sys.executable, "-m", "pip", "install", "--no-deps",
                           "git+https://example.test/from-git@v3.0.1", "exact==1.2.0"]]

    def test_range_is_passed_to_pip(self, voice_packages, pip):
        voice_packages.update({"exact": "1.2.0", "from-git": "3.0.1"})
        install_backend_packages("voice")
        assert pip[0][0][-1] == "ranged>=1.0.0,<2"

    def test_nothing_to_install(self, voice_packages, pip):
        assert install_backend_packages("plain") is True
        assert pip[0] == []

    def test_failure_is_reported(self, voice_packages, pip):
        pip[1]["code"] = 1
        assert install_backend_packages("voice") is False


class TestPlatformInfo:

    def test_keys(self):
        info = get_platform_info()
        assert 'system' in info
        assert 'platform' in info
        assert 'architecture' in info

    def test_system_value(self):
        info = get_platform_info()
        assert info['system'] == platform.system()


class TestPythonVersion:

    def test_keys(self):
        info = get_python_version()
        assert 'major' in info
        assert 'minor' in info
        assert 'version_string' in info

    def test_values(self):
        info = get_python_version()
        assert info['major'] == sys.version_info.major
        assert info['minor'] == sys.version_info.minor


class TestNormalizeText:

    def test_basic(self):
        result = normalize_text("Hello World")
        assert result == "Hello World"

    def test_none_input(self):
        assert normalize_text(None) is None

    def test_list_input(self):
        result = normalize_text(["Hello", "World"])
        assert result == "Hello World"

    def test_unicode_normalization(self):
        result = normalize_text("\ufb01")
        assert result == "fi"

    def test_invisible_chars_removed(self):
        result = normalize_text("Hello\u200bWorld")
        assert result == "HelloWorld"

    def test_control_chars_removed(self):
        result = normalize_text("Hello\x01World")
        assert result == "HelloWorld"

    def test_empty_returns_none(self):
        assert normalize_text("") is None

    def test_whitespace_only_returns_none(self):
        assert normalize_text("   ") is None

    def test_preserve_whitespace(self):
        result = normalize_text("Line 1\nLine 2", preserve_whitespace=True)
        assert "\n" in result

    def test_collapse_whitespace(self):
        result = normalize_text("Hello   World")
        assert result == "Hello World"


class TestGetEmbeddingBatchSize:

    def test_cpu_always_2(self):
        assert get_embedding_batch_size("any-model", "cpu") == 2

    def test_known_model(self):
        result = get_embedding_batch_size("bge-small-en-v1.5", "cuda")
        assert result == 12

    def test_unknown_model_default(self):
        result = get_embedding_batch_size("unknown-model", "cuda")
        assert result == 8


class TestTtsRunSettings:

    @staticmethod
    def run(backend, **section):
        settings = utilities.tts_run_settings(backend, section)
        return settings["device"], settings["dtype"]

    @pytest.fixture
    def gpu(self, monkeypatch):
        monkeypatch.setattr(utilities, "cuda_usable", lambda: True)
        monkeypatch.setattr(utilities, "has_bfloat16_support", lambda: True)

    @pytest.fixture
    def older_gpu(self, monkeypatch):
        monkeypatch.setattr(utilities, "cuda_usable", lambda: True)
        monkeypatch.setattr(utilities, "has_bfloat16_support", lambda: False)

    @pytest.fixture
    def cpu_only(self, monkeypatch):
        monkeypatch.setattr(utilities, "cuda_usable", lambda: False)

    def test_defaults_on_a_gpu(self, gpu):
        assert self.run("kokoro") == ("cpu", "float32")
        assert self.run("kyutaipocket") == ("cuda", "bfloat16")
        for backend in ("kyutai", "chattts", "chatterbox"):
            assert self.run(backend) == ("cuda", "bfloat16")
        assert self.run("bark") == ("cuda", "float16")
        assert self.run("whisperspeech") == ("cuda", "float16")
        assert self.run("googletts") == (None, None)

    def test_half_precision_falls_back_to_float16(self, older_gpu):
        assert self.run("kyutaipocket") == ("cuda", "float16")
        assert self.run("kokoro", device="cuda") == ("cuda", "float16")
        assert self.run("chatterbox", precision="float32") == ("cuda", "float32")

    def test_saved_choices_are_used_when_valid(self, gpu):
        assert self.run("kokoro", device="cuda", precision="float32") == ("cuda", "float32")
        assert self.run("kyutaipocket", device="cpu", precision="half") == ("cpu", "float32")
        assert self.run("kyutai", precision="float32") == ("cuda", "bfloat16")
        assert self.run("kyutaipocket", precision="float32") == ("cuda", "bfloat16")
        assert self.run("bark", precision="float32") == ("cuda", "float32")
        assert self.run("whisperspeech", precision="float32") == ("cuda", "float16")
        assert self.run("kokoro", device="tpu", precision="int8") == ("cpu", "float32")
        assert utilities.tts_run_settings("kokoro", {"device": "cpu", "precision": "float32"})["precision"] == "float32"

    def test_a_cpu_only_computer(self, cpu_only):
        assert self.run("kokoro", device="cuda", precision="half") == ("cpu", "float32")
        assert self.run("kyutaipocket") == ("cpu", "float32")
        assert utilities.tts_run_settings("kyutaipocket")["devices"] == ["cpu"]
        for backend in ("kyutai", "chattts", "chatterbox", "bark", "whisperspeech"):
            assert self.run(backend) == (None, None)

    def test_autocast_only_for_half_precision_on_a_gpu(self):
        assert isinstance(utilities.autocast_for("cpu", torch.bfloat16), contextlib.nullcontext)
        assert isinstance(utilities.autocast_for("cuda", torch.float32), contextlib.nullcontext)

    def test_move_modules_converts_every_module(self):
        modules = [torch.nn.Linear(4, 4), torch.nn.LSTM(4, 4)]
        utilities.move_modules(modules, "cpu", torch.bfloat16)
        assert {p.dtype for m in modules for p in m.parameters()} == {torch.bfloat16}


class TestDatabaseNamePreconditions:

    @pytest.mark.parametrize("name", ["aux", "con", "nul", "prn", "com1", "lpt9"])
    def test_windows_device_names_are_refused(self, tmp_path, name):
        ok, message = utilities.check_preconditions_for_db_creation(tmp_path, name)
        assert not ok and "reserves" in message

    @pytest.mark.parametrize("name", ["café_notes", "Smith v. Jones Inc.", "2024/contracts", "q3: draft", ".hidden", "My_DB"])
    def test_other_characters_are_refused(self, tmp_path, name):
        ok, message = utilities.check_preconditions_for_db_creation(tmp_path, name)
        assert not ok and "lowercase" in message

    def test_the_ask_jeeves_database_name_is_reserved(self, tmp_path):
        ok, message = utilities.check_preconditions_for_db_creation(tmp_path, "user_manual")
        assert not ok and "Ask Jeeves" in message

    def test_a_valid_name_passes_the_name_checks(self, tmp_path, monkeypatch):
        monkeypatch.setattr(utilities, "WINDOWS_MAX_PATH", 1000)
        ok, message = utilities.check_preconditions_for_db_creation(tmp_path, "contracts_2024-a")
        assert not ok and "config.yaml" in message


class TestKokoroDownload:

    def test_a_failed_download_reports_why_it_failed(self, tmp_path, monkeypatch):
        import huggingface_hub
        from PySide6.QtCore import Qt

        def no_internet(**kwargs):
            raise ConnectionError("no internet")

        monkeypatch.setattr(utilities, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", no_internet)
        results = []
        runnable = utilities.DownloadRunnable(utilities.download_kokoro_tts)
        runnable.signals.finished.connect(lambda success, message: results.append((success, message)), Qt.DirectConnection)
        runnable.run()
        assert results == [(False, "no internet")]
        assert not (tmp_path / "Models" / "tts" / "ctranslate2-4you--Kokoro-82M-light").exists()
