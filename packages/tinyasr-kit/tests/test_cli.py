import json

import pytest
from tinyasr_kit.cli import main


def test_transcribe(fakes, jfk, capsys):
    main(["transcribe", str(jfk), "-l", "en", "--keywords", "Honshu, Izmir", "--beam-size", "4"])
    assert capsys.readouterr().out == "Hello world. How are you?\n"
    assert fakes.calls == [("en-ru-uk.tzf", "en", 4, "Honshu, Izmir", None)]


def test_output_dir(fakes, jfk, tmp_path):
    main(["transcribe", str(jfk), "-f", "json", "-o", str(tmp_path / "out")])
    assert json.loads((tmp_path / "out" / "jfk.flac.json").read_text())["language"] == "en"


def test_detect(fakes, jfk, capsys):
    main(["detect", str(jfk), "--languages", "en,tr"])
    assert capsys.readouterr().out == f"en\t0.99\t{jfk}\n"
    assert fakes.candidates == [["en", "tr"]]


def test_languages(capsys):
    main(["languages"])
    assert "tr\tturkish\n" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [["missing.wav"], ["missing.wav", "--languages", "xx"], [__file__]])
def test_errors_have_no_traceback(fakes, arguments):
    with pytest.raises(SystemExit, match="Error: "):
        main(["transcribe", *arguments])
