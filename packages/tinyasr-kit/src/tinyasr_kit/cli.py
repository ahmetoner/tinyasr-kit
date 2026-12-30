import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from tinyasr_kit._native import NativeError
from tinyasr_kit.downloads import DownloadError
from tinyasr_kit.languages import language_name
from tinyasr_kit.models import MODEL_FILES
from tinyasr_kit.results import Transcript
from tinyasr_kit.transcriber import Transcriber

FORMATS = {
    "txt": Transcript.to_txt,
    "srt": Transcript.to_srt,
    "vtt": Transcript.to_vtt,
    "json": lambda transcript: json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2) + "\n",
}


def _list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def add_transcription_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("files", nargs="+", metavar="FILE", help="audio or video files")
    parser.add_argument("-l", "--language", help="the language spoken, detected by default")
    parser.add_argument("-f", "--format", choices=FORMATS, default="txt", help="output format (default: txt)")
    parser.add_argument(
        "-o", "--output-dir", type=Path, metavar="DIR", help="write a file for each input there instead of printing"
    )
    parser.add_argument("--keywords", type=_list, default=[], metavar="A,B", help="names and terms that may be said")
    parser.add_argument(
        "--beam-size", type=int, default=1, metavar="N",
        help="e.g. 4 is more accurate for clear speech, but can lose fast speech (default: 1)",
    )  # fmt: skip
    add_common_arguments(parser)


def add_common_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--languages", type=_list, metavar="A,B", help="the languages to choose from when detecting")
    parser.add_argument("--threads", type=int, metavar="N", help="CPU threads (default: all, at most 4)")


def transcribe_files(arguments: argparse.Namespace, transcribe: Callable[[str], Transcript]):
    for file in arguments.files:
        output = FORMATS[arguments.format](transcribe(file))
        if arguments.output_dir:
            arguments.output_dir.mkdir(parents=True, exist_ok=True)
            path = arguments.output_dir / f"{Path(file).name}.{arguments.format}"
            path.write_text(output, encoding="utf-8")
            print(path)
        else:
            print(output, end="")


def run(command: Callable[[], None]):
    """Runs a command, showing downloads, and expected errors without a traceback."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        command()
    except (OSError, ValueError, NativeError, DownloadError) as e:
        sys.exit(f"Error: {e}")
    except KeyboardInterrupt:
        sys.exit(130)


def _transcribe(arguments: argparse.Namespace):
    transcriber = Transcriber(arguments.languages, threads=arguments.threads)
    options = {"beam_size": arguments.beam_size, "keywords": arguments.keywords}
    transcribe_files(arguments, lambda file: transcriber.transcribe(file, arguments.language, **options))


def _detect(arguments: argparse.Namespace):
    transcriber = Transcriber(arguments.languages, threads=arguments.threads)
    for file in arguments.files:
        detected = transcriber.detect_language(file)
        result = f"{detected.code}\t{detected.probability:.2f}" if detected else "no speech\t"
        print(f"{result}\t{file}")


def _languages(arguments: argparse.Namespace):
    for code in sorted(MODEL_FILES):
        print(f"{code}\t{language_name(code)}")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="tinyasr-kit", description="Offline speech recognition with TinyASR")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    transcribe = commands.add_parser("transcribe", help="transcribe audio or video files")
    add_transcription_arguments(transcribe)
    transcribe.set_defaults(command=_transcribe)

    detect = commands.add_parser("detect", help="detect the language spoken in files")
    detect.add_argument("files", nargs="+", metavar="FILE", help="audio or video files")
    add_common_arguments(detect)
    detect.set_defaults(command=_detect)

    languages = commands.add_parser("languages", help="list the supported languages")
    languages.set_defaults(command=_languages)

    arguments = parser.parse_args(argv)
    run(lambda: arguments.command(arguments))
