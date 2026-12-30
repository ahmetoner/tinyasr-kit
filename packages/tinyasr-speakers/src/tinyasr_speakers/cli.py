import argparse

from tinyasr_kit import Transcriber
from tinyasr_kit.cli import add_transcription_arguments, run, transcribe_files

from tinyasr_speakers.diarizer import DEFAULT_THRESHOLD, Diarizer
from tinyasr_speakers.transcriber import SpeakerTranscriber


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        prog="tinyasr-speakers", description="Offline transcripts that say who spoke, and in which language"
    )
    add_transcription_arguments(parser)
    parser.add_argument("-n", "--speakers", type=int, metavar="N", help="the number of speakers, if it is known")
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help="how different two voices must be to count as two speakers, 0 to 1 (default: %(default)s)",
    )  # fmt: skip
    arguments = parser.parse_args(argv)

    def transcribe():
        transcriber = SpeakerTranscriber(
            Transcriber(arguments.languages, threads=arguments.threads),
            Diarizer(threads=arguments.threads, threshold=arguments.threshold),
        )
        options = {"beam_size": arguments.beam_size, "keywords": arguments.keywords}
        transcribe_files(
            arguments,
            lambda file: transcriber.transcribe(file, arguments.language, num_speakers=arguments.speakers, **options),
        )

    run(transcribe)
