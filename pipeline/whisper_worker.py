"""Docling Whisper stage. Imports heavy dependencies only in this subprocess."""
import argparse
from pathlib import Path

try:
    from .common import write_json
except ImportError:  # direct execution: python pipeline/whisper_worker.py
    from common import write_json


def load_model(language: str):
    """Create the Docling converter once; reuse it for a whole batch."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import AsrPipelineOptions
    from docling.datamodel.pipeline_options_asr_model import (
        InferenceAsrFramework, InlineAsrNativeWhisperOptions,
    )
    from docling.document_converter import AudioFormatOption, DocumentConverter
    from docling.pipeline.asr_pipeline import AsrPipeline

    opts = AsrPipelineOptions()
    config = dict(repo_id="large-v3", inference_framework=InferenceAsrFramework.WHISPER,
                  task="transcribe", torch_dtype="float16", batch_size=6,
                  beam_size=8, temperature=0.0)
    if str(language).lower() != "auto":
        config["language"] = language
    opts.asr_options = InlineAsrNativeWhisperOptions(**config)
    return DocumentConverter(format_options={
        InputFormat.AUDIO: AudioFormatOption(pipeline_cls=AsrPipeline, pipeline_options=opts)
    })


def transcribe_with_model(converter, audio: Path, language: str) -> dict:
    """Transcribe one file with an already-loaded converter."""
    result = converter.convert(audio)
    text = result.document.export_to_text().replace("\n\n", "\n").strip()
    if not text:
        raise RuntimeError("Whisper returned an empty transcript")
    return {"text": text, "language": language}


def run_single(audio: Path, output: Path, language: str = "tl") -> dict:
    converter = load_model(language)
    data = transcribe_with_model(converter, Path(audio), language)
    write_json(output, data)
    print(f"Whisper: {len(data['text'])} chars -> {output}", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--language", default="tl", help="Whisper language, or 'auto'")
    args = parser.parse_args()
    run_single(args.audio, args.output, args.language)


if __name__ == "__main__":
    main()
