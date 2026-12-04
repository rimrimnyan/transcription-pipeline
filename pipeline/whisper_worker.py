"""Docling Whisper stage. Imports heavy dependencies only in this subprocess."""
import argparse
from pathlib import Path

from common import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--language", default="tl", help="Whisper language, or 'auto'")
    args = parser.parse_args()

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
    if args.language.lower() != "auto":
        config["language"] = args.language
    opts.asr_options = InlineAsrNativeWhisperOptions(**config)
    converter = DocumentConverter(format_options={
        InputFormat.AUDIO: AudioFormatOption(pipeline_cls=AsrPipeline, pipeline_options=opts)
    })
    result = converter.convert(args.audio)
    text = result.document.export_to_text().replace("\n\n", "\n").strip()
    if not text:
        raise RuntimeError("Whisper returned an empty transcript")
    write_json(args.output, {"text": text, "language": args.language})
    print(f"Whisper: {len(text)} chars -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
