"""NeMo SpeechLM stage. CTC alignment must be computed before process exit."""
import os
os.environ.setdefault("VLLM_PLUGINS", "nemo_speechlm")
os.environ.setdefault("VLLM_MAX_AUDIO_DECODE_DURATION_S", "3600")
os.environ.setdefault("VLLM_MAX_AUDIO_CLIP_FILESIZE_MB", "180")
os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")

import argparse
import base64
from pathlib import Path

from common import NEMOTRON_MODEL, make_turns, normalize_words, write_json

PROMPT = (
    "Transcribe this audio with punctuation and capitalization. "
    "Include all spoken words and verbal fillers. "
    "Write numbers in their standard written form. "
    "Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=str(NEMOTRON_MODEL))
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--max-tokens", type=int, default=16384)
    args = parser.parse_args()

    from nemo.collections.speechlm2.vllm.salm.ctc_timestamps import ctc_timestamps
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(Path(args.model).resolve()),
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=65536,
        max_num_batched_tokens=4096,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        use_replayssm=True,
        mamba_backend="flashinfer",
        mamba_cache_mode="none",
        mm_processor_cache_gb=0,
        async_scheduling=False,
        limit_mm_per_prompt={"audio": {"count": 1, "length": 120000000}},
        speculative_config={"method": "mtp", "num_speculative_tokens": 8},
    )
    b64 = base64.b64encode(args.audio.read_bytes()).decode("ascii")
    messages = [{"role": "user", "content": [
        {"type": "text", "text": PROMPT},
        {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
    ]}]
    outputs = llm.chat(
        messages,
        sampling_params=SamplingParams(temperature=0, max_tokens=args.max_tokens,
                                       skip_special_tokens=False, seed=42),
        chat_template_kwargs={"enable_thinking": False},
        mm_processor_kwargs={"capture_ctc_timestamps": True},
    )
    completion = outputs[0].outputs[0]
    if completion.finish_reason == "length":
        raise RuntimeError("Nemotron hit max_tokens: increase --max-tokens or segment audio")
    transcript = completion.text.strip()
    if not transcript:
        raise RuntimeError("Nemotron returned no transcript")

    alignment = ctc_timestamps(llm, outputs)[0]
    if hasattr(alignment, "model_dump"):
        alignment = alignment.model_dump()
    words = normalize_words(alignment, args.duration)
    turns = make_turns(words)
    write_json(args.output, {
        "transcript": transcript,
        "ctc": alignment,
        "turns": turns,
        "duration": args.duration,
        "finish_reason": completion.finish_reason,
    })
    print(f"Nemotron: {len(words)} aligned words, {len(turns)} turns -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
