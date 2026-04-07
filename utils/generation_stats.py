import re
from typing import Dict, List, Optional


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
REPORT_HEADER_PATTERN = re.compile(r"Audio successfully generated and saving as:\s*(?P<filename>[^\n]+)")
DURATION_PATTERN = re.compile(r"Duration:\s*(?P<duration>\d{2}:\d{2}:\d{2}\.\d{3})")
SAMPLES_PER_SEC_PATTERN = re.compile(r"Samples/sec:\s*(?P<samples_per_sec>[0-9.]+)")
PROMPT_PATTERN = re.compile(
    r"Prompt:\s*(?P<prompt_tokens>\d+)\s+tokens,\s*(?P<prompt_tps>[0-9.]+)\s+tokens(?:-per-sec|/sec|\s+per\s+sec)",
    re.IGNORECASE,
)
AUDIO_PATTERN = re.compile(
    r"Audio:\s*(?P<audio_samples>\d+)\s+samples,\s*(?P<audio_sps>[0-9.]+)\s+samples(?:-per-sec|/sec|\s+per\s+sec)",
    re.IGNORECASE,
)
RTF_PATTERN = re.compile(r"Real-time factor:\s*(?P<rtf>[0-9.]+)x", re.IGNORECASE)
PROCESSING_PATTERN = re.compile(r"Processing time:\s*(?P<processing>[0-9.]+)s", re.IGNORECASE)
PEAK_MEMORY_PATTERN = re.compile(r"Peak memory usage:\s*(?P<peak>[0-9.]+)\s*GB", re.IGNORECASE)


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _safe_float(value) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def format_duration(duration_seconds: float) -> str:
    hours = int(duration_seconds // 3600)
    minutes = int((duration_seconds % 3600) // 60)
    seconds = duration_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"


def duration_to_seconds(duration_display: str) -> float:
    try:
        hours_str, minutes_str, seconds_str = duration_display.split(":")
        return int(hours_str) * 3600 + int(minutes_str) * 60 + float(seconds_str)
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _populate_derived_metrics(stats: Dict[str, object]) -> Dict[str, object]:
    """Populate computed throughput metrics when enough fields are present."""
    processing_seconds = _safe_float(stats.get("processing_time_seconds"))
    if not processing_seconds or processing_seconds <= 0:
        return stats

    prompt_tokens = _safe_int(stats.get("prompt_tokens"))
    generated_samples = _safe_int(stats.get("generated_samples"))
    duration_seconds = _safe_float(stats.get("duration_seconds"))

    if prompt_tokens is not None and stats.get("prompt_tokens_per_sec") is None:
        stats["prompt_tokens_per_sec"] = prompt_tokens / processing_seconds
    if generated_samples is not None and stats.get("generation_samples_per_sec") is None:
        stats["generation_samples_per_sec"] = generated_samples / processing_seconds
    if duration_seconds and duration_seconds > 0 and stats.get("real_time_factor") is None:
        stats["real_time_factor"] = duration_seconds / processing_seconds
    return stats


def _sync_legacy_aliases(stats: Dict[str, object]) -> Dict[str, object]:
    """Keep legacy alias keys aligned with canonical fields."""
    stats["audio_duration"] = stats.get("duration_seconds")
    stats["audio_duration_display"] = stats.get("duration_display")
    stats["audio_samples"] = stats.get("generated_samples")
    stats["token_count"] = stats.get("prompt_tokens")
    stats["processing_time"] = stats.get("processing_time_seconds")
    return stats


def normalize_generation_stats(stats: Optional[Dict[str, object]]) -> Dict[str, object]:
    source_stats = dict(stats or {})

    duration_seconds = _safe_float(
        _first_not_none(
            source_stats.get("duration_seconds"),
            source_stats.get("audio_duration"),
        )
    )
    if duration_seconds is None:
        duration_seconds = 0.0

    duration_display = _first_not_none(source_stats.get("duration_display"), source_stats.get("audio_duration_display"))
    if not duration_display:
        duration_display = format_duration(duration_seconds)

    sample_rate = _safe_int(source_stats.get("sample_rate"))
    if sample_rate is None:
        sample_rate = 24000

    generated_samples = _safe_int(
        _first_not_none(
            source_stats.get("generated_samples"),
            source_stats.get("audio_samples"),
            0,
        )
    )
    if generated_samples is None:
        generated_samples = 0

    prompt_tokens = _safe_int(_first_not_none(source_stats.get("prompt_tokens"), source_stats.get("token_count")))
    prompt_tokens_per_sec = _safe_float(source_stats.get("prompt_tokens_per_sec"))
    generation_samples_per_sec = _safe_float(source_stats.get("generation_samples_per_sec"))
    real_time_factor = _safe_float(source_stats.get("real_time_factor"))
    processing_time_seconds = _safe_float(_first_not_none(source_stats.get("processing_time_seconds"), source_stats.get("processing_time")))
    peak_memory_gb = _safe_float(source_stats.get("peak_memory_gb"))
    reported_samples_per_sec = _safe_float(source_stats.get("reported_samples_per_sec"))

    filename = _first_not_none(source_stats.get("filename"), "unknown.wav")
    num_chunks = _safe_int(source_stats.get("num_chunks"))
    if num_chunks is None:
        num_chunks = 1

    has_generation_metrics = bool(
        source_stats.get("has_generation_metrics")
        or prompt_tokens is not None
        or generation_samples_per_sec is not None
        or real_time_factor is not None
        or processing_time_seconds is not None
        or peak_memory_gb is not None
    )

    metrics_source = _first_not_none(source_stats.get("metrics_source"), "console" if has_generation_metrics else "computed")

    canonical = {
        "filename": str(filename),
        "duration_seconds": duration_seconds,
        "duration_display": duration_display,
        "sample_rate": sample_rate,
        "generated_samples": generated_samples,
        "prompt_tokens": prompt_tokens,
        "prompt_tokens_per_sec": prompt_tokens_per_sec,
        "generation_samples_per_sec": generation_samples_per_sec,
        "real_time_factor": real_time_factor,
        "processing_time_seconds": processing_time_seconds,
        "peak_memory_gb": peak_memory_gb,
        "reported_samples_per_sec": reported_samples_per_sec,
        "num_chunks": num_chunks,
        "use_long_text": bool(source_stats.get("use_long_text")),
        "has_generation_metrics": has_generation_metrics,
        "metrics_source": metrics_source,
    }
    return _sync_legacy_aliases(canonical)


def parse_generation_report(output_text: str) -> Optional[Dict[str, object]]:
    cleaned_output = strip_ansi(output_text)
    matches = list(REPORT_HEADER_PATTERN.finditer(cleaned_output))
    if not matches:
        return None

    match = matches[-1]
    report_section = cleaned_output[match.start():]
    filename = match.group("filename").strip()

    duration_match = DURATION_PATTERN.search(report_section)
    duration_display = duration_match.group("duration") if duration_match else None

    prompt_match = PROMPT_PATTERN.search(report_section)
    audio_match = AUDIO_PATTERN.search(report_section)
    rtf_match = RTF_PATTERN.search(report_section)
    processing_match = PROCESSING_PATTERN.search(report_section)
    peak_match = PEAK_MEMORY_PATTERN.search(report_section)
    samples_per_sec_match = SAMPLES_PER_SEC_PATTERN.search(report_section)

    parsed_report = {
        "filename": filename,
        "duration_display": duration_display,
        "duration_seconds": duration_to_seconds(duration_display) if duration_display else None,
        "prompt_tokens": _safe_int(prompt_match.group("prompt_tokens") if prompt_match else None),
        "prompt_tokens_per_sec": _safe_float(prompt_match.group("prompt_tps") if prompt_match else None),
        "generated_samples": _safe_int(audio_match.group("audio_samples") if audio_match else None),
        "generation_samples_per_sec": _safe_float(audio_match.group("audio_sps") if audio_match else None),
        "real_time_factor": _safe_float(rtf_match.group("rtf") if rtf_match else None),
        "processing_time_seconds": _safe_float(processing_match.group("processing") if processing_match else None),
        "peak_memory_gb": _safe_float(peak_match.group("peak") if peak_match else None),
        "reported_samples_per_sec": _safe_float(samples_per_sec_match.group("samples_per_sec") if samples_per_sec_match else None),
        "has_generation_metrics": True,
        "metrics_source": "console",
    }
    return normalize_generation_stats(parsed_report)


def build_generation_stats(
    *,
    filename: str,
    sample_rate: int,
    audio_samples: int,
    duration_seconds: float,
    num_chunks: int,
    use_long_text: bool,
    report: Optional[Dict[str, object]] = None,
    token_count: Optional[int] = None,
    processing_time_seconds: Optional[float] = None,
) -> Dict[str, object]:
    report = normalize_generation_stats(report) if report else {}

    raw_stats = {
        "filename": _first_not_none(report.get("filename") if report else None, filename),
        "duration_seconds": _first_not_none(report.get("duration_seconds") if report else None, duration_seconds),
        "duration_display": _first_not_none(report.get("duration_display") if report else None, format_duration(duration_seconds)),
        "sample_rate": sample_rate,
        "generated_samples": _first_not_none(report.get("generated_samples") if report else None, audio_samples),
        "prompt_tokens": _first_not_none(report.get("prompt_tokens") if report else None, token_count),
        "prompt_tokens_per_sec": report.get("prompt_tokens_per_sec") if report else None,
        "generation_samples_per_sec": report.get("generation_samples_per_sec") if report else None,
        "real_time_factor": report.get("real_time_factor") if report else None,
        "processing_time_seconds": _first_not_none(report.get("processing_time_seconds") if report else None, processing_time_seconds),
        "peak_memory_gb": report.get("peak_memory_gb") if report else None,
        "reported_samples_per_sec": report.get("reported_samples_per_sec") if report else None,
        "num_chunks": num_chunks,
        "use_long_text": use_long_text,
        "has_generation_metrics": bool(report),
        "metrics_source": "console" if report else "computed",
    }

    normalized = normalize_generation_stats(raw_stats)

    normalized = _populate_derived_metrics(normalized)

    return _sync_legacy_aliases(normalized)


def build_combined_generation_stats(
    *,
    filename: str,
    sample_rate: int,
    audio_samples: int,
    duration_seconds: float,
    num_chunks: int,
    use_long_text: bool,
    chunk_stats: List[Dict[str, object]],
    processing_time_seconds: Optional[float] = None,
) -> Dict[str, object]:
    normalized_chunks = [normalize_generation_stats(stats) for stats in (chunk_stats or [])]

    prompt_tokens_total = sum(stats["prompt_tokens"] for stats in normalized_chunks if stats["prompt_tokens"] is not None)
    prompt_tokens = prompt_tokens_total if prompt_tokens_total > 0 else None

    chunk_generated_samples_total = sum(stats["generated_samples"] for stats in normalized_chunks if stats["generated_samples"] is not None)
    generated_samples = chunk_generated_samples_total if chunk_generated_samples_total > 0 else int(audio_samples)

    collected_processing_times = [stats["processing_time_seconds"] for stats in normalized_chunks if stats["processing_time_seconds"] is not None]
    aggregated_processing_time = sum(collected_processing_times) if collected_processing_times else None
    resolved_processing_time = aggregated_processing_time if aggregated_processing_time is not None else processing_time_seconds

    peak_memory_values = [stats["peak_memory_gb"] for stats in normalized_chunks if stats["peak_memory_gb"] is not None]
    peak_memory_gb = max(peak_memory_values) if peak_memory_values else None

    prompt_tokens_per_sec = None
    generation_samples_per_sec = None
    real_time_factor = None
    if resolved_processing_time and resolved_processing_time > 0:
        if prompt_tokens is not None:
            prompt_tokens_per_sec = prompt_tokens / resolved_processing_time
        generation_samples_per_sec = generated_samples / resolved_processing_time
        if duration_seconds > 0:
            real_time_factor = duration_seconds / resolved_processing_time

    has_console_metrics = any(stats.get("metrics_source") == "console" for stats in normalized_chunks)
    has_any_metrics = bool(normalized_chunks)
    combined = normalize_generation_stats(
        {
            "filename": filename,
            "duration_seconds": duration_seconds,
            "duration_display": format_duration(duration_seconds),
            "sample_rate": sample_rate,
            "generated_samples": generated_samples,
            "prompt_tokens": prompt_tokens,
            "prompt_tokens_per_sec": prompt_tokens_per_sec,
            "generation_samples_per_sec": generation_samples_per_sec,
            "real_time_factor": real_time_factor,
            "processing_time_seconds": resolved_processing_time,
            "peak_memory_gb": peak_memory_gb,
            "num_chunks": num_chunks,
            "use_long_text": use_long_text,
            "has_generation_metrics": has_any_metrics,
            "metrics_source": "console" if has_console_metrics else "computed",
        }
    )
    combined = _populate_derived_metrics(combined)
    return _sync_legacy_aliases(combined)