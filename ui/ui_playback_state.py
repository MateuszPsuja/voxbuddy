from typing import Dict, Optional, Tuple


def reset_playback_position(state: Dict[str, object]) -> None:
    state["current_frame"] = 0
    state["progress"] = 0.0
    state["elapsed_seconds"] = 0.0


def start_playback_session(state: Dict[str, object], *, reset_finished: bool = True) -> int:
    if reset_finished and state.get("phase") in {"finished", "stopped"}:
        reset_playback_position(state)
    state["session_id"] = int(state.get("session_id", 0)) + 1
    state["phase"] = "playing"
    return state["session_id"]


def is_active_session(
    state: Dict[str, object],
    session_id: int,
    *,
    require_popup_open: bool = False,
    required_phase: Optional[str] = None,
) -> bool:
    if require_popup_open and not state.get("popup_open"):
        return False
    if int(state.get("session_id", 0)) != int(session_id):
        return False
    if required_phase is not None and state.get("phase") != required_phase:
        return False
    return True


def apply_playback_progress(state: Dict[str, object], played_frames: int, total_frames: int) -> Tuple[int, int, int]:
    clamped_total = max(int(total_frames or 0), 1)
    clamped_played = max(0, min(int(played_frames or 0), clamped_total))
    sample_rate = max(int(state.get("sample_rate") or 24000), 1)

    state["current_frame"] = clamped_played
    state["progress"] = clamped_played / clamped_total
    state["elapsed_seconds"] = clamped_played / sample_rate
    return clamped_played, clamped_total, sample_rate


def apply_playback_finish(state: Dict[str, object], play_result, *, total_frames_fallback: int = 0) -> Tuple[bool, bool]:
    success = bool(play_result and play_result.get("success"))
    stopped = bool(play_result and play_result.get("stopped"))
    fallback_total = int(total_frames_fallback or state.get("current_frame", 0) or 0)
    total_frames = max(int((play_result or {}).get("total_frames", fallback_total)), 1)
    played_frames = int((play_result or {}).get("played_frames", state.get("current_frame", 0)))
    apply_playback_progress(state, played_frames, total_frames)

    if success and not stopped:
        state["phase"] = "finished"
        state["current_frame"] = total_frames
        state["progress"] = 1.0
        if state.get("duration_seconds"):
            state["elapsed_seconds"] = float(state.get("duration_seconds"))
    elif not (stopped and state.get("phase") == "stopped"):
        state["phase"] = "idle"

    return success, stopped
