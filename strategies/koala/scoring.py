"""Koala entry state machine ported from Senpi koala-producer v1.0.1."""

from __future__ import annotations


def _f(value, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def should_enter(
    state: dict | None,
    fire_once: bool,
    re_entry_cooldown_hours: float,
    now_ts: float,
) -> bool:
    first_entry_at = state.get("first_entry_at") if state else None

    if fire_once:
        return first_entry_at is None

    if first_entry_at is None:
        return True

    last_exit_at = state.get("last_exit_at") if state else None
    if last_exit_at is None:
        return False

    try:
        last_exit = float(last_exit_at)
    except (TypeError, ValueError):
        return False

    cooldown_sec = float(re_entry_cooldown_hours) * 3600.0
    return (now_ts - last_exit) >= cooldown_sec


def record_entry(state: dict | None, now_ts: float) -> dict:
    new_state = dict(state or {})
    if not new_state.get("first_entry_at"):
        new_state["first_entry_at"] = float(now_ts)
        new_state["last_entry_at"] = float(now_ts)
        new_state["total_entries"] = int(new_state.get("total_entries", 0)) + 1
    return new_state


def record_exit(state: dict | None, now_ts: float) -> dict:
    new_state = dict(state or {})
    new_state["last_exit_at"] = float(now_ts)
    return new_state


def empty_state() -> dict:
    return {
        "first_entry_at": None,
        "last_entry_at": None,
        "last_exit_at": None,
        "total_entries": 0,
    }


def prune_signaled(signaled: dict[str, float], ttl: float, now: float) -> dict[str, float]:
    cutoff = now - (ttl * 4.0)
    return {key: value for key, value in (signaled or {}).items() if value >= cutoff}


def was_recently_signaled(signaled: dict[str, float], asset: str, ttl: float, now: float) -> bool:
    if not asset:
        return False
    last = (signaled or {}).get(asset.upper())
    if last is None:
        return False
    return (now - last) < ttl
