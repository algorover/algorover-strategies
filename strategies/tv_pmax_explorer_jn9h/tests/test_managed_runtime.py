"""Strategy Refactor V3 managed sizing, flip, stop and latch tests."""
from __future__ import annotations

import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_pmax_explorer_jn9h import TvPmaxExplorerJn9h, TvPmaxExplorerJn9hConfig
from strategies.tv_pmax_explorer_jn9h import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_strategy(**overrides):
    cfg = {**_preset(), **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = TvPmaxExplorerJn9h._qty(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_approval_emits_slug(capsys):
    strategy = _sizing_strategy()
    _size(strategy)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "tv-pmax-explorer-jn9h"


def _v3_config(**overrides):
    cfg = {**_preset(), **overrides}
    cfg["instrument_id"] = INSTRUMENT
    cfg["bar_type"] = BAR_TYPE
    return TvPmaxExplorerJn9hConfig(**cfg)


def test_preset_loads_and_matches_manifest():
    preset = json.loads((PACKAGE / "configs/default.json").read_text())
    strategy = TvPmaxExplorerJn9h(_v3_config())
    manifest = _manifest()
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    profile = manifest["execution_profile"]
    assert strategy.config.leverage == profile["default_leverage"]


BAR = BAR_TYPE
STOP = 50.0


def _market_bar(high, low, close, ts_event=1_700_000_000_000_000_000):
    return SimpleNamespace(
        bar_type=BAR,
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
        ts_event=ts_event,
    )


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), avg_px_open=100.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=STOP),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: positions),
        _exit_pending=False, _deferred_entry=None,
        _signals=lambda bar: signals,
        _has_pending=lambda: pending,
        _in_timerange=lambda ts: True,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(TvPmaxExplorerJn9h, name), stub))
    return stub, calls


def test_flip_closes_before_opposite_entry():
    stub, calls = _bar_stub(short=True, signals=(True, False))
    TvPmaxExplorerJn9h.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
