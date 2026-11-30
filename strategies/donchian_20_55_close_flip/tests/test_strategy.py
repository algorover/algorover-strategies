import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.donchian_20_55_close_flip import (
    Donchian2055CloseFlip,
    Donchian2055CloseFlipConfig,
)


def _bar(
    *,
    close: float,
    high: float | None = None,
    low: float | None = None,
    ts: int,
) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    hi = high if high is not None else close + 100.0
    lo = low if low is not None else close - 100.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Donchian2055CloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Donchian2055CloseFlip(config)
        self.assertEqual(strategy.config.fast_period, 20)
        self.assertEqual(strategy.config.slow_period, 55)

    def test_advance_synthetic_bars(self) -> None:
        config = Donchian2055CloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Donchian2055CloseFlip(config)
        day_ns = 86_400_000_000_000
        for i in range(70):
            strategy._advance(_bar(close=50000.0 + i * 10.0, ts=(i + 1) * day_ns), trade=False)

    def test_breakout_signals_after_warmup(self) -> None:
        config = Donchian2055CloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Donchian2055CloseFlip(config)
        day_ns = 86_400_000_000_000
        base = 50000.0
        for i in range(60):
            strategy._advance(_bar(close=base, high=base + 50, low=base - 50, ts=(i + 1) * day_ns), trade=False)
        signals = strategy._advance(
            _bar(close=base + 5000.0, high=base + 5100.0, low=base - 50.0, ts=61 * day_ns),
            trade=True,
        )
        self.assertIsNotNone(signals)
        assert signals is not None
        self.assertIn(OrderSide.BUY, signals)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide as _V3Side
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.donchian_20_55_close_flip import strategy as strategy_module
from strategies.donchian_20_55_close_flip.strategy import Donchian2055CloseFlip, Donchian2055CloseFlipConfig

PACKAGE = _V3Path(__file__).resolve().parents[1]
V3_SLUG = "donchian-20-55-close-flip"


def _preset() -> dict:
    return _v3_json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _v3_json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Donchian2055CloseFlip._qty(stub, price, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == V3_SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return Donchian2055CloseFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_period": 55},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Donchian2055CloseFlip(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Donchian2055CloseFlip(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    c = strategy.config
    for venue in preset["backtest"]["venues"].values():
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue.get("default_leverage", 1.0)
    assert c.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.3)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


INSTRUMENT = _preset()["strategy"]["instrument_id"]
SIGNAL_BAR = _V3BarType.from_str(_preset()["strategy"]["bar_type"])


def _flip_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
               open_positions=None, stop_loss_pct=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = dict(_preset()["strategy"], instrument_id=INSTRUMENT)
    if stop_loss_pct is not None:
        cfg["stop_loss_pct"] = stop_loss_pct
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, **kw: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Donchian2055CloseFlip, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: open_))


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flip_stub(short=True, signal=[_V3Side.BUY])
    Donchian2055CloseFlip.on_bar(stub, _market_bar(101.0, 99.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (_V3Side.BUY, 101.0)
    state["positions"] = []
    Donchian2055CloseFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", _V3Side.BUY, 101.0)
    assert stub._deferred_entry is None


def test_v3_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _flip_stub(long=True, signal=[_V3Side.SELL])
    Donchian2055CloseFlip.on_bar(stub, _market_bar(101.0, 99.0, 99.5))
    Donchian2055CloseFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _flip_stub(long=True, signal=[_V3Side.SELL])
    Donchian2055CloseFlip.on_bar(stub2, _market_bar(101.0, 99.0, 99.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    Donchian2055CloseFlip.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_flat_signal_enters_directly():
    stub, calls, _ = _flip_stub(signal=[_V3Side.SELL])
    Donchian2055CloseFlip.on_bar(stub, _market_bar(101.0, 99.0, 99.5))
    assert calls == [("enter", _V3Side.SELL, 99.5)]


def test_v3_long_stop_loss_cancels_and_closes_reduce_only_without_flip():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(long=True, signal=[_V3Side.SELL], avg_px_open=100.0)
    Donchian2055CloseFlip.on_bar(stub, _market_bar(101.0, 100.0 - pct, 100.0 - pct + 0.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry_boundary():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(short=True, signal=[], avg_px_open=100.0)
    Donchian2055CloseFlip.on_bar(stub, _market_bar(100.0 + pct - 0.1, 99.0, 100.0))
    assert calls == []
    Donchian2055CloseFlip.on_bar(stub, _market_bar(100.0 + pct, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, signal=[], open_positions=[])
    Donchian2055CloseFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _flip_stub(pending=True, signal=[_V3Side.BUY])
    stub._exit_pending = True
    Donchian2055CloseFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Donchian2055CloseFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _V3Side.BUY, 100.0)



def test_v3_conflicting_signals_do_not_trade():
    stub, calls, _ = _flip_stub(signal=[_V3Side.BUY, _V3Side.SELL])
    Donchian2055CloseFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _flip_stub(long=True, signal=[_V3Side.BUY, _V3Side.BUY])
    Donchian2055CloseFlip.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


if __name__ == "__main__":
    unittest.main()
