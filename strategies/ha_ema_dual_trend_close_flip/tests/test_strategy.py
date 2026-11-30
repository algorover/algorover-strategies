import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ha_ema_dual_trend_close_flip import HaEmaDualTrendCloseFlip, HaEmaDualTrendCloseFlipConfig


def _bar(close: float, ts: int, spread: float = 50.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HaEmaDualTrendCloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HaEmaDualTrendCloseFlip(config)
        self.assertEqual(strategy.config.fast_ema_length, 15)

    def test_advance_synthetic_bars(self) -> None:
        config = HaEmaDualTrendCloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HaEmaDualTrendCloseFlip(config)
        price = 50000.0
        for i in range(60):
            price += 100.0 if i % 7 == 0 else -20.0
            result = strategy._advance(_bar(price, (i + 1) * 3_600_000_000_000), trade=False)
            if i >= 49:
                self.assertIsNone(result)
        self.assertIsNotNone(strategy._prev_ha_close)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.ha_ema_dual_trend_close_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = HaEmaDualTrendCloseFlip._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HaEmaDualTrendCloseFlipConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = HaEmaDualTrendCloseFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, config=None, **extra):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {"instrument_id": INSTRUMENT, **_preset()["strategy"], **(config or {})}
    cfg["instrument_id"] = INSTRUMENT
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short,
                                  is_flat=lambda i: not (long or short)),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        **extra,
    )
    stub._v3_signals = signals
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        if hasattr(HaEmaDualTrendCloseFlip, name):
            setattr(stub, name, MethodType(getattr(HaEmaDualTrendCloseFlip, name), stub))
    return stub, calls, state


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, signals=_HOLD_LONG)
    _on_bar(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0))
    assert calls == []
    _on_bar(stub, _market_bar(101.0, 100.0 - pct, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(short=True, avg_px_open=100.0, signals=_HOLD_SHORT)
    _on_bar(stub, _market_bar(100.0 + pct - 0.01, 99.0, 100.0))
    assert calls == []
    _on_bar(stub, _market_bar(100.0 + pct, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_stop_from_avg_px_open_or_closes_unrecorded_position():
    # A freshly constructed strategy has no in-memory entry state; the stop is derived from
    # the cached position's avg_px_open, and a net position without a record is closed.
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True, avg_px_open=200.0, signals=_HOLD_LONG)
    _on_bar(stub, _market_bar(201.0, 200.0 * (1 - pct / 100.0), 200.0))
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    _on_bar(stub2, _market_bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


def test_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _stub(short=True, signals=_LONG)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert not [c for c in calls if c[0] == "enter"]
    # Still exposed: no entry.
    HaEmaDualTrendCloseFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(short=True, signals=_LONG)
    _on_bar(stub2, _market_bar(101.0, 99.5, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    HaEmaDualTrendCloseFlip.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]
    stub3, calls3, state3 = _stub(short=True, signals=_LONG)
    _on_bar(stub3, _market_bar(101.0, 99.5, 100.0))
    state3["positions"] = []
    HaEmaDualTrendCloseFlip.on_position_closed(stub3, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls3[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        HaEmaDualTrendCloseFlip(_config(**overrides))


_LONG = {"ha_close": 200.0, "fast": 100.0, "long": True, "short": False}
_SHORT = {"ha_close": 50.0, "fast": 100.0, "long": False, "short": True}
_HOLD_LONG = {"ha_close": 200.0, "fast": 100.0, "long": False, "short": False}
_HOLD_SHORT = {"ha_close": 50.0, "fast": 100.0, "long": False, "short": False}


def _stub(**kwargs):
    kwargs.setdefault("signals", {"ha_close": 100.0, "fast": 100.0, "long": False, "short": False})
    stub, calls, state = _bar_stub(**kwargs)
    stub._advance = lambda bar, trade: stub._v3_signals
    return stub, calls, state


def _on_bar(stub, bar):
    HaEmaDualTrendCloseFlip.on_bar(stub, bar)


def test_fast_ema_breach_closes_without_reentry():
    stub, calls, _ = _stub(long=True, signals=_SHORT | {"short": False})
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is None
    stub2, calls2, _ = _stub(long=True, signals=_HOLD_LONG)
    _on_bar(stub2, _market_bar(101.0, 99.5, 100.0))
    assert calls2 == []


def test_flat_signal_opens_and_pending_blocks_entry():
    stub, calls, _ = _stub(signals=_SHORT)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _ = _stub(signals=_LONG, pending=True)
    _on_bar(stub2, _market_bar(101.0, 99.5, 100.0))
    assert calls2 == []


if __name__ == "__main__":
    unittest.main()
