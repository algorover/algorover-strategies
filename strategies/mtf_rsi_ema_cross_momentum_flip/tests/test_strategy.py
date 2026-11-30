import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_rsi_ema_cross_momentum_flip import (
    MtfRsiEmaCrossMomentumFlip,
    MtfRsiEmaCrossMomentumFlipConfig,
)


def _bar(spec: str, close: float, i: int) -> Bar:
    bt = BarType.from_str(f"BTCUSDT-PERP.BINANCE-{spec}")
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bt,
        open=px,
        high=px,
        low=px,
        close=px,
        volume=Quantity.from_str("1"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MtfRsiEmaCrossMomentumFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ema1_length, 39)

    def test_advance_signal_path(self):
        strategy = MtfRsiEmaCrossMomentumFlip(
            MtfRsiEmaCrossMomentumFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                ema1_length=5,
                ema2_length=8,
                ema3_length=10,
                ema4_length=12,
                warmup_days=30,
            )
        )
        strategy._daily_rsi_value = 60.0
        strategy._weekly_rsi_value = 60.0
        for i in range(20):
            close = 50000.0 + (i % 4) * 100.0
            result = strategy._advance_signal(
                _bar("1-HOUR-LAST-EXTERNAL", close, i),
                trade=False,
            )
            if i < 11:
                self.assertIsNone(result)
        for i in range(20, 30):
            close = 50000.0 + i * 20.0
            result = strategy._advance_signal(
                _bar("1-HOUR-LAST-EXTERNAL", close, i),
                trade=True,
            )
            if result is not None:
                self.assertIn("buy", result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _V3BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId  # noqa: E402

from strategies.mtf_rsi_ema_cross_momentum_flip import MtfRsiEmaCrossMomentumFlip as _V3Cls, MtfRsiEmaCrossMomentumFlipConfig as _V3Cfg  # noqa: E402
from strategies.mtf_rsi_ema_cross_momentum_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = _V3BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
V3_OTHER_BAR = _V3BarType.from_str("BTCUSDT-PERP.BINANCE-1-WEEK-LAST-EXTERNAL")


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
        result = _V3Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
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


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3Cfg(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _V3Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _V3Cls(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar_stub(*, long=False, short=False, pending=False, signal={"buy": False, "sell": False, "exit_long": False, "exit_short": False},
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        daily_bar_type=V3_OTHER_BAR, weekly_bar_type=V3_OTHER_BAR,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance_signal=lambda bar, trade: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(_V3Cls, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal={"buy": True, "sell": False, "exit_long": False, "exit_short": True})
    _V3Cls.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    _V3Cls.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_short_flip_from_long_is_deferred():
    stub, calls, _ = _bar_stub(long=True, signal={"buy": False, "sell": True, "exit_long": True, "exit_short": False})
    _V3Cls.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 99.0)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal={"buy": True, "sell": False, "exit_long": False, "exit_short": True})
    _V3Cls.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    _V3Cls.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal={"buy": True, "sell": False, "exit_long": False, "exit_short": True})
    _V3Cls.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _V3Cls.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_loss_cancels_and_closes_reduce_only_without_flip():
    low = 100.0 * (100.0 - 5.0) / 100.0
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _V3Cls.on_bar(stub, _market_bar(101.0, low + 0.01, 100.5))
    assert calls == []
    stub._advance_signal = lambda bar, trade: {"buy": False, "sell": True, "exit_long": True, "exit_short": False}
    _V3Cls.on_bar(stub, _market_bar(101.0, low, 100.5))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    high = 100.0 * (100.0 + 5.0) / 100.0
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _V3Cls.on_bar(stub, _market_bar(high - 0.01, 99.0, 100.0))
    assert calls == []
    _V3Cls.on_bar(stub, _market_bar(high, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signal={"buy": True, "sell": False, "exit_long": False, "exit_short": True})
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_stop_is_rebuilt_from_avg_px_open():
    # No in-memory stop state exists: the stop derives from the recovered position avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _V3Cls.on_bar(stub, _market_bar(201.0, 200.0 * (100.0 - 5.0) / 100.0, 190.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal={"buy": True, "sell": False, "exit_long": False, "exit_short": True})
    stub._exit_pending = True
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_flat_signal_enters_and_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(signal={"buy": False, "sell": True, "exit_long": True, "exit_short": False})
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub, calls, _ = _bar_stub(long=True, signal={"buy": True, "sell": False, "exit_long": False, "exit_short": True})
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_source_exit_closes_reduce_only_without_entry():
    exit_long = {"buy": False, "sell": False, "exit_long": True, "exit_short": False}
    stub, calls, _ = _bar_stub(long=True, signal=exit_long)
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry is None and stub._exit_pending is False


def test_source_exit_with_same_side_reentry_is_deferred():
    # Source: exit_long closes, then a same-bar buy re-enters; now only after flat.
    both = {"buy": True, "sell": False, "exit_long": True, "exit_short": False}
    stub, calls, _ = _bar_stub(long=True, signal=both)
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
