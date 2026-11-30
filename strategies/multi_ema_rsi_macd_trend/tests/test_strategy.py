from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.multi_ema_rsi_macd_trend import __all__
from strategies.multi_ema_rsi_macd_trend.strategy import MultiEmaRsiMacdTrend
from strategies.multi_ema_rsi_macd_trend.strategy import MultiEmaRsiMacdTrendConfig
from strategies.multi_ema_rsi_macd_trend.strategy import bar_exit_reason
from strategies.multi_ema_rsi_macd_trend.strategy import multi_ema_signal


class SignalTest(unittest.TestCase):
    def test_long_requires_bullish_cascade_zero_cross_and_rsi(self) -> None:
        self.assertEqual(multi_ema_signal(5, 4, 3, 2, -0.1, 0.1, 51, 50), "LONG")
        self.assertIsNone(multi_ema_signal(5, 4, 3, 2, 0.1, 0.2, 51, 50))
        self.assertIsNone(multi_ema_signal(5, 4, 3, 2, -0.1, 0.1, 50, 50))

    def test_short_accepts_either_direction_zero_cross(self) -> None:
        self.assertEqual(multi_ema_signal(2, 3, 4, 5, -0.1, 0.1, 49, 50), "SHORT")
        self.assertEqual(multi_ema_signal(2, 3, 4, 5, 0.1, -0.1, 49, 50), "SHORT")

    def test_cascade_must_be_strict(self) -> None:
        self.assertIsNone(multi_ema_signal(5, 5, 3, 2, -0.1, 0.1, 51, 50))


class ExitTest(unittest.TestCase):
    def test_long_uses_ema_stop_and_literal_multiplied_limit(self) -> None:
        self.assertEqual(bar_exit_reason(1, 105, 110, 99, 100, 300), "STOP_LOSS")
        self.assertEqual(bar_exit_reason(1, 305, 310, 300, 100, 300), "TAKE_PROFIT")

    def test_short_limit_above_open_is_immediately_marketable(self) -> None:
        self.assertEqual(bar_exit_reason(-1, 100, 105, 95, 110, 330), "TAKE_PROFIT")


class ConfigTest(unittest.TestCase):
    def test_explicit_source_defaults(self) -> None:
        config = MultiEmaRsiMacdTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(
            (
                config.ema_fastest_period,
                config.ema_fast_period,
                config.ema_slow_period,
                config.ema_slowest_period,
            ),
            (5, 14, 34, 55),
        )
        self.assertEqual((config.rsi_period, config.rsi_midpoint), (14, 50.0))
        self.assertEqual(
            (config.macd_fast_period, config.macd_slow_period, config.macd_signal_period),
            (12, 26, 9),
        )
        self.assertEqual(config.take_profit_multiplier, 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = MultiEmaRsiMacdTrendConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 6, config.ema_slowest_period)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["MultiEmaRsiMacdTrend", "MultiEmaRsiMacdTrendConfig"])
        self.assertTrue(issubclass(MultiEmaRsiMacdTrendConfig, StrategyConfig))
        self.assertTrue(issubclass(MultiEmaRsiMacdTrend, Strategy))


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.multi_ema_rsi_macd_trend import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = MultiEmaRsiMacdTrend
SLUG = "multi-ema-rsi-macd-trend"
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    return MultiEmaRsiMacdTrendConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0 * 63924.6, rel=1e-4)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _indicators(ema_slow=95.0):
    value = lambda v: SimpleNamespace(value=v)
    return SimpleNamespace(
        update_raw=lambda close: None, initialized=True, previous_macd_line=-1.0, macd_line=1.0,
        ema_fastest=value(4.0), ema_fast=value(3.0), ema_slow=value(ema_slow), ema_slowest=value(1.0),
        rsi=value(60.0),
    )


def _bar_stub(*, long=False, short=False, pending=False, side=0, stop=None,
              avg_px_open=100.0, open_positions=None, entered=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), indicators=_indicators(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, rsi_midpoint=50.0,
                               take_profit_multiplier=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        position_side=side, stop_loss=stop, take_profit=None if stop is None else stop * 3.0,
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or entered,
    )
    for name in ("_latch_exit", "_strategy_entry", "_is_flat", "_clear_trade_state", "_source_exit_reached"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(open_, high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, open=value(open_), high=value(high), low=value(low),
                           close=value(close))


def _on_bar(stub, bar, signal=None):
    with patch.object(strategy_module, "multi_ema_signal", return_value=signal):
        CLS.on_bar(stub, bar)


QUIET = (100.0, 101.0, 99.0, 100.0)


def test_flat_signal_opens_and_sets_source_stop_state():
    stub, calls, _ = _bar_stub()
    _on_bar(stub, _market_bar(*QUIET), "LONG")
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub.position_side == 1 and stub.stop_loss == 95.0 and stub.take_profit == 285.0


def test_rejected_sizing_leaves_strategy_flat():
    stub, calls, _ = _bar_stub(entered=False)
    _on_bar(stub, _market_bar(*QUIET), "SHORT")
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    assert stub.position_side == 0 and stub.stop_loss is None


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, side=1, stop=50.0)
    _on_bar(stub, _market_bar(*QUIET), "SHORT")
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0, 95.0) and stub.position_side == 0
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert stub.position_side == -1 and stub.stop_loss == 95.0 and stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, side=1, stop=50.0)
    _on_bar(stub, _market_bar(*QUIET), "SHORT")
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, side=1, stop=50.0)
    _on_bar(stub2, _market_bar(*QUIET), "SHORT")
    assert calls2 == [("close", V3_INSTRUMENT, True)] and stub2._deferred_entry is not None
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_source_stop_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, side=1, stop=95.0)
    _on_bar(stub, _market_bar(100.0, 101.0, 95.0, 96.0), "SHORT")
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.position_side == 0 and stub._deferred_entry is None


def test_source_stop_not_reached_holds():
    stub, calls, _ = _bar_stub(long=True, side=1, stop=95.0)
    _on_bar(stub, _market_bar(100.0, 101.0, 95.01, 96.0))
    assert calls == [] and stub.position_side == 1


def test_restart_position_without_stop_state_is_closed():
    stub, calls, _ = _bar_stub(long=True)
    _on_bar(stub, _market_bar(*QUIET), "LONG")
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, side=1, stop=95.0, open_positions=[])
    _on_bar(stub, _market_bar(*QUIET))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub()
    stub._exit_pending = True
    pending = {"value": True}
    stub._has_pending_orders = lambda: pending["value"]
    _on_bar(stub, _market_bar(*QUIET), "LONG")
    assert stub._exit_pending is True and calls == []
    pending["value"] = False
    _on_bar(stub, _market_bar(*QUIET), "LONG")
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, side=1, stop=95.0)
    _on_bar(stub, _market_bar(*QUIET), "LONG")
    assert calls == []


if __name__ == "__main__":
    unittest.main()
