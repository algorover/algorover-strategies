import inspect
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.donchian_adaptive_moving_average import (
    DonchianAdaptiveMovingAverage,
    DonchianAdaptiveMovingAverageConfig,
)
from strategies.donchian_adaptive_moving_average.strategy import _SignalEngine


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DonchianAdaptiveMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            long_period=20,
            short_period=5,
            band_factor=1.0,
        )
        strategy = DonchianAdaptiveMovingAverage(config)
        self.assertEqual(strategy.config.long_period, 20)
        self.assertEqual(strategy.config.short_period, 5)
        self.assertEqual(strategy.config.band_factor, 1.0)

    def test_signal_engine_uses_previous_bar_levels(self):
        engine = _SignalEngine(long_period=3, short_period=2, band_factor=1.0)
        self.assertFalse(engine.advance(101.0, 99.0, 100.0).enter_long)
        self.assertFalse(engine.advance(102.0, 100.0, 101.0).enter_long)
        self.assertFalse(engine.advance(103.0, 101.0, 102.0).enter_long)

        breakout = engine.advance(110.0, 108.0, 109.0)
        self.assertTrue(breakout.enter_long)
        self.assertTrue(breakout.exit_short)
        self.assertFalse(breakout.enter_short)
        self.assertFalse(breakout.exit_long)

    def test_signal_engine_preserves_symmetric_exit_logic(self):
        engine = _SignalEngine(long_period=3, short_period=2, band_factor=1.0)
        for close in (100.0, 101.0, 102.0):
            engine.advance(close + 1.0, close - 1.0, close)

        breakdown = engine.advance(94.0, 92.0, 93.0)
        self.assertTrue(breakdown.enter_short)
        self.assertTrue(breakdown.exit_long)
        self.assertFalse(breakdown.enter_long)
        self.assertFalse(breakdown.exit_short)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = DonchianAdaptiveMovingAverageConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            long_period=values["long_period"],
            short_period=values["short_period"],
            band_factor=values["band_factor"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLessEqual(config.short_period, config.long_period)
        self.assertGreaterEqual(config.warmup_days, config.long_period + 1)

    def test_package_exports_exactly_one_concrete_pair(self):
        import strategies.donchian_adaptive_moving_average as package

        config_types = []
        strategy_types = []
        for name in package.__all__:
            value = getattr(package, name)
            if inspect.isclass(value) and issubclass(value, StrategyConfig):
                config_types.append(value)
            if inspect.isclass(value) and issubclass(value, Strategy):
                strategy_types.append(value)
        self.assertEqual(config_types, [DonchianAdaptiveMovingAverageConfig])
        self.assertEqual(strategy_types, [DonchianAdaptiveMovingAverage])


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

from strategies.donchian_adaptive_moving_average import strategy as strategy_module
from strategies.donchian_adaptive_moving_average.strategy import DonchianAdaptiveMovingAverage, DonchianAdaptiveMovingAverageConfig

PACKAGE = _V3Path(__file__).resolve().parents[1]
V3_SLUG = "donchian-adaptive-moving-average"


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
        result = DonchianAdaptiveMovingAverage._quantity(stub, price, **kwargs)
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
    return DonchianAdaptiveMovingAverageConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"short_period": 30},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianAdaptiveMovingAverage(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianAdaptiveMovingAverage(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    c = strategy.config
    for venue in preset["backtest"]["venues"].values():
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue.get("default_leverage", 1.0)
    assert c.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.95)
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
    for name in ("_latch_exit", "_is_flat", "_open_or_reverse"):
        setattr(stub, name, MethodType(getattr(DonchianAdaptiveMovingAverage, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: open_))


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flip_stub(short=True, signal=strategy_module.ChannelSignals(True, False, False, True))
    DonchianAdaptiveMovingAverage.on_bar(stub, _market_bar(101.0, 99.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (_V3Side.BUY, 101.0)
    state["positions"] = []
    DonchianAdaptiveMovingAverage.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", _V3Side.BUY, 101.0)
    assert stub._deferred_entry is None


def test_v3_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _flip_stub(long=True, signal=strategy_module.ChannelSignals(False, True, True, False))
    DonchianAdaptiveMovingAverage.on_bar(stub, _market_bar(101.0, 99.0, 99.5))
    DonchianAdaptiveMovingAverage.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _flip_stub(long=True, signal=strategy_module.ChannelSignals(False, True, True, False))
    DonchianAdaptiveMovingAverage.on_bar(stub2, _market_bar(101.0, 99.0, 99.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DonchianAdaptiveMovingAverage.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_flat_signal_enters_directly():
    stub, calls, _ = _flip_stub(signal=strategy_module.ChannelSignals(False, True, True, False))
    DonchianAdaptiveMovingAverage.on_bar(stub, _market_bar(101.0, 99.0, 99.5))
    assert calls == [("enter", _V3Side.SELL, 99.5)]


@pytest.mark.parametrize("side", ["long", "short"])
def test_v3_boundary_exit_cancels_closes_reduce_only_and_latches(side):
    exit_signal = strategy_module.ChannelSignals(False, False, side == "long", side == "short")
    stub, calls, _ = _flip_stub(long=side == "long", short=side == "short", signal=exit_signal)
    DonchianAdaptiveMovingAverage.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    long_signal = strategy_module.ChannelSignals(True, False, False, True)
    stub, calls, _ = _flip_stub(pending=True, signal=long_signal)
    stub._exit_pending = True
    DonchianAdaptiveMovingAverage.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DonchianAdaptiveMovingAverage.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _V3Side.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
