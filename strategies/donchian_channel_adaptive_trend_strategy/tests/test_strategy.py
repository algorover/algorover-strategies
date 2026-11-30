import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.donchian_channel_adaptive_trend_strategy import (
    DonchianChannelAdaptiveTrendStrategy,
    DonchianChannelAdaptiveTrendStrategyConfig,
)
from strategies.donchian_channel_adaptive_trend_strategy.strategy import (
    calculate_channel_levels,
    exit_hit,
    select_entry_side,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DonchianChannelAdaptiveTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            channel_length=50,
            take_profit_percent=10.0,
            allow_long=True,
            allow_short=True,
            warmup_days=75,
        )
        strategy = DonchianChannelAdaptiveTrendStrategy(config)
        self.assertEqual(strategy.config.channel_length, 50)
        self.assertEqual(strategy.config.take_profit_percent, 10.0)
        self.assertEqual(strategy.config.leverage * strategy.config.order_fraction, 1.0)
        self.assertTrue(strategy.config.allow_long)
        self.assertTrue(strategy.config.allow_short)

    def test_channel_and_exit_levels_match_source_formulas(self):
        levels = calculate_channel_levels([100.0, 120.0, 110.0], [90.0, 95.0, 80.0], 10.0)
        self.assertEqual(levels.high, 120.0)
        self.assertEqual(levels.low, 80.0)
        self.assertEqual(levels.center, 100.0)
        self.assertEqual(levels.long_target, 132.0)
        self.assertEqual(levels.short_target, 72.0)
        self.assertTrue(exit_hit(is_long=True, bar_high=133.0, bar_low=110.0, levels=levels))
        self.assertTrue(exit_hit(is_long=False, bar_high=90.0, bar_low=71.0, levels=levels))
        self.assertTrue(exit_hit(is_long=True, bar_high=110.0, bar_low=99.0, levels=levels))
        self.assertTrue(exit_hit(is_long=False, bar_high=101.0, bar_low=75.0, levels=levels))

    def test_entry_direction_and_switches(self):
        levels = calculate_channel_levels([120.0], [80.0], 10.0)
        self.assertEqual(
            select_entry_side(
                bar_open=110.0,
                bar_high=121.0,
                bar_low=90.0,
                bar_close=118.0,
                levels=levels,
                allow_long=True,
                allow_short=True,
            ),
            OrderSide.BUY,
        )
        self.assertEqual(
            select_entry_side(
                bar_open=90.0,
                bar_high=110.0,
                bar_low=79.0,
                bar_close=82.0,
                levels=levels,
                allow_long=True,
                allow_short=True,
            ),
            OrderSide.SELL,
        )
        self.assertIsNone(
            select_entry_side(
                bar_open=110.0,
                bar_high=121.0,
                bar_low=90.0,
                bar_close=118.0,
                levels=levels,
                allow_long=False,
                allow_short=True,
            ),
        )

    def test_default_preset_is_loadable_and_consistent(self):
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_data = preset["strategy"]
        config = DonchianChannelAdaptiveTrendStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            channel_length=strategy_data["channel_length"],
            take_profit_percent=strategy_data["take_profit_percent"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            allow_long=strategy_data["allow_long"],
            allow_short=strategy_data["allow_short"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.channel_length, 0)
        self.assertGreaterEqual(config.warmup_days, config.channel_length)
        self.assertEqual(preset["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))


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

from strategies.donchian_channel_adaptive_trend_strategy import strategy as strategy_module
from strategies.donchian_channel_adaptive_trend_strategy.strategy import DonchianChannelAdaptiveTrendStrategy, DonchianChannelAdaptiveTrendStrategyConfig

PACKAGE = _V3Path(__file__).resolve().parents[1]
V3_SLUG = "donchian-channel-adaptive-trend-strategy"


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
        result = DonchianChannelAdaptiveTrendStrategy._quantity(stub, price, **kwargs)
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
    return DonchianChannelAdaptiveTrendStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianChannelAdaptiveTrendStrategy(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianChannelAdaptiveTrendStrategy(_config())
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


def _long_stub(*, long=False, short=False, pending=False, **attrs):
    calls = []
    state = {"positions": [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(**dict(_preset()["strategy"], instrument_id=INSTRUMENT)),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda *args: calls.append(("enter", *args)),
        **attrs,
    )
    for name in ("_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(DonchianChannelAdaptiveTrendStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: open_))


LEVELS = strategy_module.calculate_channel_levels([120.0], [80.0], 10.0)


def _stub(armed=True, **kw):
    stub, calls, state = _long_stub(_levels=lambda: LEVELS, _append=lambda bar: None, _armed=armed, **kw)
    stub.config.allow_long = stub.config.allow_short = True
    return stub, calls, state


def test_v3_armed_flat_breakout_enters():
    stub, calls, _ = _stub()
    DonchianChannelAdaptiveTrendStrategy.on_bar(stub, _market_bar(121.0, 100.0, 118.0, open_=110.0))
    assert calls == [("enter", _V3Side.BUY, 118.0)] and stub._armed is False
    stub2, calls2, _ = _stub(pending=True)
    DonchianChannelAdaptiveTrendStrategy.on_bar(stub2, _market_bar(121.0, 100.0, 118.0, open_=110.0))
    assert calls2 == []


@pytest.mark.parametrize("side,bar", [("long", (110.0, 99.0, 105.0)), ("long", (133.0, 110.0, 125.0)),
                                      ("short", (101.0, 85.0, 90.0)), ("short", (90.0, 71.0, 75.0))])
def test_v3_midline_stop_or_target_cancels_closes_reduce_only_and_latches(side, bar):
    stub, calls, _ = _stub(armed=False, long=side == "long", short=side == "short")
    DonchianChannelAdaptiveTrendStrategy.on_bar(stub, _market_bar(*bar))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    DonchianChannelAdaptiveTrendStrategy.on_bar(stub, _market_bar(121.0, 100.0, 118.0, open_=110.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    stub._armed = True
    DonchianChannelAdaptiveTrendStrategy.on_bar(stub, _market_bar(121.0, 100.0, 118.0, open_=110.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _V3Side.BUY, 118.0)


if __name__ == "__main__":
    unittest.main()
