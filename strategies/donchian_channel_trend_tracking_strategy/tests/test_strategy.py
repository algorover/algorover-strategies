import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.donchian_channel_trend_tracking_strategy.strategy import DonchianChannelTrendTrackingStrategy
from strategies.donchian_channel_trend_tracking_strategy.strategy import DonchianChannelTrendTrackingStrategyConfig


class _Price:
    def __init__(self, value: float) -> None:
        self._value = value

    def as_double(self) -> float:
        return self._value


class _Bar:
    def __init__(self, high: float, low: float, close: float) -> None:
        self.high = _Price(high)
        self.low = _Price(low)
        self.close = _Price(close)


def _config(**overrides) -> DonchianChannelTrendTrackingStrategyConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
    }
    values.update(overrides)
    return DonchianChannelTrendTrackingStrategyConfig(**values)


class DonchianChannelTrendTrackingStrategyTest(unittest.TestCase):
    def test_explicit_source_defaults(self) -> None:
        config = _config()

        self.assertEqual(config.long_upper_length, 20)
        self.assertEqual(config.long_lower_length, 10)
        self.assertEqual(config.short_upper_length, 10)
        self.assertEqual(config.short_lower_length, 20)
        self.assertTrue(config.can_enter_long)
        self.assertFalse(config.can_enter_short)
        self.assertFalse(config.use_atr_stop)
        self.assertEqual(config.atr_period, 20)
        self.assertEqual(config.atr_multiplier, 2.0)

    def test_channels_use_highs_and_lows_including_current_bar(self) -> None:
        strategy = DonchianChannelTrendTrackingStrategy(
            _config(
                long_upper_length=3,
                long_lower_length=2,
                short_upper_length=2,
                short_lower_length=3,
                atr_period=2,
            ),
        )
        self.assertIsNone(strategy._update_indicators(_Bar(10.0, 5.0, 8.0)))
        self.assertIsNone(strategy._update_indicators(_Bar(12.0, 6.0, 9.0)))

        channels = strategy._update_indicators(_Bar(11.0, 4.0, 10.0))

        self.assertEqual(channels, (12.0, 4.0, 12.0, 4.0))

    def test_atr_uses_wilder_seed_and_smoothing(self) -> None:
        strategy = DonchianChannelTrendTrackingStrategy(
            _config(
                long_upper_length=2,
                long_lower_length=2,
                short_upper_length=2,
                short_lower_length=2,
                atr_period=2,
            ),
        )
        strategy._update_indicators(_Bar(11.0, 9.0, 10.0))
        strategy._update_indicators(_Bar(13.0, 9.0, 12.0))
        self.assertEqual(strategy._atr_value, 3.0)

        strategy._update_indicators(_Bar(14.0, 12.0, 13.0))

        self.assertEqual(strategy._atr_value, 2.5)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DonchianChannelTrendTrackingStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 1)

    def test_reset_clears_all_indicator_state(self) -> None:
        strategy = DonchianChannelTrendTrackingStrategy(_config())
        strategy._update_indicators(_Bar(11.0, 9.0, 10.0))

        strategy.on_reset()

        self.assertEqual(list(strategy._highs), [])
        self.assertEqual(list(strategy._lows), [])
        self.assertIsNone(strategy._previous_close)
        self.assertIsNone(strategy._atr_value)
        self.assertEqual(strategy._atr_seed, [])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.donchian_channel_trend_tracking_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DonchianChannelTrendTrackingStrategy
V3_CONFIG = strategy_module.DonchianChannelTrendTrackingStrategyConfig
SIZING = V3_CLASS._quantity
SLUG = "donchian-channel-trend-tracking-strategy"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.05}, {"can_enter_short": True, "max_total_exposure_fraction": 0.03}, {"leverage": 0.5}, {"order_fraction": 1.5, "max_total_exposure_fraction": 1.5}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderSide

V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
V3_CHANNELS = (110.0, 95.0, 105.0, 90.0)


class _Order:
    def __init__(self, side, reduce_only=False, trigger=110.0):
        self.side = side
        self.is_reduce_only = reduce_only
        self.is_pending_cancel = False
        self.trigger_price = trigger


def _bar_stub(*, long=False, short=False, orders=(), inflight=False, can_short=False,
              exit_level=None):
    calls = []
    state = {"long": long, "short": short, "orders": list(orders), "inflight": inflight}
    cfg = {**_preset()["strategy"], "instrument_id": V3_INSTRUMENT, "bar_type": V3_BAR,
           "can_enter_short": can_short}
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(make_price=lambda p: p, make_qty=lambda q: q),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(
            orders_open=lambda **kw: state["orders"],
            orders_inflight=lambda **kw: [1] if state["inflight"] else [],
            positions_open=lambda **kw: [SimpleNamespace(quantity=2.5)] if state["long"] or state["short"] else [],
        ),
        _atr_value=None, _exit_level=exit_level, _exit_pending=False,
        _update_indicators=lambda bar: V3_CHANNELS,
        _quantity=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(stop_market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"], order["quantity"],
                                                 order["trigger_price"], order["reduce_only"])),
        modify_order=lambda order, trigger_price: calls.append(("modify", order.side, trigger_price)),
        cancel_order=lambda order: calls.append(("cancel_order", order.side)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_open_orders", "_working_entries", "_submit_entry_stop", "_move_entry_stop",
                 "_submit_exit_stop", "_position_quantity", "_has_pending", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high=100.0, low=100.0, open_=100.0):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           open=SimpleNamespace(as_double=lambda: open_))


def test_v3_flat_submits_sized_entry_stop_once_then_moves_it_in_place():
    stub, calls, state = _bar_stub()
    V3_CLASS.on_bar(stub, _market_bar())
    assert calls == [("size", 110.0), ("submit", OrderSide.BUY, 1.0, 110.0, False)]
    stub, calls, state = _bar_stub(orders=[_Order(OrderSide.BUY, trigger=112.0)])
    V3_CLASS.on_bar(stub, _market_bar())
    assert calls == [("modify", OrderSide.BUY, 110.0)]  # no second sizing, no duplicate


def test_v3_both_sides_size_each_leg_and_cancel_leftover_exit():
    stub, calls, _ = _bar_stub(can_short=True,
                               orders=[_Order(OrderSide.SELL, reduce_only=True, trigger=95.0)])
    V3_CLASS.on_bar(stub, _market_bar())
    assert calls == [("cancel_order", OrderSide.SELL), ("size", 110.0),
                     ("submit", OrderSide.BUY, 1.0, 110.0, False), ("size", 90.0),
                     ("submit", OrderSide.SELL, 1.0, 90.0, False)]


def test_v3_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, reserved=leg) is not None  # second of two legs
    _event(capsys)
    assert _size(stub, reserved=2 * leg) is None  # a third leg breaches the envelope
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_in_position_rests_reduce_only_exit_for_actual_quantity():
    stub, calls, _ = _bar_stub(long=True, orders=[_Order(OrderSide.BUY)])
    V3_CLASS.on_bar(stub, _market_bar())
    assert calls == [("cancel", V3_INSTRUMENT), ("submit", OrderSide.SELL, 2.5, 95.0, True)]
    assert stub._exit_level == 95.0


def test_v3_breached_exit_level_latches_reduce_only_close():
    stub, calls, state = _bar_stub(long=True, exit_level=96.0)
    V3_CLASS.on_bar(stub, _market_bar(low=95.5))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"] = False
    state["orders"] = [_Order(OrderSide.SELL, reduce_only=True)]
    V3_CLASS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] in ("size", "submit")]
    state["orders"] = []
    V3_CLASS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY, 1.0, 110.0, False)


def test_v3_no_entry_change_while_orders_inflight():
    stub, calls, _ = _bar_stub(inflight=True)
    V3_CLASS.on_bar(stub, _market_bar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
