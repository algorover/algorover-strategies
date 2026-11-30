import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.donchian_channel_trend_following.strategy import DonchianChannelTrendFollowing
from strategies.donchian_channel_trend_following.strategy import DonchianChannelTrendFollowingConfig


class _Price:
    def __init__(self, value: float) -> None:
        self._value = value

    def as_double(self) -> float:
        return self._value


class _Bar:
    def __init__(self, close: float, high: float | None = None, low: float | None = None) -> None:
        self.close = _Price(close)
        self.high = _Price(close if high is None else high)
        self.low = _Price(close if low is None else low)


def _strategy(**overrides) -> DonchianChannelTrendFollowing:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        "big_period": 3,
        "small_period": 2,
        "atr_period": 2,
    }
    values.update(overrides)
    return DonchianChannelTrendFollowing(DonchianChannelTrendFollowingConfig(**values))


class DonchianChannelTrendFollowingTest(unittest.TestCase):
    def test_default_config_matches_fmz_inputs(self) -> None:
        config = DonchianChannelTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.big_period, 20)
        self.assertEqual(config.small_period, 10)
        self.assertEqual(config.risk_percent, 0.5)
        self.assertEqual(config.atr_multiplier, 2.0)
        self.assertEqual(config.atr_period, 20)
        self.assertTrue(config.permit_long)
        self.assertTrue(config.permit_short)
        self.assertTrue(config.close_in_end)
        self.assertTrue(config.permit_stop)

    def test_channels_include_current_close_and_use_equality(self) -> None:
        strategy = _strategy()
        strategy._consume_bar(_Bar(10.0, 11.0, 9.0))
        strategy._consume_bar(_Bar(9.0, 10.0, 8.0))
        _, big_high, big_low, small_high, small_low = strategy._consume_bar(
            _Bar(10.0, 12.0, 9.0),
        )

        self.assertEqual((big_high, big_low), (10.0, 9.0))
        self.assertEqual((small_high, small_low), (10.0, 9.0))

    def test_atr_return_is_previous_bar_value(self) -> None:
        strategy = _strategy()
        first = strategy._consume_bar(_Bar(10.0, 11.0, 9.0))
        second = strategy._consume_bar(_Bar(12.0, 13.0, 9.0))
        third = strategy._consume_bar(_Bar(13.0, 14.0, 12.0))

        self.assertIsNone(first[0])
        self.assertIsNone(second[0])
        self.assertEqual(third[0], 3.0)
        self.assertEqual(strategy._atr_value, 2.5)

    def test_break_even_requires_profit_strictly_above_risk(self) -> None:
        strategy = _strategy()
        strategy._entry_price = 100.0
        strategy._entry_quantity = _Price(2.0)
        strategy._risk_usd = 10.0
        strategy._active_stop = 96.0

        strategy._move_stop_to_break_even(105.0, is_long=True)
        self.assertEqual(strategy._active_stop, 96.0)
        strategy._move_stop_to_break_even(105.01, is_long=True)
        self.assertEqual(strategy._active_stop, 100.0)

    def test_reset_clears_indicator_and_position_state(self) -> None:
        strategy = _strategy()
        strategy._consume_bar(_Bar(10.0, 11.0, 9.0))
        strategy._entry_price = 10.0
        strategy._active_stop = 8.0

        strategy.on_reset()

        self.assertEqual(list(strategy._closes), [])
        self.assertIsNone(strategy._previous_close)
        self.assertIsNone(strategy._atr_value)
        self.assertIsNone(strategy._entry_price)
        self.assertIsNone(strategy._active_stop)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.donchian_channel_trend_following import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DonchianChannelTrendFollowing
V3_CONFIG = strategy_module.DonchianChannelTrendFollowingConfig
SIZING = V3_CLASS._quantity
SLUG = "donchian-channel-trend-following"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.5}, {"leverage": 0.5}, {"order_fraction": 1.5, "max_total_exposure_fraction": 1.5}])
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

V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, channels=(1.0, 110.0, 90.0, 105.0, 95.0),
              active_stop="far", avg_px_open=100.0, atr_value=1.0, record=True):
    calls = []
    if active_stop == "far":
        active_stop = (1.0 if long else 1000.0) if (long or short) else None
    state = {"long": long, "short": short, "pending": pending}
    position = SimpleNamespace(avg_px_open=avg_px_open, quantity=SimpleNamespace(as_double=lambda: 1.0))
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01),
                                           multiplier=1.0),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": V3_INSTRUMENT,
                                  "bar_type": V3_BAR}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [position]
                              if record and (state["long"] or state["short"]) else []),
        _exit_pending=False, _deferred_entry=None, _active_stop=active_stop,
        _entry_price=(avg_px_open if active_stop is not None else None),
        _entry_quantity=None, _risk_usd=None, _atr_value=atr_value,
        _consume_bar=lambda bar: channels,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, atr: calls.append(("enter", side, price, atr)),
    )
    for name in ("_latch_exit", "_exit_position", "_clear_position_state", "_reverse",
                 "_move_stop_to_break_even", "_restore_stop"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(close, high=None, low=None):
    high = close if high is None else high
    low = close if low is None else low
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_v3_stop_exit_cancels_closes_reduce_only_and_latches():
    stub, calls, state = _bar_stub(long=True, active_stop=98.0)
    V3_CLASS.on_bar(stub, _market_bar(100.0, low=97.5))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    V3_CLASS.on_bar(stub, _market_bar(110.0))  # breakout while still open: keep closing
    assert calls[-1] == ("close", V3_INSTRUMENT, True)
    state["long"] = False
    state["pending"] = True
    V3_CLASS.on_bar(stub, _market_bar(110.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3_CLASS.on_bar(stub, _market_bar(110.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 110.0, 1.0)


def test_v3_small_channel_exit_is_latched_reduce_only():
    stub, calls, _ = _bar_stub(short=True)
    V3_CLASS.on_bar(stub, _market_bar(105.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _bar_stub(long=True)
    V3_CLASS.on_bar(stub, _market_bar(90.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 90.0, 1.0)
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub, calls, state = _bar_stub(long=True)
    V3_CLASS.on_bar(stub, _market_bar(90.0))
    state["long"] = False
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 90.0, 1.0)


def test_v3_restart_rebuilds_atr_stop_from_avg_px_open_then_stop_triggers():
    stub, calls, _ = _bar_stub(long=True, active_stop=None, avg_px_open=100.0, atr_value=1.0)
    V3_CLASS.on_bar(stub, _market_bar(100.0, low=99.0))
    offset = _preset()["strategy"]["atr_multiplier"] * 1.0
    assert calls == []
    assert stub._active_stop == pytest.approx(100.0 - offset)
    assert stub._entry_price == 100.0
    V3_CLASS.on_bar(stub, _market_bar(100.0, low=100.0 - offset))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


@pytest.mark.parametrize("missing", ["record", "atr"])
def test_v3_restart_without_record_or_atr_latch_closes_without_entry(missing):
    stub, calls, _ = _bar_stub(short=True, active_stop=None, record=missing != "record",
                               atr_value=None if missing == "atr" else 1.0)
    V3_CLASS.on_bar(stub, _market_bar(110.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_risk_multiplier_is_bounded_and_passed_to_shared_sizing():
    share = V3_CLASS.risk_size_multiplier(price=100.0, atr_value=1.0, risk_percent=0.5,
                                          atr_multiplier=2.0, order_fraction=1.0)
    assert share == pytest.approx(0.25)
    assert V3_CLASS.risk_size_multiplier(price=100.0, atr_value=0.01, risk_percent=0.5,
                                         atr_multiplier=2.0, order_fraction=1.0) == 1.0
    seen = []
    stub = SimpleNamespace(
        config=SimpleNamespace(**_preset()["strategy"]), risk_size_multiplier=V3_CLASS.risk_size_multiplier,
        _quantity=lambda price, multiplier: seen.append((price, multiplier)),
    )
    V3_CLASS._enter(stub, OrderSide.BUY, 100.0, 1.0)
    assert seen == [(100.0, pytest.approx(0.25 / stub.config.order_fraction))]


if __name__ == "__main__":
    unittest.main()
