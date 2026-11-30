import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.donchian_channel_trend_riding_strategy import (
    DonchianChannelTrendRidingStrategy,
    DonchianChannelTrendRidingStrategyConfig,
)


def _bar(close: float, high: float, low: float, index: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    timestamp = index * 3_600_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DonchianChannelTrendRidingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            channel_length=20,
            ema_period=200,
            long_entry_rule="higher_high",
            short_entry_rule="lower_low",
            warmup_days=9,
        )
        strategy = DonchianChannelTrendRidingStrategy(config)
        self.assertEqual(strategy.config.channel_length, 20)
        self.assertEqual(strategy.config.ema_period, 200)
        self.assertEqual(strategy.config.long_entry_rule, "higher_high")
        self.assertEqual(strategy.config.short_entry_rule, "lower_low")

    def test_signal_levels_follow_channel_and_ema_direction(self):
        config = DonchianChannelTrendRidingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            channel_length=3,
            ema_period=3,
            long_entry_rule="higher_high",
            short_entry_rule="lower_low",
        )
        strategy = DonchianChannelTrendRidingStrategy(config)
        states = [
            strategy._advance(_bar(10.0, 11.0, 9.0, 1)),
            strategy._advance(_bar(11.0, 12.0, 10.0, 2)),
            strategy._advance(_bar(12.0, 13.0, 11.0, 3)),
            strategy._advance(_bar(14.0, 15.0, 13.0, 4)),
        ]
        state = states[-1]
        self.assertIsNotNone(state)
        assert state is not None
        self.assertEqual(state.upper, 15.0)
        self.assertEqual(state.lower, 10.0)
        self.assertGreater(state.close, state.ema)
        strategy._refresh_orders(state)
        self.assertEqual(strategy._long_entry_stop, 15.0)
        self.assertIsNone(strategy._short_entry_stop)

    def test_basis_rules_use_channel_midpoint(self):
        config = DonchianChannelTrendRidingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            channel_length=2,
            ema_period=2,
            long_entry_rule="basis",
            short_entry_rule="basis",
        )
        strategy = DonchianChannelTrendRidingStrategy(config)
        strategy._advance(_bar(10.0, 12.0, 8.0, 1))
        strategy._advance(_bar(10.0, 14.0, 6.0, 2))
        state = strategy._advance(_bar(12.0, 16.0, 10.0, 3))
        self.assertIsNotNone(state)
        assert state is not None
        strategy._refresh_orders(state)
        self.assertEqual(strategy._long_entry_stop, state.basis)

    def test_position_exit_levels_follow_opposite_channel(self):
        config = DonchianChannelTrendRidingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            channel_length=2,
            ema_period=2,
        )
        strategy = DonchianChannelTrendRidingStrategy(config)
        strategy._advance(_bar(10.0, 12.0, 8.0, 1))
        strategy._advance(_bar(11.0, 13.0, 9.0, 2))
        state = strategy._advance(_bar(12.0, 14.0, 10.0, 3))
        self.assertIsNotNone(state)
        assert state is not None

        strategy._position = 1
        strategy._refresh_orders(state)
        self.assertEqual(strategy._long_exit_stop, state.lower)
        self.assertIsNone(strategy._short_exit_stop)

        strategy._position = -1
        strategy._refresh_orders(state)
        self.assertEqual(strategy._short_exit_stop, state.upper)
        self.assertIsNone(strategy._long_exit_stop)

    def test_recommended_preset_is_loadable_and_consistent(self):
        package = Path(__file__).resolve().parents[1]
        preset = json.loads((package / "configs" / "default.json").read_text())
        strategy_values = preset["strategy"]
        config = DonchianChannelTrendRidingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            channel_length=strategy_values["channel_length"],
            ema_period=strategy_values["ema_period"],
            long_entry_rule=strategy_values["long_entry_rule"],
            short_entry_rule=strategy_values["short_entry_rule"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(
            int(config.warmup_days) * 24,
            int(config.ema_period),
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.donchian_channel_trend_riding_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DonchianChannelTrendRidingStrategy
V3_CONFIG = strategy_module.DonchianChannelTrendRidingStrategyConfig
SIZING = V3_CLASS._quantity
SLUG = "donchian-channel-trend-riding-strategy"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.9}, {"leverage": 0.5}, {"order_fraction": 1.5, "max_total_exposure_fraction": 1.5}, {"long_entry_rule": "bogus"}])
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

V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, actual=0, tracked=0, pending=False):
    calls = []
    state = {"actual": actual, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["actual"] > 0,
                                  is_net_short=lambda i: state["actual"] < 0),
        cache=SimpleNamespace(),
        _position=tracked, _exit_pending=False, _deferred_entry=None,
        _long_entry_stop=None, _short_entry_stop=None,
        _long_exit_stop=None, _short_exit_stop=None,
        _advance=lambda bar: None,
        _has_pending=lambda: state["pending"],
        _quantity=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: ("market", kw["order_side"], kw["quantity"])),
        submit_order=lambda order: calls.append(("submit",) + order[1:]),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_process_prior_stops", "_enter", "_flatten", "_latch_exit", "_in_position"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           open=SimpleNamespace(as_double=lambda: open_),
                           close=SimpleNamespace(as_double=lambda: close))


def test_v3_channel_exit_latches_and_blocks_same_bar_entry():
    stub, calls, state = _bar_stub(actual=1, tracked=1)
    stub._long_exit_stop = 95.0
    stub._short_entry_stop = 94.0
    V3_CLASS.on_bar(stub, _market_bar(100.0, 93.0, 94.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._position == 0
    assert stub._short_entry_stop == 94.0  # armed level kept for later bars
    V3_CLASS.on_bar(stub, _market_bar(100.0, 93.0, 94.0))
    assert calls[-1] == ("close", V3_INSTRUMENT, True)
    state["actual"] = 0
    V3_CLASS.on_bar(stub, _market_bar(100.0, 93.0, 94.0))
    assert stub._exit_pending is False
    assert calls[-2:] == [("size", 94.0), ("submit", OrderSide.SELL, 1.0)]


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _bar_stub(actual=-1, tracked=-1)
    stub._long_entry_stop = 105.0
    V3_CLASS.on_bar(stub, _market_bar(106.0, 100.0, 105.5))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 105.5)
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "submit"]  # still exposed
    stub, calls, state = _bar_stub(actual=-1, tracked=-1)
    stub._long_entry_stop = 105.0
    V3_CLASS.on_bar(stub, _market_bar(106.0, 100.0, 105.5))
    state["actual"] = 0
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("submit", OrderSide.BUY, 1.0) and stub._position == 1


def test_v3_untracked_position_is_closed_reduce_only():
    stub, calls, _ = _bar_stub(actual=1, tracked=0)
    stub._long_entry_stop = 90.0
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_no_entry_while_order_pending():
    stub, calls, _ = _bar_stub(pending=True)
    stub._long_entry_stop = 90.0
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
