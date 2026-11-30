import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.donchian_channel_breakout_strategy import (
    DonchianChannelBreakoutStrategy,
    DonchianChannelBreakoutStrategyConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _config(**overrides) -> DonchianChannelBreakoutStrategyConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 100000.0,
        "order_fraction": 0.2,
        "max_total_exposure_fraction": 0.24,
    }
    values.update(overrides)
    return DonchianChannelBreakoutStrategyConfig(**values)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = _config(
            buy_period_enter=10,
            buy_period_exit=10,
            buy_exit_at_middle=True,
            take_profit_buy_pct=2.5,
            allow_long=True,
            sell_period_enter=20,
            sell_period_exit=20,
            sell_exit_at_middle=True,
            take_profit_sell_pct=2.5,
            allow_short=True,
        )
        strategy = DonchianChannelBreakoutStrategy(config)
        self.assertEqual(strategy.config.buy_period_enter, 10)
        self.assertEqual(strategy.config.sell_period_enter, 20)
        self.assertEqual(strategy.config.take_profit_buy_pct, 2.5)

    def test_channel_levels_use_independent_periods_and_midpoints(self):
        levels = DonchianChannelBreakoutStrategy.channel_levels(
            [8.0, 12.0, 10.0, 14.0],
            [4.0, 6.0, 5.0, 9.0],
            buy_period_enter=2,
            buy_period_exit=3,
            buy_exit_at_middle=True,
            sell_period_enter=3,
            sell_period_exit=4,
            sell_exit_at_middle=True,
        )
        self.assertEqual(levels, (14.0, 9.5, 5.0, 9.0))

    def test_channel_outer_bands_are_used_when_middle_is_disabled(self):
        levels = DonchianChannelBreakoutStrategy.channel_levels(
            [8.0, 12.0],
            [4.0, 6.0],
            buy_period_enter=2,
            buy_period_exit=2,
            buy_exit_at_middle=False,
            sell_period_enter=2,
            sell_period_exit=2,
            sell_exit_at_middle=False,
        )
        self.assertEqual(levels, (12.0, 4.0, 4.0, 12.0))

    def test_flat_breakouts_preserve_long_and_short_direction(self):
        levels = (12.0, 7.0, 5.0, 10.0)
        long_action = DonchianChannelBreakoutStrategy.bar_action(
            high=12.0,
            low=8.0,
            position=0,
            average_price=None,
            levels=levels,
            take_profit_buy_pct=2.5,
            take_profit_sell_pct=2.5,
            allow_long=True,
            allow_short=True,
        )
        short_action = DonchianChannelBreakoutStrategy.bar_action(
            high=9.0,
            low=5.0,
            position=0,
            average_price=None,
            levels=levels,
            take_profit_buy_pct=2.5,
            take_profit_sell_pct=2.5,
            allow_long=True,
            allow_short=True,
        )
        self.assertEqual(long_action, 1)
        self.assertEqual(short_action, -1)

    def test_position_exits_on_channel_or_take_profit(self):
        levels = (12.0, 7.0, 5.0, 10.0)
        long_exit = DonchianChannelBreakoutStrategy.bar_action(
            high=102.5,
            low=8.0,
            position=1,
            average_price=100.0,
            levels=levels,
            take_profit_buy_pct=2.5,
            take_profit_sell_pct=2.5,
            allow_long=True,
            allow_short=True,
        )
        short_exit = DonchianChannelBreakoutStrategy.bar_action(
            high=9.0,
            low=97.5,
            position=-1,
            average_price=100.0,
            levels=levels,
            take_profit_buy_pct=2.5,
            take_profit_sell_pct=2.5,
            allow_long=True,
            allow_short=True,
        )
        self.assertEqual(long_exit, 2)
        self.assertEqual(short_exit, 2)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DonchianChannelBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            buy_period_enter=values["buy_period_enter"],
            buy_period_exit=values["buy_period_exit"],
            buy_exit_at_middle=values["buy_exit_at_middle"],
            take_profit_buy_pct=values["take_profit_buy_pct"],
            allow_long=values["allow_long"],
            sell_period_enter=values["sell_period_enter"],
            sell_period_exit=values["sell_period_exit"],
            sell_exit_at_middle=values["sell_exit_at_middle"],
            take_profit_sell_pct=values["take_profit_sell_pct"],
            allow_short=values["allow_short"],
            warmup_days=values["warmup_days"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        longest_window = max(
            config.buy_period_enter,
            config.buy_period_exit,
            config.sell_period_enter,
            config.sell_period_exit,
        )
        self.assertGreaterEqual(config.warmup_days * 12, longest_window)

    def test_marketplace_manifest_keeps_assigned_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "donchian-channel-breakout-strategy")
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.donchian_channel_breakout_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DonchianChannelBreakoutStrategy
V3_CONFIG = strategy_module.DonchianChannelBreakoutStrategyConfig
SIZING = V3_CLASS._quantity
SLUG = "donchian-channel-breakout-strategy"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.3}, {"leverage": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.2}])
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


V3_INSTRUMENT = "SOLUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
V3_LEVELS = (12.0, 7.0, 5.0, 10.0)


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    positions = lambda: [SimpleNamespace(avg_px_open=avg_px_open)] if state["long"] or state["short"] else []
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": V3_INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: positions()),
        _highs=[], _lows=[], _exit_pending=False,
        channel_levels=lambda *a, **k: V3_LEVELS,
        bar_action=V3_CLASS.bar_action,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda direction, price: calls.append(("enter", direction, price)),
    )
    for name in ("_process_bar", "_latch_exit", "_append_bar", "_average_price"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_v3_channel_exit_cancels_and_closes_reduce_only_and_latches():
    stub, calls, state = _bar_stub(long=True)
    V3_CLASS.on_bar(stub, _market_bar(11.0, 6.5, 6.8))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Still open next bar: keep closing, never enter even on a breakout.
    V3_CLASS.on_bar(stub, _market_bar(13.0, 11.0, 12.5))
    assert calls[-1] == ("close", V3_INSTRUMENT, True)
    assert not [c for c in calls if c[0] == "enter"]
    # Flat but an order still pending: latch holds.
    state["long"] = False
    state["pending"] = True
    V3_CLASS.on_bar(stub, _market_bar(13.0, 11.0, 12.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    # Flat with nothing pending: latch releases and the breakout may enter.
    state["pending"] = False
    V3_CLASS.on_bar(stub, _market_bar(13.0, 11.0, 12.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", 1, 12.5)


def test_v3_short_exit_uses_channel_and_never_reverses_on_same_bar():
    stub, calls, _ = _bar_stub(short=True)
    V3_CLASS.on_bar(stub, _market_bar(12.5, 9.5, 12.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_no_entry_while_position_open_or_order_pending():
    stub, calls, _ = _bar_stub(long=True)
    V3_CLASS.on_bar(stub, _market_bar(12.5, 9.0, 12.0))
    stub2, calls2, _ = _bar_stub(pending=True)
    V3_CLASS.on_bar(stub2, _market_bar(12.5, 9.0, 12.0))
    assert calls == [] and calls2 == []


if __name__ == "__main__":
    unittest.main()
