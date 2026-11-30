from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.magic_channel_price_action.strategy import MagicChannelPriceAction
from strategies.magic_channel_price_action.strategy import MagicChannelPriceActionConfig
from strategies.magic_channel_price_action.strategy import channel_midpoint
from strategies.magic_channel_price_action.strategy import magic_channel_signal
from strategies.magic_channel_price_action.strategy import protective_prices


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class MagicChannelSignalTests(unittest.TestCase):
    def test_channel_midpoint_uses_trailing_highest_and_lowest_values(self) -> None:
        self.assertEqual(channel_midpoint([5.0, 7.0, 6.0], [2.0, 3.0, 4.0], 2), 5.0)

    def test_long_signal_requires_bullish_displaced_channel_and_crossover(self) -> None:
        self.assertEqual(
            magic_channel_signal(
                close=105.0,
                previous_close=99.0,
                base_line=100.0,
                previous_base_line=100.0,
                displaced_lead_1=103.0,
                displaced_lead_2=101.0,
            ),
            "LONG",
        )
        self.assertIsNone(
            magic_channel_signal(
                close=105.0,
                previous_close=101.0,
                base_line=100.0,
                previous_base_line=100.0,
                displaced_lead_1=103.0,
                displaced_lead_2=101.0,
            )
        )

    def test_short_signal_requires_bearish_displaced_channel_and_crossunder(self) -> None:
        self.assertEqual(
            magic_channel_signal(
                close=95.0,
                previous_close=101.0,
                base_line=100.0,
                previous_base_line=100.0,
                displaced_lead_1=97.0,
                displaced_lead_2=99.0,
            ),
            "SHORT",
        )

    def test_protective_prices_support_both_position_directions(self) -> None:
        self.assertEqual(
            protective_prices(
                close=100.0,
                is_long=True,
                stop_loss_percent=0.1,
                take_profit_percent=0.2,
            ),
            (99.9, 100.2),
        )
        self.assertEqual(
            protective_prices(
                close=100.0,
                is_long=False,
                stop_loss_percent=0.1,
                take_profit_percent=0.2,
            ),
            (100.1, 99.8),
        )


class MagicChannelPackageTests(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MagicChannelPriceActionConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            conversion_period=5,
            base_period=51,
            lagging_span_period=68,
            displacement=21,
            stop_loss_percent=0.1,
            take_profit_percent=0.1,
        )
        self.assertEqual(config.conversion_period, 5)
        self.assertEqual(config.base_period, 51)
        self.assertEqual(config.lagging_span_period, 68)
        self.assertEqual(config.displacement, 21)
        self.assertEqual(config.stop_loss_percent, 0.1)
        self.assertEqual(config.take_profit_percent, 0.1)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = MagicChannelPriceActionConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))
        self.assertGreaterEqual(config.warmup_days * 12, config.lagging_span_period + config.displacement)

    def test_local_discovery_resolves_the_concrete_types(self) -> None:
        descriptor = resolve_strategy("magic_channel_price_action")
        self.assertIs(descriptor.strategy_cls, MagicChannelPriceAction)
        self.assertIs(descriptor.config_cls, MagicChannelPriceActionConfig)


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

from strategies.magic_channel_price_action import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MagicChannelPriceAction
SLUG = "magic-channel-price-action"
V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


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
    return strategy_module.MagicChannelPriceActionConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
    {'stop_loss_percent': 0.001},
    {'leverage': 0.5},
    {'displacement': 31},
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
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction == pytest.approx(61.133 / 10000.0, abs=1e-7)
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction >= 5.0
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




STOP_PCT = 5.0
LONG_CH = ((99.0, 98.0, 90.0), 98.0, 99.0)      # crossover above base, bullish displaced spans
SHORT_CH = ((101.0, 102.0, 110.0), 102.0, 101.0)  # crossunder below base, bearish displaced spans
NO_CH = ((99.0, 98.0, 90.0), 100.0, 99.0)         # no cross


def _bar_stub(*, long=False, short=False, pending=False, channel=NO_CH,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, quantity=0.37)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    spans, prev_close, prev_base = channel
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, stop_loss_pct=STOP_PCT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        _previous_close=prev_close, _previous_base_line=prev_base,
        _update_channel=lambda bar: spans,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_with_protection=lambda side, price: calls.append(("enter", side, price)),
        _refresh_protective_orders=lambda close, is_long: calls.append(("refresh", is_long)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_open_or_defer", "_remember_cross_state"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close), volume=value(1.0), ts_event=0)


def test_flat_long_signal_cancels_and_enters_bracket():
    stub, calls, _ = _bar_stub(channel=LONG_CH)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("enter", OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, channel=LONG_CH)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, channel=SHORT_CH)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, channel=SHORT_CH)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_loss_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _bar_stub(long=True, channel=SHORT_CH, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 95.5))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry_boundary():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(104.99, 99.0, 100.0))
    assert calls == [("refresh", False)]
    CLS.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls[1:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(201.0, 190.01, 195.0))
    assert calls == [("refresh", True)]
    CLS.on_bar(stub, _market_bar(201.0, 190.0, 195.0))
    assert calls[1:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, channel=LONG_CH)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    stub._previous_close, stub._previous_base_line = 98.0, 99.0
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_refreshes_instead_of_adding():
    stub, calls, _ = _bar_stub(long=True, channel=LONG_CH)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("refresh", True)]


def test_protective_refresh_uses_actual_position_quantity():
    submitted = []
    factory = SimpleNamespace(
        stop_market=lambda inst, side, qty, price, reduce_only: ("stop", side, qty, reduce_only),
        limit=lambda inst, side, qty, price, post_only, reduce_only: ("limit", side, qty, reduce_only),
    )
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_percent=0.1,
                                         take_profit_percent=0.1),
        instrument=SimpleNamespace(id=V3_INSTRUMENT, make_price=lambda p: p),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(quantity=0.37)]),
        order_factory=factory, cancel_all_orders=lambda i: submitted.append("cancel"),
        submit_order=submitted.append,
    )
    stub._protective_prices = MethodType(CLS._protective_prices, stub)
    CLS._refresh_protective_orders(stub, 100.0, is_long=True)
    assert submitted == ["cancel", ("stop", OrderSide.SELL, 0.37, True), ("limit", OrderSide.SELL, 0.37, True)]


if __name__ == "__main__":
    unittest.main()
