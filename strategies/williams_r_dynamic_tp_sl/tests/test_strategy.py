from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.williams_r_dynamic_tp_sl.strategy import WilliamsRDynamicTpSl
from strategies.williams_r_dynamic_tp_sl.strategy import WilliamsRDynamicTpSlConfig
from strategies.williams_r_dynamic_tp_sl.strategy import _WilliamsRState


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class WilliamsRDynamicTpSlTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "williams_r_dynamic_tp_sl", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, WilliamsRDynamicTpSl)
        self.assertIs(descriptor.config_cls, WilliamsRDynamicTpSlConfig)

    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = WilliamsRDynamicTpSlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.take_profit_ticks, 60)
        self.assertEqual(config.stop_loss_ticks, 60)
        self.assertEqual(config.williams_period, 21)
        self.assertEqual(config.ema_period, 13)
        self.assertFalse(config.use_specific_hours)
        self.assertEqual(config.trade_direction, "Both")
        self.assertTrue(config.enable_minutes_before_after)
        self.assertEqual(config.minutes_before, 10)
        self.assertEqual(config.minutes_after, 10)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(WilliamsRDynamicTpSlConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.williams_period, 0)
        self.assertGreater(config.take_profit_ticks, 0)
        self.assertGreater(config.stop_loss_ticks, 0)

    def test_williams_value_uses_rolling_highs_and_lows(self) -> None:
        state = _WilliamsRState(period=3, ema_period=2)

        self.assertIsNone(state.update(10.0, 4.0, 7.0))
        self.assertIsNone(state.update(12.0, 5.0, 8.0))
        self.assertEqual(state.update(11.0, 6.0, 10.0), -25.0)

    def test_crossings_preserve_source_direction(self) -> None:
        buy = WilliamsRDynamicTpSl._signal_side(
            previous=-81.0,
            current=-79.0,
            allow_long=True,
            allow_short=True,
            time_allowed=True,
        )
        sell = WilliamsRDynamicTpSl._signal_side(
            previous=-19.0,
            current=-21.0,
            allow_long=True,
            allow_short=True,
            time_allowed=True,
        )

        self.assertEqual(buy, OrderSide.BUY)
        self.assertEqual(sell, OrderSide.SELL)

    def test_signal_respects_direction_and_time_filters(self) -> None:
        disabled = WilliamsRDynamicTpSl._signal_side(
            previous=-81.0,
            current=-79.0,
            allow_long=False,
            allow_short=True,
            time_allowed=True,
        )
        outside_time = WilliamsRDynamicTpSl._signal_side(
            previous=-19.0,
            current=-21.0,
            allow_long=True,
            allow_short=True,
            time_allowed=False,
        )

        self.assertIsNone(disabled)
        self.assertIsNone(outside_time)

    def test_top_of_hour_window_matches_source_boundaries(self) -> None:
        allowed = {
            minute
            for minute in range(60)
            if WilliamsRDynamicTpSl._minute_allowed(
                minute,
                enabled=True,
                minutes_before=10,
                minutes_after=10,
            )
        }

        self.assertEqual(allowed, set(range(0, 11)) | set(range(50, 60)))

    def test_marketplace_version_not_below_assigned(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        version = tuple(int(part) for part in marketplace["version"].split("."))
        self.assertGreaterEqual(version, (1, 1, 0))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.williams_r_dynamic_tp_sl import strategy as _module
from strategies.williams_r_dynamic_tp_sl.strategy import WilliamsRDynamicTpSl as _Strategy
from strategies.williams_r_dynamic_tp_sl.strategy import WilliamsRDynamicTpSlConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "williams-r-dynamic-tp-sl"


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{'order_fraction': 0.001}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_ticks': 0}])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.0007513)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds

# --- V3 behaviour: close-then-open reversal, tick exits latch, restart guard --------

from types import MethodType as _MethodType

_INSTRUMENT = "SOLUSDT-PERP.BINANCE"
_BAR4H = _BarType.from_str("SOLUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR4H, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, side=None, avg_px_open=100.0,
              open_positions=None, entry_price=100.0):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=_NS(price_increment=_NS(as_double=lambda: 0.01)),
        config=_NS(instrument_id=_INSTRUMENT, bar_type=_BAR4H, take_profit_ticks=60,
                   stop_loss_ticks=40),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _entry_price=entry_price, _pending_entry_price=None, _was_position_open=long or short,
        _pending_reversal_side=None, _pending_reversal_price=None, _exit_pending=False,
        _update_signal=lambda bar: side,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda s, price: calls.append(("enter", s, price)),
    )
    for name in ("_sync_position_state", "_exit_triggered", "_recorded_entry", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, side=OrderSide.SELL)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("close", _INSTRUMENT, True)]
    state["positions"], state["long"] = [], False
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_v3_reversal_not_opened_while_exposed_pending_or_latched():
    for mutate in ("exposed", "pending", "latched"):
        stub, calls, state = _bar_stub(long=True, side=OrderSide.SELL)
        _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
        if mutate != "exposed":
            state["positions"] = []
        if mutate == "pending":
            state["pending"] = True
        if mutate == "latched":
            stub._exit_pending = True
        _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
        assert not [c for c in calls if c[0] == "enter"], mutate


def test_v3_tick_stop_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.5, 99.7))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._pending_reversal_side is None


def test_v3_restart_rebuilds_entry_from_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, entry_price=None, avg_px_open=150.0)
    stub._was_position_open = False
    _Strategy.on_bar(stub, _market_bar(150.2, 149.8, 150.0))
    assert calls == [] and stub._entry_price == 150.0
    _Strategy.on_bar(stub, _market_bar(150.5, 149.8, 150.3))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, entry_price=None, open_positions=[])
    stub._was_position_open = False
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, side=OrderSide.BUY, entry_price=None)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
