from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_percentage_channel_bollinger_range as package
from strategies.ema_percentage_channel_bollinger_range.strategy import EmaPercentageChannelBollingerRangeStrategy
from strategies.ema_percentage_channel_bollinger_range.strategy import EmaPercentageChannelBollingerRangeStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class EmaPercentageChannelBollingerRangeStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.ema_percentage_channel_bollinger_range")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.ema_percentage_channel_bollinger_range")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [EmaPercentageChannelBollingerRangeStrategyConfig])
        self.assertEqual(concrete_strategies, [EmaPercentageChannelBollingerRangeStrategy])

    def test_discovery_and_recommended_preset_contract(self) -> None:
        descriptor = resolve_strategy(
            "ema_percentage_channel_bollinger_range",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        instantiate_config_class(EmaPercentageChannelBollingerRangeStrategyConfig, payload["strategy"])

        self.assertIs(descriptor.strategy_cls, EmaPercentageChannelBollingerRangeStrategy)
        self.assertIs(descriptor.config_cls, EmaPercentageChannelBollingerRangeStrategyConfig)
        self.assertEqual(
            payload["strategy"]["instrument_id"],
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            payload["strategy"]["bar_type"],
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_entry_direction_preserves_bollinger_crosses_and_channel_filter(self) -> None:
        long_direction = EmaPercentageChannelBollingerRangeStrategy._entry_direction(
            previous_close=89.0,
            close=91.0,
            previous_lower=90.0,
            lower=90.0,
            previous_upper=110.0,
            upper=110.0,
            channel_lower=80.0,
            channel_upper=120.0,
        )
        short_direction = EmaPercentageChannelBollingerRangeStrategy._entry_direction(
            previous_close=111.0,
            close=109.0,
            previous_lower=90.0,
            lower=90.0,
            previous_upper=110.0,
            upper=110.0,
            channel_lower=80.0,
            channel_upper=120.0,
        )
        filtered_direction = EmaPercentageChannelBollingerRangeStrategy._entry_direction(
            previous_close=89.0,
            close=121.0,
            previous_lower=90.0,
            lower=90.0,
            previous_upper=110.0,
            upper=110.0,
            channel_lower=80.0,
            channel_upper=120.0,
        )

        self.assertEqual(long_direction, 1)
        self.assertEqual(short_direction, -1)
        self.assertEqual(filtered_direction, 0)

    def test_channel_exits_preserve_direction_and_strict_crosses(self) -> None:
        common = {
            "previous_channel_lower": 90.0,
            "channel_lower": 91.0,
            "previous_channel_upper": 110.0,
            "channel_upper": 111.0,
        }
        self.assertTrue(
            EmaPercentageChannelBollingerRangeStrategy._channel_exit(
                direction=1,
                previous_close=90.0,
                close=89.0,
                **common,
            )
        )
        self.assertTrue(
            EmaPercentageChannelBollingerRangeStrategy._channel_exit(
                direction=-1,
                previous_close=110.0,
                close=112.0,
                **common,
            )
        )
        self.assertFalse(
            EmaPercentageChannelBollingerRangeStrategy._channel_exit(
                direction=1,
                previous_close=90.0,
                close=91.0,
                **common,
            )
        )

    def test_true_range_and_prior_bar_risk_levels(self) -> None:
        self.assertEqual(
            EmaPercentageChannelBollingerRangeStrategy._true_range(
                high=105.0,
                low=98.0,
                previous_close=100.0,
            ),
            7.0,
        )
        self.assertEqual(
            EmaPercentageChannelBollingerRangeStrategy._risk_exit_reason(
                direction=1,
                high=120.0,
                low=94.0,
                stop_price=95.0,
                limit_price=115.0,
            ),
            "stop",
        )
        self.assertEqual(
            EmaPercentageChannelBollingerRangeStrategy._risk_exit_reason(
                direction=-1,
                high=108.0,
                low=89.0,
                stop_price=110.0,
                limit_price=90.0,
            ),
            "limit",
        )

    def test_marketplace_version_not_below_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        version = tuple(int(part) for part in marketplace["version"].split("."))
        self.assertGreaterEqual(version, (1, 2, 0))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_percentage_channel_bollinger_range import strategy as strategy_module
from strategies.ema_percentage_channel_bollinger_range.strategy import (
    EmaPercentageChannelBollingerRangeStrategy as _Strategy,
    EmaPercentageChannelBollingerRangeStrategyConfig as _Config,
)

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "ema-percentage-channel-bollinger-range"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = _BarType.from_str("V3TEST-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
    with _patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    # Both legs round down to 0.01 independently, so doubling can differ by up to 0.02.
    assert float(two) == pytest.approx(2 * float(one), abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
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


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00075065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


def _market_bar(high, low, close):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, entry=0, ready=True, avg_px_open=100.0,
              open_positions=None, risk_exit=None, channel_exit=False, direction=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    held = 1 if long else -1 if short else 0
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, stop_loss_pct=2.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        bollinger=_NS(lower=95.0, upper=105.0),
        _ema=100.0, _previous_close=100.0, _previous_lower=95.0, _previous_upper=105.0,
        _previous_channel_lower=99.0,
        _previous_channel_upper=101.0, _atr_rma=1.0,
        _position_direction=held if direction is None else direction,
        _stop_price=None, _limit_price=None,
        _exit_pending=False, _deferred_entry=None,
        _update_indicators=lambda **kw: None,
        _signals_ready=lambda: ready,
        _channel_bounds=lambda ema: (99.0, 101.0),
        _entry_direction=lambda **kw: entry,
        _risk_exit_reason=lambda **kw: risk_exit,
        _channel_exit=lambda **kw: channel_exit,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_open", "_clear_position_state",
                 "_refresh_dynamic_exits"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_percent_stop_from_average_entry_latches_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(100.5, 98.01, 99.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    _Strategy.on_bar(stub, _market_bar(100.5, 98.0, 99.0))
    assert calls[-2:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    stub2, calls2, _ = _bar_stub(short=True, avg_px_open=100.0, entry=1)
    _Strategy.on_bar(stub2, _market_bar(102.0, 99.0, 100.0))
    assert calls2 == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_without_local_state_is_protected():
    # Local direction/levels are empty after restart: side comes from the portfolio and the
    # stop is rebuilt from avg_px_open, even before indicators are warm.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0, direction=0, ready=False)
    _Strategy.on_bar(stub, _market_bar(200.0, 196.0, 197.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[], direction=0)
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls2 and stub2._exit_pending is True
    stub3, calls3, _ = _bar_stub(short=True, direction=0, risk_exit="stop")
    _Strategy.on_bar(stub3, _market_bar(100.1, 99.9, 100.0))
    assert calls3 == [("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, entry=1)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, entry=1)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (1, 100.0, 100.1, 99.9)
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (1, 100.0, 100.1, 99.9)
    state["positions"] = []
    stub._has_pending = lambda: True
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (1, 100.0, 100.1, 99.9)
    stub._has_pending = lambda: False
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 100.0) and stub._deferred_entry is None
    assert stub._position_direction == 1
    assert stub._stop_price == pytest.approx(98.9) and stub._limit_price == 105.0


def test_flat_entry_source_exits_and_pending_guard():
    stub, calls, _ = _bar_stub(entry=-1)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("enter", _Side.SELL, 100.0)]
    assert stub._stop_price == pytest.approx(101.1) and stub._limit_price == 95.0
    stub2, calls2, _ = _bar_stub(entry=1, pending=True)
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert calls2 == []
    stub3, calls3, _ = _bar_stub(long=True, channel_exit=True, entry=1)
    _Strategy.on_bar(stub3, _market_bar(100.1, 99.9, 100.0))
    assert calls3 == [("close", V3_INSTRUMENT, True)] and stub3._position_direction == 0
    stub4, calls4, _ = _bar_stub(long=True, entry=1)
    _Strategy.on_bar(stub4, _market_bar(100.1, 99.9, 100.0))
    assert calls4 == [] and stub4._stop_price == pytest.approx(98.9)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
