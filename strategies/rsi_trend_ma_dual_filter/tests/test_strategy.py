import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_trend_ma_dual_filter import (
    RsiTrendMaDualFilter,
    RsiTrendMaDualFilterConfig,
)
from strategies.rsi_trend_ma_dual_filter.strategy import _source_signal


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RsiTrendMaDualFilterConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(int(config.rsi_length), 14)
        self.assertEqual(float(config.oversold), 30.0)
        self.assertEqual(float(config.overbought), 70.0)
        self.assertEqual(int(config.ma_length), 200)
        self.assertTrue(config.use_trend_filter)
        self.assertEqual(float(config.order_fraction), 1.0)

    def test_rsi_crosses_keep_source_direction(self) -> None:
        self.assertEqual(
            _source_signal(
                previous_rsi=29.0,
                rsi=31.0,
                close=101.0,
                trend_ma=100.0,
                oversold=30.0,
                overbought=70.0,
                use_trend_filter=True,
            ),
            1,
        )
        self.assertEqual(
            _source_signal(
                previous_rsi=71.0,
                rsi=69.0,
                close=99.0,
                trend_ma=100.0,
                oversold=30.0,
                overbought=70.0,
                use_trend_filter=True,
            ),
            -1,
        )

    def test_trend_filter_blocks_wrong_side_and_can_be_disabled(self) -> None:
        values = {
            "previous_rsi": 29.0,
            "rsi": 31.0,
            "close": 99.0,
            "trend_ma": 100.0,
            "oversold": 30.0,
            "overbought": 70.0,
        }
        self.assertEqual(_source_signal(use_trend_filter=True, **values), 0)
        self.assertEqual(_source_signal(use_trend_filter=False, **values), 1)

    def test_threshold_touch_is_not_a_cross(self) -> None:
        self.assertEqual(
            _source_signal(
                previous_rsi=29.0,
                rsi=30.0,
                close=101.0,
                trend_ma=100.0,
                oversold=30.0,
                overbought=70.0,
                use_trend_filter=True,
            ),
            0,
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = RsiTrendMaDualFilterConfig(**strategy_values)
        self.assertLess(float(config.oversold), float(config.overbought))
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "rsi_trend_ma_dual_filter", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiTrendMaDualFilter)
        self.assertIs(descriptor.config_cls, RsiTrendMaDualFilterConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_trend_ma_dual_filter import strategy as strategy_module
from strategies.rsi_trend_ma_dual_filter.strategy import RsiTrendMaDualFilter, RsiTrendMaDualFilterConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-trend-ma-dual-filter"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiTrendMaDualFilter._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * 1.0 * base["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    return RsiTrendMaDualFilterConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiTrendMaDualFilter(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiTrendMaDualFilter(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.95)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    allowed = {"name", "path", "role", "value_source", "editable", "value_type", "unit",
               "constraints", "description"}
    for definition in definitions.values():
        assert set(definition) <= allowed
        assert definition["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, buy=False, sell=False,
              avg_px_open=100.0, open_positions=None, **extra):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, **{}),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda *a, **k: (1 if buy else -1 if sell else 0),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name, value in extra.items():
        setattr(stub, name, value)
    for name in ("_avg_entry", "_loss_exit_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(RsiTrendMaDualFilter, name), stub))
    return stub, calls, state


LOW_HIT = 100.0 * (100.0 - 5.0) / 100.0
HIGH_HIT = 100.0 * (100.0 + 5.0) / 100.0


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(101.0, LOW_HIT + 0.01, LOW_HIT + 0.5))
    assert calls == []
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(101.0, LOW_HIT, LOW_HIT + 0.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True)
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(HIGH_HIT - 0.01, 99.0, 100.0))
    assert calls == []
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(HIGH_HIT, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_state_rebuilds_stop_from_average_entry():
    # A fresh instance has no recorded stop; the loss exit is derived from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(201.0, 2 * LOW_HIT, 2 * LOW_HIT + 1.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, buy=True)
    stub._exit_pending = True
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, buy=True)
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    RsiTrendMaDualFilter.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    RsiTrendMaDualFilter.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    stub._has_pending = lambda: False
    RsiTrendMaDualFilter.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, buy=True)
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_flat_entry_blocked_while_order_pending():
    stub, calls, _ = _bar_stub(pending=True, sell=True)
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    stub._has_pending = lambda: False
    RsiTrendMaDualFilter.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
