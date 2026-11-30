from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ema_cloud_crossover.strategy import DualEmaCloudCrossoverConfig
from strategies.dual_ema_cloud_crossover.strategy import MovingAverageState
from strategies.dual_ema_cloud_crossover.strategy import crossed_above
from strategies.dual_ema_cloud_crossover.strategy import crossed_below


class DualEmaCloudCrossoverTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = DualEmaCloudCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ma_type="EMA",
            source="hl2",
            cloud_1_short=8,
            cloud_1_long=9,
            cloud_2_short=5,
            cloud_2_long=13,
            cloud_3_short=34,
            cloud_3_long=50,
            cloud_4_short=72,
            cloud_4_long=89,
            cloud_5_short=180,
            cloud_5_long=200,
            trade_short_period=20,
            trade_long_period=50,
            warmup_days=200,
        )

        self.assertEqual(config.ma_type, "EMA")
        self.assertEqual(config.source, "hl2")
        self.assertEqual(config.cloud_5_long, 200)
        self.assertEqual(config.trade_short_period, 20)
        self.assertEqual(config.trade_long_period, 50)

    def test_cross_helpers_preserve_pine_boundary_semantics(self) -> None:
        self.assertTrue(crossed_above(10.0, 10.0, 11.0, 10.0))
        self.assertFalse(crossed_above(11.0, 10.0, 12.0, 10.0))
        self.assertTrue(crossed_below(10.0, 10.0, 9.0, 10.0))
        self.assertFalse(crossed_below(9.0, 10.0, 8.0, 10.0))

    def test_moving_average_state_matches_sma_and_ema_updates(self) -> None:
        sma = MovingAverageState(3, "SMA")
        ema = MovingAverageState(3, "EMA")
        for value in (1.0, 2.0, 3.0):
            sma.update(value)
            ema.update(value)

        self.assertTrue(sma.initialized)
        self.assertAlmostEqual(sma.value, 2.0)
        self.assertTrue(ema.initialized)
        self.assertAlmostEqual(ema.value, 2.25)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = DualEmaCloudCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            ma_type=strategy["ma_type"],
            source=strategy["source"],
            cloud_1_short=strategy["cloud_1_short"],
            cloud_1_long=strategy["cloud_1_long"],
            cloud_2_short=strategy["cloud_2_short"],
            cloud_2_long=strategy["cloud_2_long"],
            cloud_3_short=strategy["cloud_3_short"],
            cloud_3_long=strategy["cloud_3_long"],
            cloud_4_short=strategy["cloud_4_short"],
            cloud_4_long=strategy["cloud_4_long"],
            cloud_5_short=strategy["cloud_5_short"],
            cloud_5_long=strategy["cloud_5_long"],
            trade_short_period=strategy["trade_short_period"],
            trade_long_period=strategy["trade_long_period"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, max(config.cloud_5_long, config.trade_long_period))




# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.dual_ema_cloud_crossover import strategy as _module
from strategies.dual_ema_cloud_crossover.strategy import DualEmaCloudCrossover as _Strategy
from strategies.dual_ema_cloud_crossover.strategy import DualEmaCloudCrossoverConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dual-ema-cloud-crossover"


def _preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((_PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = _preset()["strategy"]["initial_capital"] * fraction / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.001}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"ma_type": "WMA"}])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.max_equivalent_leverage >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.leverage * cfg.order_fraction * cfg.initial_capital == _pytest.approx(1860.175, rel=1e-3)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


# Behaviour helpers: bar and on_bar stubs.

_BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(bar_type=_BAR_TYPE, high=_px(high), low=_px(low), close=_px(close),
               open=_px(close if open_ is None else open_), volume=_px(1.0), ts_event=0)


def _order_stub(*, long=False, short=False, pending=False, avg_px_open=100.0,
                open_positions=None, **attrs):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=_NS(multiplier=1.0, price_increment=_px(0.01)),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": _BAR_TYPE}),
        signal_bar_type=_BAR_TYPE,
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short,
                      is_flat=lambda i: not (long or short),
                      net_position=lambda i: 1 if long else (-1 if short else 0)),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    for name in ("_stop_required", "_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


@_pytest.mark.skipif(not hasattr(_module, "_stop_breached"), reason="source stop kept")
def test_v3_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    pct = 10.0
    assert _module._stop_breached(100.0, 101.0, 90.0, pct, is_long=True)
    assert not _module._stop_breached(100.0, 101.0, 90.01, pct, is_long=True)
    assert _module._stop_breached(100.0, 110.0, 99.0, pct, is_long=False)
    assert not _module._stop_breached(100.0, 109.99, 99.0, pct, is_long=False)
    assert _module._stop_breached(None, 101.0, 99.0, pct, is_long=True)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _order_stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def _cloud_stub(signal, **kw):
    """signal: 'buy', 'sell' or None; drives the SMA pair through _update_averages."""
    prev = {"buy": (9.0, 10.0), "sell": (11.0, 10.0), None: (11.0, 10.0)}[signal]
    cur = {"buy": (11.0, 10.0), "sell": (9.0, 10.0), None: (12.0, 10.0)}[signal]
    stub, calls, state = _order_stub(**kw)
    stub.previous_trade_values = prev
    stub.trade_short = _NS(initialized=True, value=cur[0])
    stub.trade_long = _NS(initialized=True, value=cur[1])
    stub._update_averages = lambda bar: None
    stub._close_long_position = _MethodType(_Strategy._close_long_position, stub)
    return stub, calls, state


def test_v3_buy_cross_enters_through_sizing_when_flat():
    stub, calls, _ = _cloud_stub("buy")
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _Side.BUY, 100.0)]


def test_v3_stop_loss_cancels_and_closes_reduce_only_without_entry():
    stub, calls, _ = _cloud_stub("buy", long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 89.99, 95.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_long_without_strategy_position_record_is_closed():
    stub, calls, _ = _cloud_stub(None, long=True, open_positions=[])
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", _INSTRUMENT, True) in calls


def test_v3_latched_exit_blocks_entry_until_flat():
    stub, calls, state = _cloud_stub("buy", pending=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"] and stub._exit_pending is True
    state["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
