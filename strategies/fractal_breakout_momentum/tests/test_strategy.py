import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.fractal_breakout_momentum import FractalBreakoutMomentum
from strategies.fractal_breakout_momentum import FractalBreakoutMomentumConfig
from strategies.fractal_breakout_momentum.strategy import FractalSignalState
from strategies.fractal_breakout_momentum.strategy import take_profit_reached


class FractalSignalStateTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = FractalBreakoutMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            trigger_pips=107,
            take_profit_pips=107,
        )
        strategy = FractalBreakoutMomentum(config)
        self.assertEqual(strategy.config.trigger_pips, 107)
        self.assertEqual(strategy.config.take_profit_pips, 107)

    def test_bottom_fractal_uses_original_long_comparison(self):
        state = FractalSignalState()
        state.advance(high=12.0, low=10.0, close=11.0, trigger_distance=1.0)
        state.advance(high=11.0, low=8.0, close=9.0, trigger_distance=1.0)
        result = state.advance(
            high=13.0,
            low=10.0,
            close=8.5,
            trigger_distance=1.0,
        )
        self.assertEqual(result["bottom_trigger"], 9.0)
        self.assertEqual(result["signal"], "LONG")

    def test_top_fractal_uses_original_short_comparison(self):
        state = FractalSignalState()
        state.advance(high=10.0, low=7.0, close=8.0, trigger_distance=1.0)
        state.advance(high=13.0, low=8.0, close=11.0, trigger_distance=1.0)
        result = state.advance(
            high=11.0,
            low=7.0,
            close=12.5,
            trigger_distance=1.0,
        )
        self.assertEqual(result["top_trigger"], 12.0)
        self.assertEqual(result["signal"], "SHORT")

    def test_take_profit_uses_bar_extremes_for_both_directions(self):
        self.assertTrue(
            take_profit_reached(
                high=111.0,
                low=100.0,
                target=110.0,
                position_side="LONG",
            ),
        )
        self.assertTrue(
            take_profit_reached(
                high=100.0,
                low=89.0,
                target=90.0,
                position_side="SHORT",
            ),
        )
        self.assertFalse(
            take_profit_reached(
                high=109.0,
                low=91.0,
                target=110.0,
                position_side="LONG",
            ),
        )

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = FractalBreakoutMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            trigger_pips=strategy_data["trigger_pips"],
            take_profit_pips=strategy_data["take_profit_pips"],
            order_fraction=strategy_data["order_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])

    def test_marketplace_identity_and_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "fractal-breakout-momentum")
        self.assertTrue(payload["version"])  # version is bumped by the batch orchestrator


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

from strategies.fractal_breakout_momentum import strategy as strategy_module
from strategies.fractal_breakout_momentum import FractalBreakoutMomentum as _Strategy, FractalBreakoutMomentumConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "fractal-breakout-momentum"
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
    assert float(two) == pytest.approx(2 * float(one), abs=0.02)  # each leg rounds down to 0.01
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
    # Legacy fixed 1.0 ETH at the ETHUSDT benchmark-window median close 1860.57.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == pytest.approx(1860.57, rel=1e-3)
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
    assert manifest["execution_profile"]["shorting_required"] is True


def _market_bar(high, low, close):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
              open_positions=None, take_profit=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", signal_bar_type=V3_BAR,
        instrument=_NS(price_increment=_NS(as_double=lambda: 0.01)),
        config=_NS(instrument_id=V3_INSTRUMENT, stop_loss_pct=10.0, take_profit_pips=107),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _take_profit_price=take_profit,
        _advance=lambda bar: {"signal": signal, "bottom_trigger": 99.0, "top_trigger": 101.0},
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_take_profit_reached"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_long_stop_from_average_entry_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(100.0, 100.0 - 10.0 + 0.01, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(100.0, 100.0 - 10.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(100.0 + 10.0 - 0.01, 99.0, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(100.0 + 10.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, take_profit=105.0)
    _Strategy.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._take_profit_price is None and stub._exit_pending is False


def test_restart_position_without_recorded_state_is_protected_from_average_entry():
    # After a restart no profit target exists: the stop is rebuilt from avg_px_open,
    # and a net position without a strategy position record is closed through the latch.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(200.0, 200.0 * (100.0 - 10.0) / 100.0, 200.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[])
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.9, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal="LONG")
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal="LONG")
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    stub._has_pending = lambda: False
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 100.0) and stub._deferred_entry is None


def test_flat_entry_same_side_hold_and_pending_guard():
    stub, calls, _ = _bar_stub(signal="SHORT")
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("enter", _Side.SELL, 100.0)]
    assert stub._take_profit_price == pytest.approx(101.0 - 107 * 0.1)
    stub2, calls2, _ = _bar_stub(long=True, signal="LONG")
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert calls2 == []
    stub3, calls3, _ = _bar_stub(signal="LONG", pending=True)
    _Strategy.on_bar(stub3, _market_bar(100.1, 99.9, 100.0))
    assert calls3 == []


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
