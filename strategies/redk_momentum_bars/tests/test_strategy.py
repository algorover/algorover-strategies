from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.redk_momentum_bars import RedkMomentumBarsStrategy
from strategies.redk_momentum_bars import RedkMomentumBarsStrategyConfig
from strategies.redk_momentum_bars.strategy import _MomentumSignal
from strategies.redk_momentum_bars.strategy import _SimpleMovingAverage
from strategies.redk_momentum_bars.strategy import _WeightedMovingAverage


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = RedkMomentumBarsStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.redk_momentum_bars as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [RedkMomentumBarsStrategyConfig])
        self.assertEqual(strategies, [RedkMomentumBarsStrategy])

    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        self.assertEqual(self.config.fast_period, 10)
        self.assertEqual(self.config.slow_period, 20)
        self.assertEqual(self.config.delay_period, 3)
        self.assertEqual(self.config.filter_period, 50)
        self.assertEqual(self.config.stop_loss_pct, 5.0)

    def test_simple_and_weighted_averages_match_pine_formulas(self) -> None:
        simple = _SimpleMovingAverage(3)
        self.assertEqual([simple.update(value) for value in (1.0, 2.0, 3.0)], [None, None, 2.0])
        self.assertEqual(simple.update(4.0), 3.0)

        weighted = _WeightedMovingAverage(3)
        self.assertIsNone(weighted.update(1.0))
        self.assertIsNone(weighted.update(2.0))
        self.assertAlmostEqual(weighted.update(3.0), 14.0 / 6.0)

    def test_signal_preserves_up_then_down_zero_cross_direction(self) -> None:
        config = RedkMomentumBarsStrategyConfig(
            instrument_id=self.config.instrument_id,
            bar_type=self.config.bar_type,
            fast_period=1,
            slow_period=1,
            delay_period=1,
            filter_period=2,
        )
        signal = _MomentumSignal(config)
        self.assertEqual(signal.update(10.0), 0)
        self.assertEqual(signal.update(9.0), 0)
        self.assertEqual(signal.update(11.0), 1)
        self.assertEqual(signal.update(8.0), -1)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = RedkMomentumBarsStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            fast_period=strategy_values["fast_period"],
            slow_period=strategy_values["slow_period"],
            delay_period=strategy_values["delay_period"],
            filter_period=strategy_values["filter_period"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy("redk_momentum_bars")
        self.assertIs(resolved.strategy_cls, RedkMomentumBarsStrategy)
        self.assertIs(resolved.config_cls, RedkMomentumBarsStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.redk_momentum_bars import strategy as _module
from strategies.redk_momentum_bars.strategy import RedkMomentumBarsStrategy as _Strategy
from strategies.redk_momentum_bars.strategy import RedkMomentumBarsStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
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
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "redk-momentum-bars"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.01},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00075065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- reversal, stop, restart and latch behaviour -----------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"
_LONG, _SHORT, _NONE = 1, -1, 0


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=_NONE):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=5.0, trade_start_ns=1),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar: live["signal"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ('_stop_hit', '_latch_exit', '_is_flat',):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def test_flat_signal_enters():
    stub, calls, _ = _stub(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    _Strategy.on_bar(stub, _mbar())
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())  # flat but an order is pending -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True, signal=_NONE)
    _Strategy.on_bar(stub, _mbar(low=95.01))
    assert calls == []
    live["signal"] = _LONG
    _Strategy.on_bar(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _stub(short=True)
    _Strategy.on_bar(stub, _mbar(high=104.99))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=190.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=190.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
