from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.rsi_smoothed_rsi_bullish_divergence as strategy_package
from strategies.rsi_smoothed_rsi_bullish_divergence.strategy import PineRsi
from strategies.rsi_smoothed_rsi_bullish_divergence.strategy import RollingWma
from strategies.rsi_smoothed_rsi_bullish_divergence.strategy import RsiSmoothedRsiBullishDivergenceStrategy
from strategies.rsi_smoothed_rsi_bullish_divergence.strategy import RsiSmoothedRsiBullishDivergenceStrategyConfig
from strategies.rsi_smoothed_rsi_bullish_divergence.strategy import bullish_entry_signal
from strategies.rsi_smoothed_rsi_bullish_divergence.strategy import most_recent_lowest_index
from strategies.rsi_smoothed_rsi_bullish_divergence.strategy import protective_exit


class RsiSmoothedRsiBullishDivergenceTests(unittest.TestCase):
    def test_rsi_uses_wilder_seed_and_smoothing(self) -> None:
        rsi = PineRsi(3)
        values = [rsi.update(value) for value in (1.0, 2.0, 3.0, 2.0, 3.0)]
        self.assertEqual(values[:3], [None, None, None])
        self.assertAlmostEqual(values[3], 66.6666666667)
        self.assertAlmostEqual(values[4], 77.7777777778)

    def test_wma_weights_the_most_recent_value_most(self) -> None:
        wma = RollingWma(3)
        self.assertIsNone(wma.update(1.0))
        self.assertIsNone(wma.update(2.0))
        self.assertAlmostEqual(wma.update(3.0), 14.0 / 6.0)

    def test_entry_preserves_source_direction_and_thresholds(self) -> None:
        rsi = (20.0, 24.0, 28.0)
        smoothed = (24.0, 23.0, 22.0)
        sources = (100.0, 102.0, 99.0)
        self.assertTrue(
            bullish_entry_signal(rsi, smoothed, sources, 30, 35, 25, 0.0, 3, 3),
        )
        self.assertFalse(
            bullish_entry_signal(rsi, smoothed, (100.0, 102.0, 101.0), 30, 35, 25, 0.0, 3, 3),
        )
        self.assertFalse(
            bullish_entry_signal(rsi, smoothed, sources, 30, 35, 25, 0.0, 2, 3),
        )

    def test_lowest_rsi_tie_uses_most_recent_bar(self) -> None:
        self.assertEqual(most_recent_lowest_index((20.0, 25.0, 20.0, 22.0)), 2)

    def test_protective_exit_preserves_percent_levels(self) -> None:
        self.assertEqual(protective_exit(102.0, 98.0, 100.0, 3.0, 1.75), "stop")
        self.assertEqual(protective_exit(103.0, 99.0, 100.0, 3.0, 1.75), "take_profit")
        self.assertIsNone(protective_exit(102.9, 98.3, 100.0, 3.0, 1.75))

    def test_explicit_fmz_source_defaults_construct(self) -> None:
        config = RsiSmoothedRsiBullishDivergenceStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            take_profit_pct=3.0,
            stop_loss_pct=1.75,
            rsi_period=14,
            buy_below_target_pct=0.0,
            buy_below_target_source="close",
            smoothed_rsi_period=10,
            rsi_currently_below=30,
            divergence_lookback=25,
            smoothed_rsi_lowest_below=25,
            rsi_sell_above=65,
            minimum_smoothed_rsi_downtrend=3,
            smoothed_rsi_currently_below=35,
            warmup_days=1,
        )
        strategy = RsiSmoothedRsiBullishDivergenceStrategy(config)
        self.assertEqual(strategy.config.take_profit_pct, 3.0)
        self.assertEqual(strategy.config.stop_loss_pct, 1.75)
        self.assertEqual(strategy.config.rsi_period, 14)
        self.assertEqual(strategy.config.divergence_lookback, 25)

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [RsiSmoothedRsiBullishDivergenceStrategyConfig])
        self.assertEqual(strategies, [RsiSmoothedRsiBullishDivergenceStrategy])

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy_values = default["strategy"]
        instrument_id = InstrumentId.from_str(strategy_values["instrument_id"])
        bar_type = BarType.from_str(strategy_values["bar_type"])
        config = RsiSmoothedRsiBullishDivergenceStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        RsiSmoothedRsiBullishDivergenceStrategy(config)
        self.assertTrue(strategy_values["bar_type"].startswith(f"{strategy_values['instrument_id']}-"))
        self.assertEqual(default["backtest"]["markets"][0]["instrument_id"], strategy_values["instrument_id"])
        self.assertEqual(default["backtest"]["markets"][0]["bar_type"], strategy_values["bar_type"])
        self.assertFalse(default["backtest"]["download"])
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_smoothed_rsi_bullish_divergence import strategy as _module
from strategies.rsi_smoothed_rsi_bullish_divergence.strategy import RsiSmoothedRsiBullishDivergenceStrategy as _Strategy
from strategies.rsi_smoothed_rsi_bullish_divergence.strategy import RsiSmoothedRsiBullishDivergenceStrategyConfig as _Config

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
    assert event["strategy_slug"] == "rsi-smoothed-rsi-bullish-divergence"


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
    {'order_fraction': 0.8},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
    {'take_profit_pct': 0.05},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.639246)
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


# --- exits, latch, restart and reversal behaviour --------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    cfg.bar_type = "BT"
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_LONG, _SHORT, _NONE = (True, False), (False, False), (False, False)


def _sbar():
    return _mbar(high=101.0, low=99.0, close=100.0)


def _s(signal=_NONE, **kw):
    stub, calls, live = _stub(methods=('_protective_hit',), **kw)
    stub._update_signals = lambda *a, **k: stub.signal
    stub.signal = signal
    stub._enter_long = lambda price: stub._enter(_Side.BUY, price)
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=_LONG)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=_LONG, long=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == []


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=101.0, low=98.26, close=100.0))
    assert calls == []
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar(high=101.0, low=98.25, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _sbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _sbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=196.51, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.5, low=196.5, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == []


def test_exit_signal_closes_reduce_only():
    stub, calls, _ = _s(signal=(False, True), long=True)
    _Strategy.on_bar(stub, _sbar())
    assert ("close", True) in calls and not _entries(calls)


def test_unexpected_short_is_closed():
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)]



def test_take_profit_from_actual_fill():
    stub, calls, _ = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=102.99, low=99.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=103.0, low=99.0))
    assert calls == [("cancel",), ("close", True)]


if __name__ == "__main__":
    unittest.main()
