import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.sma_dual_moving_average_trading_strategy import (
    SmaDualMovingAverageTradingStrategy,
)
from strategies.sma_dual_moving_average_trading_strategy import (
    SmaDualMovingAverageTradingStrategyConfig,
)


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SmaDualMovingAverageTradingStrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides) -> SmaDualMovingAverageTradingStrategy:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            "fast_length": 9,
            "slow_length": 21,
            "stop_loss_pct": 1.0,
            "take_profit_pct": 2.0,
            "risk_per_trade_pct": 2.0,
            "warmup_days": 21,
        }
        values.update(overrides)
        return SmaDualMovingAverageTradingStrategy(
            SmaDualMovingAverageTradingStrategyConfig(**values),
        )

    def test_fmz_defaults_construct_explicitly(self):
        strategy = self.make_strategy()

        self.assertEqual(strategy.config.fast_length, 9)
        self.assertEqual(strategy.config.slow_length, 21)
        self.assertEqual(strategy.config.stop_loss_pct, 1.0)
        self.assertEqual(strategy.config.take_profit_pct, 2.0)
        self.assertEqual(strategy.config.risk_per_trade_pct, 2.0)
        self.assertAlmostEqual(strategy.config.leverage * strategy.config.order_fraction * 100000.0, 63924.6)

    def test_crossover_signal_directions(self):
        strategy = self.make_strategy(fast_length=2, slow_length=3)

        signals = [strategy._advance(close) for close in (3.0, 2.0, 1.0, 4.0, 0.0, 0.0)]

        self.assertEqual(signals[-3], (True, False))
        self.assertEqual(signals[-1], (False, True))

    def test_long_stop_loss_and_take_profit_thresholds(self):
        strategy = self.make_strategy()

        strategy._set_long_brackets(100.0)

        self.assertEqual(strategy._stop_price, 99.0)
        self.assertEqual(strategy._take_profit_price, 102.0)
        self.assertTrue(strategy._long_bracket_hit(98.9, 100.0))
        self.assertTrue(strategy._long_bracket_hit(100.0, 102.1))
        self.assertFalse(strategy._long_bracket_hit(99.1, 101.9))

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]

        config = SmaDualMovingAverageTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            fast_length=strategy_values["fast_length"],
            slow_length=strategy_values["slow_length"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            take_profit_pct=strategy_values["take_profit_pct"],
            risk_per_trade_pct=strategy_values["risk_per_trade_pct"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]

        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length)
        self.assertEqual(market["instrument_id"], strategy_values["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_values["bar_type"])
        self.assertTrue(strategy_values["bar_type"].startswith(f'{strategy_values["instrument_id"]}-'))

    def test_local_discovery(self):
        descriptor = resolve_strategy("sma_dual_moving_average_trading_strategy")

        self.assertEqual(
            descriptor.strategy_path,
            "strategies.sma_dual_moving_average_trading_strategy.strategy:SmaDualMovingAverageTradingStrategy",
        )
        self.assertEqual(
            descriptor.config_path,
            "strategies.sma_dual_moving_average_trading_strategy.strategy:SmaDualMovingAverageTradingStrategyConfig",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sma_dual_moving_average_trading_strategy import strategy as _module
from strategies.sma_dual_moving_average_trading_strategy.strategy import SmaDualMovingAverageTradingStrategy as _Strategy
from strategies.sma_dual_moving_average_trading_strategy.strategy import SmaDualMovingAverageTradingStrategyConfig as _Config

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
    assert event["strategy_slug"] == "sma-dual-moving-average-trading-strategy"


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


def _s(signal=False, **kw):
    stub, calls, live = _stub(methods=("_stop_hit", "_set_long_brackets", "_long_bracket_hit",
                                       "_clear_brackets", "_has_pending_orders"),
                              _stop_price=0.0, _take_profit_price=0.0, **kw)
    stub._advance = lambda close: (signal, False)
    stub._enter_long = lambda price: calls.append(("enter", _Side.BUY))
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=True, long=True)
    _Strategy.on_bar(stub, _mbar(high=100.5, low=99.5))
    assert calls == []


def test_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True, avg=100.0)
    _Strategy.on_bar(stub, _mbar(high=101.9, low=99.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=101.0, low=99.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub._advance = lambda close: (True, False)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_take_profit_closes():
    stub, calls, _ = _s(long=True, avg=100.0)
    _Strategy.on_bar(stub, _mbar(high=102.0, low=99.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=198.1, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=198.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_unexpected_short_is_closed():
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=True, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_enter_long_uses_managed_sizing():
    submitted = []
    stub = _NS(config=_v3_config(), order_factory=_NS(market=lambda **kw: kw), submit_order=submitted.append)
    stub._qty = lambda price: None
    _Strategy._enter_long(stub, 100.0)
    assert not submitted
    stub._qty = lambda price: 1.5
    _Strategy._enter_long(stub, 100.0)
    assert submitted[0]["order_side"] == _Side.BUY and submitted[0]["quantity"] == 1.5


if __name__ == "__main__":
    unittest.main()
