import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.sma10_30_atr_rsi import Sma1030AtrRsi, Sma1030AtrRsiConfig


class PackageTests(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.sma10_30_atr_rsi as package

        exposed = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exposed if issubclass(item, StrategyConfig)]
        strategies = [item for item in exposed if issubclass(item, Strategy)]
        self.assertEqual(configs, [Sma1030AtrRsiConfig])
        self.assertEqual(strategies, [Sma1030AtrRsi])

    def test_fmz_defaults_and_signal_direction(self) -> None:
        config = Sma1030AtrRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_length, 10)
        self.assertEqual(config.slow_length, 30)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.rsi_threshold, 50.0)
        self.assertEqual(config.long_atr_multiplier, 3.0)
        self.assertEqual(config.short_atr_multiplier, 2.0)
        self.assertAlmostEqual(config.leverage * config.order_fraction * 100000.0, 1860.0)

        self.assertEqual(
            Sma1030AtrRsi._cross_signals(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=101.0,
                slow=100.0,
                rsi=51.0,
                threshold=50.0,
            ),
            (True, False),
        )
        self.assertEqual(
            Sma1030AtrRsi._cross_signals(
                previous_fast=101.0,
                previous_slow=100.0,
                fast=99.0,
                slow=100.0,
                rsi=49.0,
                threshold=50.0,
            ),
            (False, True),
        )

    def test_source_bracket_formulas(self) -> None:
        levels = Sma1030AtrRsi._bracket_levels(
            high=105.0,
            low=95.0,
            atr=2.0,
            long_multiplier=3.0,
            short_multiplier=2.0,
        )
        self.assertEqual(
            levels,
            {
                "long_stop": 89.0,
                "long_take": 111.0,
                "short_stop": 109.0,
                "short_take": 91.0,
            },
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = Sma1030AtrRsiConfig(**values)
        strategy = Sma1030AtrRsi(config)

        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreater(config.warmup_days * 24, config.slow_length)
        self.assertIsInstance(strategy, Sma1030AtrRsi)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sma10_30_atr_rsi import strategy as _module
from strategies.sma10_30_atr_rsi.strategy import Sma1030AtrRsi as _Strategy
from strategies.sma10_30_atr_rsi.strategy import Sma1030AtrRsiConfig as _Config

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
    assert event["strategy_slug"] == "sma10-30-atr-rsi"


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
    {'order_fraction': 0.05},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0186)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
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


_LEVELS = {"long_stop": 90.0, "long_take": 110.0, "short_stop": 108.0, "short_take": 92.0}
_LONG = {"long": True, "short": False, "exit_long": False, "exit_short": False}
_SHORT = {"long": False, "short": True, "exit_long": False, "exit_short": False}
_NONE = {"long": False, "short": False, "exit_long": False, "exit_short": False}


def _s(signal=_NONE, bracket=None, **kw):
    stub, calls, live = _stub(methods=("_stop_hit", "_set_bracket", "_clear_bracket"), **kw)
    stub._signals = lambda *a, **k: stub.signal
    stub.signal = signal
    stub._last_levels = dict(_LEVELS)
    stub._stop_price = stub._take_price = stub._bracket_side = None
    if bracket:
        stub._set_bracket(bracket, _LEVELS)
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=_SHORT)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=_SHORT, short=True, bracket="short")
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_frozen_atr_stop_latches_reduce_only_close():
    stub, calls, live = _s(long=True, bracket="long")
    _Strategy.on_bar(stub, _mbar(high=109.9, low=90.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0, low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_take_profit_and_stop():
    stub, calls, _ = _s(short=True, bracket="short")
    _Strategy.on_bar(stub, _mbar(high=107.9, low=92.1))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=108.0, low=99.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _s(short=True, bracket="short")
    _Strategy.on_bar(stub, _mbar(high=101.0, low=92.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_bracket_is_closed():
    stub, calls, _ = _s(long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_bracket_for_other_side_is_treated_as_missing():
    stub, calls, _ = _s(short=True, bracket="long")
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_SHORT, long=True, bracket="long")
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.SELL
    _Strategy.on_position_closed(stub, _closed())  # still long in cache -> no entry
    assert not _entries(calls) and stub._stop_price is None
    stub._deferred_entry = (_Side.SELL, 100.0)
    _flat(live)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.SELL)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_SHORT, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_enter_sets_frozen_bracket_only_after_submission():
    submitted = []
    stub = _NS(config=_NS(instrument_id=_INSTR), _last_levels=dict(_LEVELS),
               _stop_price=None, _take_price=None, _bracket_side=None,
               order_factory=_NS(market=lambda **kw: kw), submit_order=submitted.append)
    stub._set_bracket = _MethodType(_Strategy._set_bracket, stub)
    stub._qty = lambda price: None
    _Strategy._enter(stub, _Side.BUY, 100.0)
    assert not submitted and stub._stop_price is None
    stub._qty = lambda price: 1.0
    _Strategy._enter(stub, _Side.SELL, 100.0)
    assert submitted[0]["order_side"] == _Side.SELL and submitted[0]["quantity"] == 1.0
    assert (stub._bracket_side, stub._stop_price, stub._take_price) == ("short", 108.0, 92.0)


if __name__ == "__main__":
    unittest.main()
