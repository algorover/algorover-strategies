import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.swing_high_low_indicator_w_macd_and_ema_confirmations import (
    SwingHighLowMacdEmaStrategy,
)
from strategies.swing_high_low_indicator_w_macd_and_ema_confirmations import (
    SwingHighLowMacdEmaStrategyConfig,
)


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = SwingHighLowMacdEmaStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            bars_back=5,
            ema_timeframe_minutes=240,
            ema_fast_length=20,
            ema_slow_length=50,
        )
        strategy = SwingHighLowMacdEmaStrategy(config)
        self.assertEqual(strategy.config.bars_back, 5)
        self.assertEqual(strategy.config.ema_timeframe_minutes, 240)
        self.assertEqual(strategy.config.ema_fast_length, 20)
        self.assertEqual(strategy.config.ema_slow_length, 50)

    def test_ema_regime_preserves_source_direction(self):
        self.assertEqual(SwingHighLowMacdEmaStrategy._ema_regime(101.0, 100.0), (True, False))
        self.assertEqual(SwingHighLowMacdEmaStrategy._ema_regime(99.0, 100.0), (False, True))
        self.assertEqual(SwingHighLowMacdEmaStrategy._ema_regime(100.0, 100.0), (False, False))

    def test_default_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        config = SwingHighLowMacdEmaStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            bars_back=strategy_data["bars_back"],
            ema_timeframe_minutes=strategy_data["ema_timeframe_minutes"],
            ema_fast_length=strategy_data["ema_fast_length"],
            ema_slow_length=strategy_data["ema_slow_length"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_fast_length, config.ema_slow_length)
        self.assertGreaterEqual(config.warmup_days * 24 * 60, config.ema_timeframe_minutes)

    def test_package_exports_exactly_one_strategy_pair(self):
        import strategies.swing_high_low_indicator_w_macd_and_ema_confirmations as package

        config_types = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategy_types = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(config_types, [SwingHighLowMacdEmaStrategyConfig])
        self.assertEqual(strategy_types, [SwingHighLowMacdEmaStrategy])

    def test_local_discovery(self):
        from algorover_backtest_core.discovery import resolve_strategy

        resolved = resolve_strategy(
            "swing_high_low_indicator_w_macd_and_ema_confirmations",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, SwingHighLowMacdEmaStrategy)
        self.assertIs(resolved.config_cls, SwingHighLowMacdEmaStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.swing_high_low_indicator_w_macd_and_ema_confirmations import strategy as _module
from strategies.swing_high_low_indicator_w_macd_and_ema_confirmations.strategy import SwingHighLowMacdEmaStrategy as _Strategy
from strategies.swing_high_low_indicator_w_macd_and_ema_confirmations.strategy import SwingHighLowMacdEmaStrategyConfig as _Config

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
        result = _Strategy._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "swing-high-low-indicator-w-macd-and-ema-confirmations"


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
    {'order_fraction': 0.5, 'max_total_exposure_fraction': 0.4},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
    {'ema_fast_length': 50, 'ema_slow_length': 40},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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


def test_preset_variants_editable_and_directionality():
    preset = _v3_preset()
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    lev = preset["strategy"]["leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == lev
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["editable"] is True
    for d in manifest["parameter_definitions"]:
        assert set(d) <= {"name", "path", "role", "value_source", "editable", "value_type", "unit",
                          "constraints", "description"}
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


# --- exits, latch, restart and reversal behaviour --------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=_BT, high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


_BT = "BT"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    cfg.bar_type = _BT
    stub = _NS(
        id="S-1", signal_bar_type=_BT, instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price=None, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_has_pending_orders", "_latch_exit", "_is_flat", "_entry_price",
                 "on_position_closed", "_stop_hit", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_LONG, _SHORT, _NONE = (True, False), (False, True), (False, False)


def _sbar():
    return _mbar(high=101.0, low=99.0, close=100.0)


def _s(signal=_NONE, **kw):
    stub, calls, live = _stub(methods=('_stop_hit',), **kw)
    stub._advance = lambda *a, **k: stub.signal
    stub.signal = signal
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
    _Strategy.on_bar(stub, _mbar(high=101.0, low=92.01, close=100.0))
    assert calls == []
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar(high=101.0, low=92.0, close=100.0))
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
    _Strategy.on_bar(stub, _mbar(high=200.5, low=184.01, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.5, low=184.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == []


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar(high=107.99, low=99.0, close=100.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=108.0, low=99.0, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_LONG, short=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())  # flat but an order is pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_short_signal_when_flat_enters_short():
    stub, calls, _ = _s(signal=_SHORT)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.SELL)]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls[:2] == [("cancel",), ("close", True)]


if __name__ == "__main__":
    unittest.main()
