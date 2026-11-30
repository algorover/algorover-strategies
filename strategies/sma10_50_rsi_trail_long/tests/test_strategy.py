import unittest
from math import nextafter

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma10_50_rsi_trail_long import Sma1050RsiTrailLong, Sma1050RsiTrailLongConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma1050RsiTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Sma1050RsiTrailLong(config)
        self.assertEqual(strategy.config.fast_length, 10)

    def test_advance_synthetic_bars(self) -> None:
        config = Sma1050RsiTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=3,
            mid_length=4,
            slow_length=6,
            filter_length=8,
            rsi_length=5,
        )
        strategy = Sma1050RsiTrailLong(config)
        price = 50000.0
        for i in range(15):
            price += 50.0 if i % 2 == 0 else -20.0
            long_sig, exit_sig = strategy._advance(_bar(price, i + 1), trade=False)
            self.assertFalse(long_sig)
            self.assertFalse(exit_sig)
        long_sig, exit_sig = strategy._advance(_bar(price + 100.0, 20), trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(exit_sig, bool)

    def test_default_rsi_scale_allows_long_after_real_sma_cross(self) -> None:
        # 原工单场景：横盘后上涨，真实 RSI=1 应按 100 与阈值 30 比较。
        strategy = _Strategy(_v3_config())
        for index in range(120):
            self.assertEqual(strategy._advance(_bar(100.0, index + 1), trade=False), (False, False))
        signals = strategy._signals(_bar(110.0, 121))
        self.assertEqual(float(strategy._rsi.value), 1.0)
        self.assertTrue(signals["long"])
        self.assertFalse(signals["short"])
        self.assertIsNotNone(strategy._pending_ref)

    def test_rsi_threshold_keeps_strict_greater_than(self) -> None:
        # 仅替换 RSI 读值以精确命中边界，均线金叉仍由真实指标生成。
        cases = ((30.0, 0.29, False), (30.0, 0.30, False), (30.0, 0.31, True),
                 (55.0, nextafter(0.55, 0.0), False), (55.0, 0.55, False),
                 (55.0, nextafter(0.55, 1.0), True))
        for threshold, raw_rsi, expected in cases:
            with self.subTest(threshold=threshold, raw_rsi=raw_rsi):
                strategy = _Strategy(_v3_config(rsi_min=threshold))
                for index in range(120):
                    strategy._advance(_bar(100.0, index + 1), trade=False)
                strategy._rsi = _NS(initialized=True, value=raw_rsi, update_raw=lambda _: None)
                self.assertEqual(strategy._signals(_bar(110.0, 121))["long"], expected)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sma10_50_rsi_trail_long import strategy as _module
from strategies.sma10_50_rsi_trail_long.strategy import Sma1050RsiTrailLong as _Strategy
from strategies.sma10_50_rsi_trail_long.strategy import Sma1050RsiTrailLongConfig as _Config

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


@pytest.mark.parametrize("threshold", [-1.0, 0.0, 100.1, float("inf"), float("nan")])
def test_rsi_threshold_outside_percentage_scale_is_rejected(threshold):
    # 直接构造 Config 也必须经过策略校验，不能只依赖界面的参数约束。
    with pytest.raises(ValueError, match="rsi_min"):
        _Strategy(_v3_config(rsi_min=threshold))


def test_rsi_threshold_accepts_upper_endpoint():
    _Strategy(_v3_config(rsi_min=100.0))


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
    assert event["strategy_slug"] == "sma10-50-rsi-trail-long"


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
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'pre_profit_stop_pct': 0.05},
    {'pre_profit_stop_pct': 100.0},
    {'trail_loss_pct': 0.001},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["pre_profit_stop_pct"]["constraints"]["minimum"] > 0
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


_LONG = {"long": True, "short": False, "exit_long": False, "exit_short": False}
_EXIT = {"long": False, "short": False, "exit_long": True, "exit_short": False}
_NONE = {"long": False, "short": False, "exit_long": False, "exit_short": False}


def _s(signal=_NONE, ref=0.0, **kw):
    stub, calls, live = _stub(methods=("_stop_hit", "_avg_open", "_should_exit", "_clear_trade_state"), **kw)
    stub._signals = lambda *a, **k: stub.signal
    stub.signal = signal
    stub._entry_price, stub._profit_armed, stub._trail_stop_price = ref, False, 0.0
    stub._pending_ref = None
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=_LONG, long=True, ref=100.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_pre_profit_stop_latches_reduce_only_close():
    stub, calls, live = _s(long=True, ref=100.0)
    _Strategy.on_bar(stub, _mbar(high=100.0, low=94.0, close=95.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0, low=94.0, close=94.9))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_trail_after_profit_arm():
    stub, calls, _ = _s(long=True, ref=100.0)
    _Strategy.on_bar(stub, _mbar(high=121.0, low=119.0, close=120.0, open_=119.5))
    assert stub._profit_armed and calls == []
    _Strategy.on_bar(stub, _mbar(high=120.0, low=119.0, close=119.8, open_=119.9))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_reference_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.0, low=189.0, close=190.0))
    assert calls == [] and stub._entry_price == 200.0
    _Strategy.on_bar(stub, _mbar(high=200.0, low=189.0, close=189.9))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_unexpected_short_is_closed():
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]


def test_ma_exit_closes_reduce_only():
    stub, calls, _ = _s(signal=_EXIT, long=True, ref=100.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_enter_arms_reference_only_after_submission():
    submitted = []
    stub = _NS(config=_NS(instrument_id=_INSTR), _pending_ref=99.5, _entry_price=0.0,
               _profit_armed=True, _trail_stop_price=5.0,
               order_factory=_NS(market=lambda **kw: kw), submit_order=submitted.append)
    stub._qty = lambda price: None
    _Strategy._enter(stub, _Side.BUY, 100.0)
    assert not submitted and stub._entry_price == 0.0
    stub._qty = lambda price: 1.0
    _Strategy._enter(stub, _Side.BUY, 100.0)
    assert submitted and (stub._entry_price, stub._profit_armed, stub._trail_stop_price) == (99.5, False, 0.0)


if __name__ == "__main__":
    unittest.main()
