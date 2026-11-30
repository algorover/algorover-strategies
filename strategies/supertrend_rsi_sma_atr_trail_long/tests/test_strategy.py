import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.supertrend_rsi_sma_atr_trail_long import (
    SupertrendRsiSmaAtrTrailLong,
    SupertrendRsiSmaAtrTrailLongConfig,
)


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1200.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = SupertrendRsiSmaAtrTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ma_length=20,
            atr_length=14,
            rsi_length=14,
        )
        self.strategy = SupertrendRsiSmaAtrTrailLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.trail_atr_mult, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(200):
            close += 500.0 if index % 5 == 0 else -200.0
            bar = _bar(
                self.bar_type,
                open_px=close - 100.0,
                high=close + 400.0,
                low=close - 400.0,
                close=close,
                ts=index,
            )
            self.strategy._advance(bar, trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _v3_patch

import pytest as _v3_pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide as _V3Side
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

import strategies.supertrend_rsi_sma_atr_trail_long.strategy as _v3_module
from strategies.supertrend_rsi_sma_atr_trail_long.strategy import SupertrendRsiSmaAtrTrailLong as _V3Strategy, SupertrendRsiSmaAtrTrailLongConfig as _V3Config

_V3_PACKAGE = _V3Path(__file__).resolve().parents[1]


def _v3_preset() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "configs/default.json").read_text())


def _v3_manifest() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _v3_event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _v3_pytest.approx(expected, abs=0.01)
    assert float(two) == _v3_pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _v3_manifest()["slug"]


@_v3_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((_V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _V3Strategy(_v3_config())
    manifest = _v3_manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_v3_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"trail_atr_mult": 0.05}])
def test_v3_invalid_config_rejected(overrides):
    with _v3_pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


# --- V3 exit, latch and entry behaviour ---------------------------------------------

_V3_CFG = _v3_preset()["strategy"]
_V3_INSTRUMENT = _V3InstrumentId.from_str(_V3_CFG["instrument_id"])
_V3_BAR = _V3BarType.from_str(_V3_CFG["bar_type"])
_V3_AVG = 100.0
_V3_STOP_PCT = 3.0
_V3_SHORTS = False
_V3_FLIP = False
_V3_CLOSE_BASED = False


def _v3_num(value):
    return _NS(as_double=lambda: value)


def _v3_bar(high, low, close):
    return _NS(bar_type=_V3_BAR, high=_v3_num(high), low=_v3_num(low), close=_v3_num(close),
               open=_v3_num(close), volume=_v3_num(100.0), ts_event=0)


def _v3_bars(avg=_V3_AVG, pct=_V3_STOP_PCT):
    lo = avg * (100.0 - pct) / 100.0
    hi = avg * (100.0 + pct) / 100.0
    return {
        "normal": _v3_bar(avg * 1.001, avg * 0.999, avg),
        "long_ok": _v3_bar(avg * 1.001, lo + 0.01, lo + 0.01 if _V3_CLOSE_BASED else avg),
        "long_hit": _v3_bar(avg * 1.001, lo, lo if _V3_CLOSE_BASED else avg),
        "short_ok": _v3_bar(hi - 0.01, avg * 0.999, avg),
        "short_hit": _v3_bar(hi, avg * 0.999, avg),
    }


def _v3_stub(*, long=False, short=False, pending=False, avg=_V3_AVG, positions=None,
             kind="hold", **cfg_overrides):
    calls = []
    real = _V3Strategy(_v3_config())
    namespace = {k: v for k, v in vars(_V3Strategy).items()
                 if callable(v) and not k.startswith("__")}
    stub = type("V3Stub", (), namespace)()
    stub.__dict__.update(real.__dict__)
    held = [_NS(avg_px_open=avg)] if (long or short) else []
    state = {"positions": held if positions is None else positions, "pending": pending}
    cfg = {f: getattr(real.config, f) for f in real.config.__struct_fields__}
    cfg.update(cfg_overrides)
    stub.id = "S-1"
    stub.config = _NS(**cfg)
    stub.instrument = _NS(multiplier=1.0)
    stub.portfolio = _NS(is_net_long=lambda i: long, is_net_short=lambda i: short)
    stub.cache = _NS(positions_open=lambda **kw: state["positions"])
    stub.order_factory = _NS(market=lambda **kw: kw)
    stub._has_pending = lambda: state["pending"]
    stub._qty = lambda price: 1.0
    stub.cancel_all_orders = lambda i: calls.append(("cancel", i))
    stub.close_all_positions = lambda i, reduce_only: calls.append(("close", i, reduce_only))
    stub.submit_order = lambda order: calls.append(("enter", order["order_side"]))
    _v3_prepare(stub, kind)
    return stub, calls, state


def _v3_entries(calls):
    return [c for c in calls if c[0] == "enter"]


_V3_SIGNALS = {
    "hold": (False, False, None), "hold_long": (False, False, None),
    "hold_short": (False, False, None), "long": (True, False, None), "short": (False, False, None),
}


def _v3_prepare(stub, kind):
    # Restart trail = avg_px_open - trail_atr_mult x ATR; pick ATR so the distance is 3 percent.
    held = stub.cache.positions_open()
    avg = held[0].avg_px_open if held else _V3_AVG
    stub._atr = _NS(value=avg * _V3_STOP_PCT / 100.0 / float(stub.config.trail_atr_mult))
    stub._advance = lambda *args, **kwargs: _V3_SIGNALS[kind]


def test_v3_long_loss_exit_uses_actual_average_entry_and_latches():
    stub, calls, _ = _v3_stub(long=True, kind="hold_long")
    _V3Strategy.on_bar(stub, _v3_bars()["long_ok"])
    assert calls == [] and stub._exit_pending is False
    stub, calls, _ = _v3_stub(long=True, kind="hold_long")
    _V3Strategy.on_bar(stub, _v3_bars()["long_hit"])
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_restart_rebuilds_loss_exit_from_cache_position():
    # After a restart only the cache position exists; the exit is derived from avg_px_open.
    stub, calls, _ = _v3_stub(long=True, avg=2 * _V3_AVG, kind="hold_long")
    _V3Strategy.on_bar(stub, _v3_bars(2 * _V3_AVG)["long_ok"])
    assert calls == []
    _V3Strategy.on_bar(stub, _v3_bars(2 * _V3_AVG)["long_hit"])
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _v3_stub(long=True, positions=[], kind="hold_long")
    _V3Strategy.on_bar(stub, _v3_bars()["normal"])
    assert ("close", _V3_INSTRUMENT, True) in calls and stub._exit_pending is True
    assert not _v3_entries(calls)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _v3_stub(pending=True, kind="long")
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _v3_bars()["normal"])
    assert stub._exit_pending is True and not _v3_entries(calls)
    assert ("cancel", _V3_INSTRUMENT) in calls
    stub, calls, _ = _v3_stub(kind="long")
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _v3_bars()["normal"])
    assert stub._exit_pending is False
    assert [c[1] for c in _v3_entries(calls)] == [_V3Side.BUY]


def test_v3_flat_long_signal_enters_through_sizing_path():
    stub, calls, _ = _v3_stub(kind="long")
    _V3Strategy.on_bar(stub, _v3_bars()["normal"])
    assert [c[1] for c in _v3_entries(calls)] == [_V3Side.BUY]
    assert not [c for c in calls if c[0] == "close"]


def test_v3_no_entry_while_pending_order():
    stub, calls, _ = _v3_stub(pending=True, kind="long")
    _V3Strategy.on_bar(stub, _v3_bars()["normal"])
    assert not _v3_entries(calls)


@_v3_pytest.mark.skipif(not _V3_SHORTS, reason="long-only preset")
def test_v3_short_loss_exit_uses_actual_average_entry():
    stub, calls, _ = _v3_stub(short=True, kind="hold_short")
    _V3Strategy.on_bar(stub, _v3_bars()["short_ok"])
    assert calls == []
    stub, calls, _ = _v3_stub(short=True, kind="hold_short")
    _V3Strategy.on_bar(stub, _v3_bars()["short_hit"])
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]


@_v3_pytest.mark.skipif(not _V3_FLIP, reason="no reversal path")
def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _v3_stub(short=True, kind="long", **{})
    _V3Strategy.on_bar(stub, _v3_bars()["normal"])
    assert calls == [("close", _V3_INSTRUMENT, True)]
    assert stub._deferred_entry is not None and stub._deferred_entry[0] == _V3Side.BUY
    state["positions"] = []
    _V3Strategy.on_position_closed(stub, _NS(instrument_id=_V3_INSTRUMENT))
    assert calls[-1] == ("enter", _V3Side.BUY)
    assert stub._deferred_entry is None


@_v3_pytest.mark.skipif(not _V3_FLIP, reason="no reversal path")
def test_v3_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _v3_stub(short=True, kind="long", **{})
    _V3Strategy.on_bar(stub, _v3_bars()["normal"])
    _V3Strategy.on_position_closed(stub, _NS(instrument_id=_V3_INSTRUMENT))
    assert not _v3_entries(calls)
    stub, calls, state = _v3_stub(short=True, kind="long", **{})
    _V3Strategy.on_bar(stub, _v3_bars()["normal"])
    state["positions"] = []
    state["pending"] = True
    _V3Strategy.on_position_closed(stub, _NS(instrument_id=_V3_INSTRUMENT))
    assert not _v3_entries(calls)


if __name__ == "__main__":
    unittest.main()
