import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.positive_bars_pct_atr_bracket_flip import (
    PositiveBarsPctAtrBracketFlip,
    PositiveBarsPctAtrBracketFlipConfig,
)


def _bar(bar_type: BarType, *, open_: float, close: float, index: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 1:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.0000"),
        ts_event=index,
        ts_init=index,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = PositiveBarsPctAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = PositiveBarsPctAtrBracketFlip(config)
        self.assertEqual(strategy.config.lookback, 13)

    def test_advance_numeric_path(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        strategy = PositiveBarsPctAtrBracketFlip(
            PositiveBarsPctAtrBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
                lookback=5,
            )
        )
        for index in range(20):
            open_ = 100.0
            close = 101.0 if index % 2 == 0 else 99.0
            buy, sell = strategy._advance(
                _bar(bar_type, open_=open_, close=close, index=index),
                trade=False,
            )
            self.assertFalse(buy)
            self.assertFalse(sell)
        buy, sell = strategy._advance(
            _bar(bar_type, open_=100.0, close=101.0, index=20),
            trade=True,
        )
        self.assertIsInstance(buy, bool)
        self.assertIsInstance(sell, bool)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402,F401
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402,F401
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.positive_bars_pct_atr_bracket_flip import strategy as strategy_module  # noqa: E402
from strategies.positive_bars_pct_atr_bracket_flip.strategy import PositiveBarsPctAtrBracketFlip as _V3Strategy  # noqa: E402
from strategies.positive_bars_pct_atr_bracket_flip.strategy import PositiveBarsPctAtrBracketFlipConfig as _V3Config  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _V3Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"lower_limit": 80.0}, {"atr_multiple": 0.05}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


INSTRUMENT_ID = _InstrumentId.from_str(_preset()["strategy"]["instrument_id"])
BAR = _BarType.from_str(_preset()["strategy"]["bar_type"])
STOP = 5.0


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, bar_type=BAR, stop_loss_pct=STOP),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _signals=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _bracket_hit=lambda high, low, is_long: False,
        _plan_bracket=lambda side, bar, close: None,
        _clear_brackets=lambda: None,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls, state


LOW_BREACH = 100.0 * (1 - STOP / 100.0)
HIGH_BREACH = 100.0 * (1 + STOP / 100.0)
LONG = (True, False)
SHORT = (False, True)


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT_ID, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 100.5)
    state["positions"] = []
    _V3Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert calls[-1] == ("enter", _OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None


def test_v3_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=LONG)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    _V3Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=LONG)
    _V3Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _V3Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=SHORT)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _OrderSide.SELL, 100.0)]


def test_v3_long_stop_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT)
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, LOW_BREACH + 0.5))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry_at_exact_boundary():
    stub, calls, _ = _bar_stub(short=True)
    _V3Strategy.on_bar(stub, _market_bar(HIGH_BREACH - 0.01, 99.0, 100.0))
    assert calls == []
    _V3Strategy.on_bar(stub, _market_bar(HIGH_BREACH, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_v3_restart_without_local_state_rebuilds_stop_from_avg_px_open():
    # A fresh instance holding a restored position has no local stop state: the stop is
    # derived from the cached avg_px_open, so it holds inside the band and exits past it.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH + 0.01, 100.0))
    assert calls == []
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT_ID, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG)
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0)


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=LONG)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_atr_bracket_hit_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT)
    stub._bracket_hit = lambda high, low, is_long: True
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_bracket_frozen_from_signal_bar_on_entry():
    submitted = []
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, use_stop_bracket=True),
        _plan={_OrderSide.BUY: (90.0, 116.0)}, _long_stop=0.0, _long_tp=0.0,
        _short_stop=0.0, _short_tp=0.0, submit_order=submitted.append, _qty=lambda price: 1,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    for name in ("_enter", "_clear_brackets", "_bracket_hit"):
        setattr(strategy, name, MethodType(getattr(_V3Strategy, name), strategy))
    strategy._enter(_OrderSide.BUY, 100.0)
    assert submitted and (strategy._long_stop, strategy._long_tp) == (90.0, 116.0)
    assert strategy._bracket_hit(117.0, 95.0, is_long=True)
    assert not strategy._bracket_hit(110.0, 95.0, is_long=True)


if __name__ == "__main__":
    unittest.main()
