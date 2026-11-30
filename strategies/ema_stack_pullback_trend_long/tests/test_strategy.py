import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_stack_pullback_trend_long import (
    EmaStackPullbackTrendLong,
    EmaStackPullbackTrendLongConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 80:.2f}"),
        low=Price.from_str(f"{close - 80:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = EmaStackPullbackTrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_fast_length=4,
            ema_mid_length=6,
            ema_slow_length=8,
            ema_trend_length=12,
        )
        self.strategy = EmaStackPullbackTrendLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.profit_target_ticks, 100)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 150.0 if index % 2 else -50.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            if index >= 30:
                self.assertIsNotNone(result)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_stack_pullback_trend_long import strategy as strategy_module
from strategies.ema_stack_pullback_trend_long.strategy import EmaStackPullbackTrendLong, EmaStackPullbackTrendLongConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "ema-stack-pullback-trend-long"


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
        result = EmaStackPullbackTrendLong._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    from nautilus_trader.model.data import BarType as _BarType
    from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return EmaStackPullbackTrendLongConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaStackPullbackTrendLong(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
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
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _ema(value):
    return SimpleNamespace(initialized=True, value=value, update_raw=lambda close: None)


def _bar_stub(*, long=False, pending=False, avg_px_open=100.0, open_positions=None,
              kind=None, trail=0.0, emas=(100.0, 100.0, 100.0, 100.0), prev=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    prev = prev or {"close": 100.0, "ema8": 100.0, "ema12": 100.0, "ema24": 100.0, "ema72": 100.0}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=SimpleNamespace(price_increment=0.1),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0,
                               profit_target_ticks=100, trailing_stop_ticks=50),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_kind=kind, _entry_price=0.0, _trail_stop=trail,
        _take_profit=0.0,
        _ema8=_ema(emas[0]), _ema12=_ema(emas[1]), _ema24=_ema(emas[2]), _ema72=_ema(emas[3]),
        _prev_close=prev["close"], _prev_ema8=prev["ema8"], _prev_ema12=prev["ema12"],
        _prev_ema24=prev["ema24"], _prev_ema72=prev["ema72"],
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: calls.append(("size", price)) or None,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_advance", "_tick", "_clear_entry",
                 "_enter"):
        setattr(stub, name, MethodType(getattr(EmaStackPullbackTrendLong, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_percent_stop_from_average_entry_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, kind="initial")
    EmaStackPullbackTrendLong.on_bar(stub, _market_bar(101.0, 95.1, 96.0))
    assert calls == []
    EmaStackPullbackTrendLong.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_kind is None


def test_restart_position_without_entry_state_uses_average_entry_stop():
    stub, calls, _ = _bar_stub(long=True, kind=None, avg_px_open=200.0)
    EmaStackPullbackTrendLong.on_bar(stub, _market_bar(191.0, 189.0, 190.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_pullback_trail_exit_goes_through_latch_without_reentry():
    # Pullback entry state with trail above the bar low: trail exit closes via the latch and
    # a same-bar pullback cross is not re-entered.
    stub, calls, _ = _bar_stub(long=True, kind="pullback", trail=99.5,
                               emas=(101.0, 99.0, 99.0, 99.0),
                               prev={"close": 98.0, "ema8": 99.0, "ema12": 99.0,
                                     "ema24": 99.0, "ema72": 99.0})
    EmaStackPullbackTrendLong.on_bar(stub, _market_bar(100.5, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_initial_entry_ema_cross_exit_goes_through_latch():
    stub, calls, _ = _bar_stub(long=True, kind="initial", emas=(100.0, 99.0, 100.0, 90.0),
                               prev={"close": 100.0, "ema8": 100.0, "ema12": 100.0,
                                     "ema24": 99.0, "ema72": 90.0})
    EmaStackPullbackTrendLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_entry_only_when_flat_and_uses_managed_sizing():
    cross = dict(emas=(99.0, 99.0, 99.0, 99.0),
                 prev={"close": 98.0, "ema8": 99.0, "ema12": 99.0, "ema24": 99.0, "ema72": 99.0})
    stub, calls, _ = _bar_stub(**cross)
    EmaStackPullbackTrendLong.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("size", 100.0)] and stub._entry_kind is None
    stub2, calls2, _ = _bar_stub(pending=True, **cross)
    EmaStackPullbackTrendLong.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    assert calls2 == []


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    EmaStackPullbackTrendLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and calls == [("cancel", INSTRUMENT)]
    stub._has_pending = lambda: False
    EmaStackPullbackTrendLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaStackPullbackTrendLong(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
