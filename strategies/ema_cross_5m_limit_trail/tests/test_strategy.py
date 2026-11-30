import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import pytest
from nautilus_trader.model.enums import OrderSide
from strategies.ema_cross_5m_limit_trail import strategy as strategy_module
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_5m_limit_trail import EmaCross5mLimitTrail, EmaCross5mLimitTrailConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
        self.strategy = EmaCross5mLimitTrail(
            EmaCross5mLimitTrailConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
                fast_ema_length=5,
                slow_ema_length=10,
                ema_filter_length=10,
            ),
        )

    def test_config_constructs(self) -> None:
        self.assertEqual(self.strategy.config.trail_behind_pct, 0.01)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(120):
            close += 0.05 if index % 3 else -0.02
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=True)
            if index >= 10:
                self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = EmaCross5mLimitTrail._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaCross5mLimitTrailConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaCross5mLimitTrail(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None, entry=0.0, prev_close=100.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=0.02, take_profit_pct=0.02,
                               start_trailing_after_pct=0.01, trail_behind_pct=0.01,
                               use_ema_filter=False, long_limit_lookback=3,
                               short_limit_lookback=3),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_price=entry, _bars_in_trade=0, _run_extreme=entry,
        _prev_close=prev_close, _lows=[98.0, 99.0, 97.0], _highs=[101.0, 102.0, 103.0],
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_restore_entry", "_latch_exit", "_exit_hit", "_trail_stop", "_take_profit",
                 "_reset_trade_state"):
        setattr(stub, name, MethodType(getattr(EmaCross5mLimitTrail, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_cross_with_limit_touch_enters_market_at_close():
    stub, calls, _ = _bar_stub(signals=(True, False, 1.0, 0.9))
    EmaCross5mLimitTrail.on_bar(stub, _market_bar(100.0, 96.5, 99.0))
    assert calls == [("enter", OrderSide.BUY, 99.0)]


def test_no_entry_while_in_position_or_pending():
    stub, calls, _ = _bar_stub(long=True, entry=100.0, signals=(True, False, 1.0, 0.9))
    EmaCross5mLimitTrail.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == []
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False, 1.0, 0.9))
    EmaCross5mLimitTrail.on_bar(stub, _market_bar(100.0, 96.5, 99.0))
    assert calls == []


def test_recorded_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, entry=100.0, signals=(True, False, 1.0, 0.9))
    EmaCross5mLimitTrail.on_bar(stub, _market_bar(100.0, 98.0, 98.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_entry_from_average_fill():
    stub, calls, _ = _bar_stub(short=True, entry=0.0, avg_px_open=100.0)
    EmaCross5mLimitTrail.on_bar(stub, _market_bar(101.9, 99.0, 100.0))
    assert calls == [] and stub._entry_price == 100.0
    EmaCross5mLimitTrail.on_bar(stub, _market_bar(102.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    EmaCross5mLimitTrail.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False, 1.0, 0.9))
    stub._exit_pending = True
    EmaCross5mLimitTrail.on_bar(stub, _market_bar(100.0, 96.5, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    EmaCross5mLimitTrail.on_bar(stub, _market_bar(100.0, 96.5, 99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 99.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.0005},
    {"stop_loss_pct": 1.0},
    {"trail_behind_pct": 0.00001},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaCross5mLimitTrail(_config(**overrides))

if __name__ == "__main__":
    unittest.main()
