import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.weekend_volatility_trading import (
    WeekendVolatilityTradingStrategy,
    WeekendVolatilityTradingStrategyConfig,
)
from strategies.weekend_volatility_trading.strategy import (
    _entry_side,
    _profit_target_reached,
)


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str(
            "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )

    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = WeekendVolatilityTradingStrategyConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            leverage=1.0,
            order_fraction=0.03,
            profit_taking_percent_threshold=0.03,
            deviation_threshold=0.045,
            initial_capital=50_000.0,
            warmup_days=7,
        )
        self.assertEqual(config.leverage, 1.0)
        self.assertEqual(config.profit_taking_percent_threshold, 0.03)
        self.assertEqual(config.deviation_threshold, 0.045)
        self.assertEqual(config.initial_capital, 50_000.0)

    def test_weekend_signal_preserves_direction_and_strict_thresholds(self) -> None:
        values = {"friday_close": 100.0, "deviation_threshold": 0.045}
        self.assertEqual(
            _entry_side(weekday=5, close=104.51, **values),
            OrderSide.SELL,
        )
        self.assertEqual(
            _entry_side(weekday=6, close=95.49, **values),
            OrderSide.BUY,
        )
        self.assertIsNone(_entry_side(weekday=5, close=104.5, **values))
        self.assertIsNone(_entry_side(weekday=6, close=95.5, **values))
        self.assertIsNone(_entry_side(weekday=0, close=110.0, **values))

    def test_signal_requires_a_recorded_friday_close(self) -> None:
        self.assertIsNone(
            _entry_side(
                weekday=5,
                close=110.0,
                friday_close=None,
                deviation_threshold=0.045,
            ),
        )

    def test_profit_target_uses_strict_initial_capital_ratio(self) -> None:
        values = {
            "initial_capital": 50_000.0,
            "profit_taking_percent_threshold": 0.03,
        }
        self.assertFalse(_profit_target_reached(open_profit=1_500.0, **values))
        self.assertTrue(_profit_target_reached(open_profit=1_500.01, **values))
        self.assertFalse(_profit_target_reached(open_profit=None, **values))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = WeekendVolatilityTradingStrategyConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        venue = payload["backtest"]["venues"]["BINANCE"]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertGreaterEqual(config.warmup_days, 7)

    def test_package_exports_only_one_concrete_pair(self) -> None:
        import strategies.weekend_volatility_trading as package

        self.assertEqual(
            package.__all__,
            [
                "WeekendVolatilityTradingStrategy",
                "WeekendVolatilityTradingStrategyConfig",
            ],
        )
        self.assertTrue(issubclass(WeekendVolatilityTradingStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(WeekendVolatilityTradingStrategy, Strategy))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.weekend_volatility_trading import strategy as _module
from strategies.weekend_volatility_trading.strategy import WeekendVolatilityTradingStrategy as _Strategy
from strategies.weekend_volatility_trading.strategy import WeekendVolatilityTradingStrategyConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "weekend-volatility-trading"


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
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"deviation_threshold": 1.0},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: fixed 1 ETH at median close 1860.175 over 2026-05-22..2026-08-20, 50000 x leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1860.175 / 50000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- weekend entries, stop, restart and latch behaviour ---------------------------

from datetime import datetime as _dt, timezone as _tz

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]
_DEV = _v3_preset()["strategy"]["deviation_threshold"]
_SAT = int(_dt(2026, 5, 23, 12, tzinfo=_tz.utc).timestamp() * 1_000_000_000)
_MON = int(_dt(2026, 5, 25, 12, tzinfo=_tz.utc).timestamp() * 1_000_000_000)


def _mbar(high=101.0, low=99.0, close=100.0, ts=_SAT):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, qty=1.5, profit=0.0):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), _friday_close=100.0,
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=_PCT,
                   deviation_threshold=_DEV, initial_capital=50000.0, profit_taking_percent_threshold=0.5),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      unrealized_pnl=lambda i: _NS(as_double=lambda: profit)),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False,
        _has_pending_orders=lambda: live["pending"],
        _qty=lambda price: qty,
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"], order["quantity"])),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit", "_try_entry", "_record_friday_close",
                 "_profit_target_reached"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_weekend_deviation_enters_sized_long_and_short():
    stub, calls, _ = _stub()
    _Strategy.on_bar(stub, _mbar(close=100.0 * (1 - _DEV) - 0.01, low=90.0))
    assert calls == [("submit", _Side.BUY, 1.5)]
    stub, calls, _ = _stub()
    _Strategy.on_bar(stub, _mbar(close=100.0 * (1 + _DEV) + 0.01, high=110.0))
    assert calls == [("submit", _Side.SELL, 1.5)]


def test_sizing_rejection_submits_nothing():
    stub, calls, _ = _stub(qty=None)
    _Strategy.on_bar(stub, _mbar(close=100.0 * (1 - _DEV) - 0.01, low=90.0))
    assert calls == []


def test_open_position_never_adds_on_weekend_signal():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(close=100.0 * (1 - _DEV) - 0.01, low=99.0))
    assert calls == []


def test_monday_closes_reduce_only():
    stub, calls, _ = _stub(short=True)
    _Strategy.on_bar(stub, _mbar(ts=_MON))
    assert calls == [("close", True)]


def test_long_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    _Strategy.on_bar(stub, _mbar(close=100.0 * (1 - _DEV) - 0.01, low=90.0))
    assert stub._exit_pending and not [c for c in calls if c[0] == "submit"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not [c for c in calls if c[0] == "submit"]


def test_short_stop_uses_high_against_actual_fill():
    stub, calls, _ = _stub(short=True)
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT - 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
