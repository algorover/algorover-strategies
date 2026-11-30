import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
import strategies.multi_period_rsi_signal_line_crossover_trend_following as package
from strategies.multi_period_rsi_signal_line_crossover_trend_following import (
    MultiPeriodRsiSignalLineCrossoverTrendFollowing,
    MultiPeriodRsiSignalLineCrossoverTrendFollowingConfig,
)
from strategies.multi_period_rsi_signal_line_crossover_trend_following.strategy import (
    _MovingAverage,
    _UltimateRsi,
    signal_from_values,
)


class PackageTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            package.__all__,
            [
                "MultiPeriodRsiSignalLineCrossoverTrendFollowing",
                "MultiPeriodRsiSignalLineCrossoverTrendFollowingConfig",
            ],
        )
        self.assertIsNotNone(
            resolve_strategy(
            "multi_period_rsi_signal_line_crossover_trend_following", strategies_root=Path(__file__).resolve().parents[2],
        )
        )

    def test_source_defaults_construct_explicitly(self) -> None:
        config = MultiPeriodRsiSignalLineCrossoverTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            length=14,
            method="RMA",
            smooth=14,
            signal_method="EMA",
            order_fraction=1.0,
            warmup_days=14,
        )
        strategy = MultiPeriodRsiSignalLineCrossoverTrendFollowing(config)
        self.assertEqual(int(strategy.config.length), 14)
        self.assertEqual(strategy.config.method, "RMA")
        self.assertEqual(int(strategy.config.smooth), 14)
        self.assertEqual(strategy.config.signal_method, "EMA")

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = MultiPeriodRsiSignalLineCrossoverTrendFollowingConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertGreaterEqual(int(config.warmup_days) * 6, int(config.length))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(bar_type))

    def test_signal_direction_and_midpoint_filters_match_source(self) -> None:
        self.assertEqual(signal_from_values(40.0, 41.0, 42.0, 41.0), OrderSide.BUY)
        self.assertEqual(signal_from_values(60.0, 59.0, 58.0, 59.0), OrderSide.SELL)
        self.assertIsNone(signal_from_values(49.0, 50.0, 51.0, 50.0))
        self.assertIsNone(signal_from_values(51.0, 50.0, 49.0, 50.0))

    def test_moving_average_variants(self) -> None:
        ema = _MovingAverage(3, "EMA")
        self.assertEqual([ema.update(value) for value in (1.0, 2.0, 3.0)], [1.0, 1.5, 2.25])
        rma = _MovingAverage(3, "RMA")
        self.assertEqual([rma.update(value) for value in (1.0, 2.0, 3.0)], [None, None, 2.0])
        sma = _MovingAverage(3, "SMA")
        self.assertEqual([sma.update(value) for value in (1.0, 2.0, 3.0)], [None, None, 2.0])
        tma = _MovingAverage(2, "TMA")
        self.assertEqual([tma.update(value) for value in (1.0, 2.0, 3.0)], [None, None, 2.0])

    def test_augmented_rsi_uses_range_break_direction(self) -> None:
        indicator = _UltimateRsi(2, "SMA", 1, "SMA")
        values = [indicator.update(value) for value in (10.0, 11.0, 12.0, 11.0)]
        self.assertEqual(values[:2], [None, None])
        self.assertEqual(values[2], (100.0, 100.0))
        self.assertEqual(values[3], (50.0, 50.0))

    def test_invalid_method_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Moving-average method"):
            MultiPeriodRsiSignalLineCrossoverTrendFollowing(
                MultiPeriodRsiSignalLineCrossoverTrendFollowingConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"
                    ),
                    method="WMA",
                )
            )


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.multi_period_rsi_signal_line_crossover_trend_following import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MultiPeriodRsiSignalLineCrossoverTrendFollowing
CONFIG_CLS = strategy_module.MultiPeriodRsiSignalLineCrossoverTrendFollowingConfig
SIZE_METHOD = "_qty"
SLUG = "multi-period-rsi-signal-line-crossover-trend-following"
LEGACY_NOTIONAL = 1.0
INVALID = [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.9},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05},
           {"stop_loss_pct": 100.0}]
STOP_PARAMS = ["stop_loss_pct"]
SIGNAL_ATTR = "_advance"
LONG_SIG = OrderSide.BUY
SHORT_SIG = OrderSide.SELL
NONE_SIG = None
STOP_CFG = {"stop_loss_pct": 5.0}
STOP_PCT = 5.0
EXTRA_BOUND = []
EXTRA_STUB = {}

# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds





# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------
# Requires LONG_SIG / SHORT_SIG / NONE_SIG (values returned by the stubbed signal method
# SIGNAL_ATTR), STOP_CFG (config attributes used by the risk exit) and STOP_PCT.

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_avg_entry", "_stage"] + EXTRA_BOUND


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, ts_event=10**19,
                           open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


def _bar_stub(*, long=False, short=False, pending=False, signal=NONE_SIG, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, **STOP_CFG),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    setattr(stub, SIGNAL_ATTR, lambda *a, **k: signal)
    for key, value in EXTRA_STUB.items():
        setattr(stub, key, value)
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    if SHORT_SIG is not None:
        stub, calls, _ = _bar_stub(signal=SHORT_SIG)
        Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
        assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    if SHORT_SIG is None:
        pytest.skip("long-only source has no reversal")
    stub, calls, st = _bar_stub(short=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("close", True)] and stub._deferred_entry == (OrderSide.BUY, 100.0)
    st["positions"], st["short"] = [], False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    if SHORT_SIG is None:
        pytest.skip("long-only source has no reversal")
    stub, calls, _ = _bar_stub(long=True, signal=SHORT_SIG)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    _closed(stub)
    assert not _entries(calls)
    stub2, calls2, st2 = _bar_stub(long=True, signal=SHORT_SIG)
    Strategy.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    st2["positions"], st2["long"] = [], False
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not _entries(calls2)


def test_percent_stop_uses_actual_average_entry_and_latches_without_entry():
    if STOP_PCT is None:
        pytest.skip("bracket stop covered by package-specific tests")
    lower = 100.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower + 0.01, lower + 1.0))
    assert ("cancel",) not in calls and ("close", True) not in calls
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower, lower + 1.0))  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    if SHORT_SIG is not None:
        upper = 100.0 * (100.0 + STOP_PCT) / 100.0
        stub, calls, _ = _bar_stub(short=True, signal=SHORT_SIG, avg_px_open=100.0)
        Strategy.on_bar(stub, _market_bar(upper, 100.0, upper - 1.0))
        assert calls == [("cancel",), ("close", True)] and not _entries(calls)


def test_restart_stop_rebuilt_from_average_entry_without_strategy_state():
    if STOP_PCT is None:
        pytest.skip("bracket stop rebuild covered by package-specific tests")
    lower = 200.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(201.0, lower + 0.5, 200.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(201.0, lower, 200.0))
    assert calls[:2] == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _entries(calls)


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signal=LONG_SIG)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure_and_pending_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
    stub, calls, _ = _bar_stub(pending=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
