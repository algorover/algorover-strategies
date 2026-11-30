import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_period_ma_rsi_volume_trend import DualPeriodMaRsiVolumeTrendStrategy
from strategies.dual_period_ma_rsi_volume_trend import DualPeriodMaRsiVolumeTrendStrategyConfig
from strategies.dual_period_ma_rsi_volume_trend.strategy import crossed_below
from strategies.dual_period_ma_rsi_volume_trend.strategy import rolling_sma
from strategies.dual_period_ma_rsi_volume_trend.strategy import source_signals


class DualPeriodMaRsiVolumeTrendStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__("strategies.dual_period_ma_rsi_volume_trend", fromlist=["__all__"])
        self.assertEqual(
            package.__all__,
            ["DualPeriodMaRsiVolumeTrendStrategy", "DualPeriodMaRsiVolumeTrendStrategyConfig"],
        )
        self.assertTrue(issubclass(DualPeriodMaRsiVolumeTrendStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(DualPeriodMaRsiVolumeTrendStrategy, Strategy))
        descriptor = resolve_strategy(
            "dual_period_ma_rsi_volume_trend",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualPeriodMaRsiVolumeTrendStrategy)
        self.assertIs(descriptor.config_cls, DualPeriodMaRsiVolumeTrendStrategyConfig)

    def test_explicit_source_defaults_construct(self) -> None:
        config = DualPeriodMaRsiVolumeTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            short_ma_period=21,
            long_ma_period=55,
            rsi_period=13,
            rsi_average_period=13,
            volume_ma_period=21,
            warmup_days=55,
        )
        self.assertIsInstance(DualPeriodMaRsiVolumeTrendStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualPeriodMaRsiVolumeTrendStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.long_ma_period)
        self.assertGreater(config.order_fraction, 0.0)

    def test_entry_requires_all_three_source_filters(self) -> None:
        common = {
            "close": 102.0,
            "short_ma": 100.0,
            "long_ma": 98.0,
            "previous_close": 101.0,
            "previous_long_ma": 97.0,
            "rsi": 55.0,
            "rsi_average": 50.0,
            "previous_rsi": 52.0,
            "previous_rsi_average": 49.0,
            "volume": 1200.0,
            "volume_average": 1000.0,
        }
        self.assertEqual(source_signals(**common), (True, False))
        for key, value in (("close", 99.0), ("rsi", 49.0), ("volume", 900.0)):
            values = dict(common)
            values[key] = value
            self.assertFalse(source_signals(**values)[0])

    def test_exit_uses_close_or_rsi_crossunder(self) -> None:
        self.assertTrue(crossed_below(101.0, 100.0, 99.0, 100.0))
        self.assertFalse(crossed_below(99.0, 100.0, 98.0, 100.0))
        close_exit = source_signals(
            close=99.0,
            short_ma=101.0,
            long_ma=100.0,
            previous_close=101.0,
            previous_long_ma=100.0,
            rsi=55.0,
            rsi_average=50.0,
            previous_rsi=54.0,
            previous_rsi_average=50.0,
            volume=900.0,
            volume_average=1000.0,
        )
        rsi_exit = source_signals(
            close=102.0,
            short_ma=100.0,
            long_ma=98.0,
            previous_close=101.0,
            previous_long_ma=98.0,
            rsi=49.0,
            rsi_average=50.0,
            previous_rsi=51.0,
            previous_rsi_average=50.0,
            volume=1200.0,
            volume_average=1000.0,
        )
        self.assertEqual(close_exit, (False, True))
        self.assertEqual(rsi_exit, (False, True))

    def test_sma_readiness(self) -> None:
        self.assertIsNone(rolling_sma([1.0, 2.0], 3))
        self.assertEqual(rolling_sma([1.0, 2.0, 3.0], 3), 2.0)



import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_period_ma_rsi_volume_trend import strategy as strategy_module


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
S = DualPeriodMaRsiVolumeTrendStrategy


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
        result = S._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    return DualPeriodMaRsiVolumeTrendStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = S(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Legacy 1 ETH at the 1860.175 median benchmark-window close over 10000 x 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.186)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "ETHUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "signals": signals, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_blocked=False,
        _update_signal_state=lambda bar: state["signals"],
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls, state


def _market_bar(low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_entry_only_when_flat_without_pending():
    stub, calls, state = _bar_stub(signals=(True, False))
    S.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub, calls, _ = _bar_stub(signals=(True, False), pending=True)
    S.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []


def test_holding_long_does_not_add_exposure_and_exits_reduce_only():
    stub, calls, state = _bar_stub(long=True, signals=(True, False))
    S.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []
    state["signals"] = (False, True)
    S.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_stop_latches_and_blocks_reentry_until_condition_resets():
    stub, calls, state = _bar_stub(long=True, signals=(True, False), avg_px_open=100.0)
    S.on_bar(stub, _market_bar(90.01, 95.0))
    assert calls == []
    S.on_bar(stub, _market_bar(90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending and stub._entry_blocked
    state["pending"] = True
    state.update(positions=[], long=False)
    S.on_bar(stub, _market_bar(90.0, 95.0))
    assert stub._exit_pending
    state["pending"] = False
    S.on_bar(stub, _market_bar(90.0, 95.0))
    assert not stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["signals"] = (False, False)
    S.on_bar(stub, _market_bar(90.0, 95.0))
    state["signals"] = (True, False)
    S.on_bar(stub, _market_bar(90.0, 96.0))
    assert calls[-1] == ("enter", 96.0)


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signals=(True, False))
    S.on_bar(stub, _market_bar(99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
