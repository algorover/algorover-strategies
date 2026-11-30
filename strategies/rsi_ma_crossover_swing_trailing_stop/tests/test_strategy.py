import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_ma_crossover_swing_trailing_stop import RsiMaCrossoverSwingTrailingStop
from strategies.rsi_ma_crossover_swing_trailing_stop import RsiMaCrossoverSwingTrailingStopConfig
from strategies.rsi_ma_crossover_swing_trailing_stop.strategy import crossover_signals
from strategies.rsi_ma_crossover_swing_trailing_stop.strategy import source_trade_decision


class RsiMaCrossoverSwingTrailingStopTest(unittest.TestCase):
    def test_package_exports_one_strategy_pair_and_discovers(self) -> None:
        package = __import__(
            "strategies.rsi_ma_crossover_swing_trailing_stop",
            fromlist=["__all__"],
        )
        self.assertEqual(
            package.__all__,
            [
                "RsiMaCrossoverSwingTrailingStop",
                "RsiMaCrossoverSwingTrailingStopConfig",
            ],
        )
        self.assertTrue(issubclass(RsiMaCrossoverSwingTrailingStopConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiMaCrossoverSwingTrailingStop, Strategy))
        descriptor = resolve_strategy(
            "rsi_ma_crossover_swing_trailing_stop",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiMaCrossoverSwingTrailingStop)
        self.assertIs(descriptor.config_cls, RsiMaCrossoverSwingTrailingStopConfig)

    def test_explicit_fmz_defaults_construct(self) -> None:
        config = RsiMaCrossoverSwingTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            rsi_length=14,
            ma_length=14,
            ma_type="SMA",
            sl_pct=1.5,
            tp_pct=2.5,
            trail_points=10.0,
        )
        self.assertIsInstance(RsiMaCrossoverSwingTrailingStop(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = RsiMaCrossoverSwingTrailingStopConfig(**values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.rsi_length, 0)
        self.assertGreater(config.ma_length, 0)

    def test_crossover_direction_matches_source(self) -> None:
        self.assertEqual(crossover_signals(49.0, 50.0, 51.0, 50.0), (True, False))
        self.assertEqual(crossover_signals(51.0, 50.0, 49.0, 50.0), (False, True))
        self.assertEqual(crossover_signals(None, None, 51.0, 50.0), (False, False))

    def test_long_exit_priority_and_loss_count_match_source(self) -> None:
        decision = source_trade_decision(
            direction=1,
            entry_price=100.0,
            close_price=101.0,
            trail_high=112.0,
            trail_low=None,
            long_signal=False,
            short_signal=True,
            loss_count=0,
            sl_pct=1.5,
            tp_pct=2.5,
            trail_points=10.0,
        )
        self.assertEqual(decision[:3], (0, "TRAIL", 1))
        reversal = source_trade_decision(
            direction=1,
            entry_price=100.0,
            close_price=101.0,
            trail_high=101.0,
            trail_low=None,
            long_signal=False,
            short_signal=True,
            loss_count=1,
            sl_pct=1.5,
            tp_pct=2.5,
            trail_points=10.0,
        )
        self.assertEqual(reversal[:3], (0, "REVERSAL", 1))

    def test_short_fixed_exits_and_loss_gate_match_source(self) -> None:
        take_profit = source_trade_decision(
            direction=-1,
            entry_price=100.0,
            close_price=97.5,
            trail_high=None,
            trail_low=97.5,
            long_signal=False,
            short_signal=False,
            loss_count=0,
            sl_pct=1.5,
            tp_pct=2.5,
            trail_points=10.0,
        )
        self.assertEqual(take_profit[:3], (0, "TP", 0))
        blocked_entry = source_trade_decision(
            direction=0,
            entry_price=0.0,
            close_price=100.0,
            trail_high=None,
            trail_low=None,
            long_signal=True,
            short_signal=False,
            loss_count=2,
            sl_pct=1.5,
            tp_pct=2.5,
            trail_points=10.0,
        )
        self.assertEqual(blocked_entry[:3], (0, "", 2))

    def test_marketplace_declares_version(self) -> None:
        package_path = Path(__file__).parents[1]
        marketplace = json.loads((package_path / "marketplace.json").read_text(encoding="utf-8"))
        self.assertTrue(marketplace["version"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.rsi_ma_crossover_swing_trailing_stop import strategy as strategy_module  # noqa: E402
from strategies.rsi_ma_crossover_swing_trailing_stop.strategy import RsiMaCrossoverSwingTrailingStop, RsiMaCrossoverSwingTrailingStopConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiMaCrossoverSwingTrailingStop._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    return RsiMaCrossoverSwingTrailingStopConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"sl_pct": 0.05},
    {"sl_pct": 100.0},
    {"ma_type": "WMA"},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiMaCrossoverSwingTrailingStop(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiMaCrossoverSwingTrailingStop(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.75)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["sl_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_package_discovery_resolves_strategy():
    descriptor = resolve_strategy("rsi_ma_crossover_swing_trailing_stop", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is RsiMaCrossoverSwingTrailingStop
    assert descriptor.config_cls is RsiMaCrossoverSwingTrailingStopConfig


def _swing_stub(*, long=False, short=False, pending=False, signals=(False, False), entry=0.0,
                avg_px_open=100.0, open_positions=None, loss_count=0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, sl_pct=1.5, tp_pct=2.5, trail_points=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_price=entry, _trail_high=None, _trail_low=None, _loss_count=loss_count,
        _signals=lambda close: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_trade", "_rebuild_entry", "_clear_trade_state", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(RsiMaCrossoverSwingTrailingStop, name), stub))
    return stub, calls, state


def _swing_bar(close, ts_event=0):
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, high=value(close), low=value(close), close=value(close),
                           open=value(close), ts_event=ts_event)


def test_flat_crossover_enters_through_sizing_path_and_records_entry():
    stub, calls, _ = _swing_stub(signals=(True, False))
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._entry_price == 100.0
    stub, calls, _ = _swing_stub(signals=(False, True))
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_source_stop_closes_reduce_only_latches_and_counts_loss():
    stub, calls, _ = _swing_stub(long=True, entry=100.0)
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(98.6))
    assert calls == []
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(98.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._loss_count == 1 and stub._entry_price == 0.0


def test_reversal_signal_only_closes_on_that_bar():
    stub, calls, _ = _swing_stub(long=True, entry=100.0, signals=(False, True))
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(100.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_rebuilds_entry_from_average_fill_then_applies_source_stop():
    stub, calls, _ = _swing_stub(short=True, entry=0.0, avg_px_open=200.0)
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(201.0))
    assert calls == [] and stub._entry_price == 200.0
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(203.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _swing_stub(long=True, entry=0.0, open_positions=[])
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _swing_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_two_losses_block_new_entries_like_the_source():
    stub, calls, _ = _swing_stub(signals=(True, False), loss_count=2)
    RsiMaCrossoverSwingTrailingStop.on_bar(stub, _swing_bar(100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
