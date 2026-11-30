import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from pathlib import Path as _StrategiesPath
from strategies.ppo_bull_bear_divergence import PpoBullBearDivergence
from strategies.ppo_bull_bear_divergence import PpoBullBearDivergenceConfig
from strategies.ppo_bull_bear_divergence.strategy import PpoDivergenceDetector


class PpoBullBearDivergenceTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertEqual(
            __import__("strategies.ppo_bull_bear_divergence", fromlist=["__all__"]).__all__,
            ["PpoBullBearDivergence", "PpoBullBearDivergenceConfig"],
        )
        self.assertTrue(issubclass(PpoBullBearDivergenceConfig, StrategyConfig))
        self.assertTrue(issubclass(PpoBullBearDivergence, Strategy))

    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = PpoBullBearDivergenceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertTrue(config.long_term_div)
        self.assertEqual(config.div_lookback_period, 55)
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.smoother, 2)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertGreaterEqual(strategy["warmup_days"], strategy["div_lookback_period"])
        PpoBullBearDivergenceConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            long_term_div=strategy["long_term_div"],
            div_lookback_period=strategy["div_lookback_period"],
            fast_length=strategy["fast_length"],
            slow_length=strategy["slow_length"],
            signal_length=strategy["signal_length"],
            smoother=strategy["smoother"],
            order_fraction=strategy["order_fraction"],
            warmup_days=strategy["warmup_days"],
        )

    def test_price_pivots_preserve_single_and_plateau_shapes(self) -> None:
        detector = PpoDivergenceDetector(3, 2, 3, 1, 1, True)
        detector.update(10.0, 10.0, 8.0)
        detector.update(9.0, 12.0, 5.0)
        signal = detector.update(11.0, 11.0, 7.0)
        self.assertTrue(detector._is_price_minimum())
        self.assertTrue(detector._is_price_maximum())
        self.assertIsInstance(signal.bullish, bool)

        plateau = PpoDivergenceDetector(3, 2, 3, 1, 1, False)
        for low in (8.0, 5.0, 5.0, 7.0):
            plateau.update(10.0, 10.0, low)
        self.assertTrue(plateau._is_price_minimum())

    def test_oscillator_pivots_drive_source_exit_flags(self) -> None:
        detector = PpoDivergenceDetector(2, 1, 3, 1, 1, False)
        first = detector.update(10.0, 10.0, 9.0)
        second = detector.update(12.0, 12.0, 11.0)
        third = detector.update(11.0, 11.0, 10.0)
        self.assertFalse(first.oscillator_maximum)
        self.assertFalse(second.oscillator_maximum)
        self.assertTrue(third.oscillator_maximum)

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("ppo_bull_bear_divergence", strategies_root=_StrategiesPath(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, PpoBullBearDivergence)
        self.assertIs(descriptor.config_cls, PpoBullBearDivergenceConfig)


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

from strategies.ppo_bull_bear_divergence import strategy as strategy_module  # noqa: E402
from strategies.ppo_bull_bear_divergence.strategy import PpoBullBearDivergence as _V3Strategy  # noqa: E402
from strategies.ppo_bull_bear_divergence.strategy import PpoBullBearDivergenceConfig as _V3Config  # noqa: E402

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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.6394)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


INSTRUMENT_ID = _InstrumentId.from_str(_preset()["strategy"]["instrument_id"])
BAR = _BarType.from_str(_preset()["strategy"]["bar_type"])
STOP = 10.0
LOW_BREACH = 100.0 * (1 - STOP / 100.0)
HIGH_BREACH = 100.0 * (1 + STOP / 100.0)


def _signal(**flags):
    base = dict(bullish=False, bearish=False, oscillator_maximum=False, oscillator_minimum=False)
    base.update(flags)
    return SimpleNamespace(**base)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, bar_type=BAR, stop_loss_pct=STOP),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _update_detector=lambda bar: signal or _signal(),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls, state


def test_v3_bearish_divergence_opens_short_through_sizing_when_flat():
    stub, calls, _ = _bar_stub(signal=_signal(bearish=True))
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _OrderSide.SELL, 100.0)]


def test_v3_opposite_divergence_only_closes_reduce_only():
    stub, calls, _ = _bar_stub(short=True, signal=_signal(bullish=True))
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT_ID, True)]


def test_v3_short_stop_uses_actual_average_entry_at_exact_boundary():
    stub, calls, _ = _bar_stub(short=True)
    _V3Strategy.on_bar(stub, _market_bar(HIGH_BREACH - 0.01, 99.0, 100.0))
    assert calls == []
    _V3Strategy.on_bar(stub, _market_bar(HIGH_BREACH, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True


def test_v3_restart_without_local_state_rebuilds_stop_from_avg_px_open():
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
    stub, calls, _ = _bar_stub(pending=True, signal=_signal(bullish=True))
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
