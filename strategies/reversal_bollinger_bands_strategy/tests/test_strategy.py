import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.reversal_bollinger_bands_strategy import ReversalBollingerBandsStrategy
from strategies.reversal_bollinger_bands_strategy import ReversalBollingerBandsStrategyConfig
from strategies.reversal_bollinger_bands_strategy.strategy import bollinger_bands
from strategies.reversal_bollinger_bands_strategy.strategy import bracket_levels
from strategies.reversal_bollinger_bands_strategy.strategy import reversal_signal


class ReversalBollingerBandsStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = ReversalBollingerBandsStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            bollinger_period=20,
            bollinger_stddev=2.0,
            exit_lookback=10,
            warmup_days=5,
        )
        strategy = ReversalBollingerBandsStrategy(config)
        self.assertEqual(strategy.config.bollinger_period, 20)
        self.assertEqual(strategy.config.bollinger_stddev, 2.0)
        self.assertEqual(strategy.config.exit_lookback, 10)

    def test_bands_use_population_standard_deviation(self) -> None:
        self.assertEqual(bollinger_bands([1.0, 2.0, 3.0], 4, 2.0), None)
        basis, upper, lower = bollinger_bands([1.0, 2.0, 3.0, 4.0], 4, 2.0)
        self.assertAlmostEqual(basis, 2.5)
        self.assertAlmostEqual(upper, 4.7360679775)
        self.assertAlmostEqual(lower, 0.2639320225)

    def test_signal_preserves_mixed_short_band_indexing(self) -> None:
        self.assertEqual(reversal_signal(8.0, 8.5, 9.0, 11.0, 12.0), 1)
        self.assertEqual(reversal_signal(12.0, 11.5, 9.0, 11.0, 11.4), -1)
        self.assertEqual(reversal_signal(12.0, 11.5, 9.0, 11.0, 11.6), 0)

    def test_brackets_reverse_for_short_positions(self) -> None:
        highs = [10.0, 12.0, 11.0]
        lows = [8.0, 9.0, 7.0]
        self.assertEqual(bracket_levels(highs, lows, 3, 1), (7.0, 12.0))
        self.assertEqual(bracket_levels(highs, lows, 3, -1), (12.0, 7.0))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = ReversalBollingerBandsStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            bollinger_period=strategy_values["bollinger_period"],
            bollinger_stddev=strategy_values["bollinger_stddev"],
            exit_lookback=strategy_values["exit_lookback"],
            initial_capital=strategy_values["initial_capital"],
            order_fraction=strategy_values["order_fraction"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.bollinger_period * 4)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "reversal_bollinger_bands_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, ReversalBollingerBandsStrategy)
        self.assertIs(descriptor.config_cls, ReversalBollingerBandsStrategyConfig)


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
from strategies.reversal_bollinger_bands_strategy import strategy as strategy_module  # noqa: E402
from strategies.reversal_bollinger_bands_strategy.strategy import ReversalBollingerBandsStrategy, ReversalBollingerBandsStrategyConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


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
        result = ReversalBollingerBandsStrategy._quantity(stub, 100.0)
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
    return ReversalBollingerBandsStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        ReversalBollingerBandsStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = ReversalBollingerBandsStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Fixed 1.0 HYPE at the median benchmark-window close 61.133 (Binance 1d, 2026-05-22..2026-08-20).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(
        1.0 * 61.133 / strategy.config.initial_capital, rel=0.001)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_package_discovery_resolves_strategy():
    descriptor = resolve_strategy("reversal_bollinger_bands_strategy", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is ReversalBollingerBandsStrategy
    assert descriptor.config_cls is ReversalBollingerBandsStrategyConfig


def _stub(*, long=False, short=False, pending=False, signal=0, levels=(None, None)):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions, "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, exit_lookback=3),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _highs=[104.0, 103.0, 102.0], _lows=[98.0, 97.0, 99.0],
        _stop_price=levels[0], _take_profit_price=levels[1],
        _pending_entry=None, _exit_pending=False, _stopping=False,
        _append_bar=lambda bar: (100.0, 105.0, 95.0),
        _current_signal=lambda bands: signal,
        _remember_bar=lambda bar, bands: None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open_position=lambda sig, stop, take, price: calls.append(("enter", sig, stop, take, price)),
    )
    for name in ("_exit_triggered", "_close_position", "_clear_levels", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(ReversalBollingerBandsStrategy, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close))


CLOSED = SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_signal_enters_through_sizing_path_with_window_levels():
    stub, calls, _ = _stub(signal=1)
    ReversalBollingerBandsStrategy.on_bar(stub, _bar(101.0, 99.5, 100.0))
    assert calls == [("enter", 1, 97.0, 104.0, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(long=True, signal=-1, levels=(90.0, 120.0))
    ReversalBollingerBandsStrategy.on_bar(stub, _bar(101.0, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._stop_price is None
    state.update(positions=[], long=False)
    ReversalBollingerBandsStrategy.on_position_closed(stub, CLOSED)
    assert calls[-1] == ("enter", -1, 104.0, 97.0, 100.0)
    assert stub._pending_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True, signal=-1, levels=(90.0, 120.0))
    ReversalBollingerBandsStrategy.on_bar(stub, _bar(101.0, 99.5, 100.0))
    ReversalBollingerBandsStrategy.on_position_closed(stub, CLOSED)
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(long=True, signal=-1, levels=(90.0, 120.0))
    ReversalBollingerBandsStrategy.on_bar(stub2, _bar(101.0, 99.5, 100.0))
    state2.update(positions=[], long=False, pending=True)
    ReversalBollingerBandsStrategy.on_position_closed(stub2, CLOSED)
    assert not [c for c in calls2 if c[0] == "enter"]


def test_same_side_signal_refreshes_levels_without_entry():
    stub, calls, _ = _stub(long=True, signal=1, levels=(90.0, 120.0))
    ReversalBollingerBandsStrategy.on_bar(stub, _bar(101.0, 99.5, 100.0))
    assert calls == [] and (stub._stop_price, stub._take_profit_price) == (97.0, 104.0)


def test_window_stop_triggers_reduce_only_close_and_latch_without_entry():
    stub, calls, _ = _stub(short=True, levels=(103.0, 90.0))
    ReversalBollingerBandsStrategy.on_bar(stub, _bar(102.99, 99.5, 100.0))
    assert calls == []
    stub._current_signal = lambda bands: 1
    ReversalBollingerBandsStrategy.on_bar(stub, _bar(103.0, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price is None


def test_restart_position_without_levels_is_closed():
    stub, calls, _ = _stub(long=True, signal=1)
    ReversalBollingerBandsStrategy.on_bar(stub, _bar(101.0, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal=1)
    stub._exit_pending = True
    ReversalBollingerBandsStrategy.on_bar(stub, _bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    ReversalBollingerBandsStrategy.on_bar(stub, _bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 1, 97.0, 104.0, 100.0)


if __name__ == "__main__":
    unittest.main()
