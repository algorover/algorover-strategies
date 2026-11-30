import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_exhaustion_strategy import MomentumExhaustionStrategy
from strategies.momentum_exhaustion_strategy import MomentumExhaustionStrategyConfig


def signal_values(**overrides: float | None) -> dict[str, float | None]:
    """Return a complete signal snapshot with neutral defaults."""
    values: dict[str, float | None] = {
        "close": 100.0,
        "volume": 100.0,
        "volume_average": 100.0,
        "volume_sensitivity": 1.618,
        "exhaustion": 0.0,
        "exhaustion_sma": 0.0,
        "previous_exhaustion": 0.0,
        "previous_exhaustion_sma": 0.0,
        "short_ma": 100.0,
        "mid_ma": 100.0,
        "long_ma": 90.0,
        "previous_short_ma": 100.0,
        "previous_mid_ma": 100.0,
        "macd": 0.0,
        "signal": 0.0,
        "previous_macd": 0.0,
        "previous_signal": 0.0,
        "rsi": 50.0,
        "rsi_threshold": 30.0,
    }
    values.update(overrides)
    return values


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = MomentumExhaustionStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            exhaustion_length=30,
            volume_length=30,
            volume_sensitivity=1.618,
            short_ma_length=50,
            mid_ma_length=150,
            long_ma_length=300,
            fast_length=12,
            slow_length=26,
            signal_length=9,
            oscillator_uses_sma=False,
            signal_uses_sma=False,
            rsi_length=14,
            rsi_threshold=30.0,
            initial_capital=49999.0,
            order_fraction=1.0,
        )
        strategy = MomentumExhaustionStrategy(config)
        self.assertEqual(strategy.config.exhaustion_length, 30)
        self.assertEqual(strategy.config.volume_sensitivity, 1.618)
        self.assertEqual(strategy.config.long_ma_length, 300)
        self.assertEqual(strategy.config.fast_length, 12)
        self.assertEqual(strategy.config.slow_length, 26)
        self.assertEqual(strategy.config.signal_length, 9)
        self.assertEqual(strategy.config.rsi_length, 14)

    def test_entry_preserves_source_direction_and_ignores_volume_threshold(self) -> None:
        crossover = signal_values(
            previous_exhaustion=-0.1,
            previous_exhaustion_sma=0.0,
            exhaustion=0.1,
            exhaustion_sma=0.0,
            volume=1.0,
        )
        self.assertTrue(MomentumExhaustionStrategy.entry_signal(**crossover))
        self.assertTrue(MomentumExhaustionStrategy.entry_signal(**signal_values(rsi=29.99)))
        self.assertFalse(MomentumExhaustionStrategy.entry_signal(**signal_values(rsi=30.0)))
        self.assertFalse(
            MomentumExhaustionStrategy.entry_signal(
                **signal_values(rsi=29.0, volume_average=None),
            ),
        )

    def test_long_term_filter_only_blocks_exhaustion_entry(self) -> None:
        blocked_crossover = signal_values(
            previous_exhaustion=-0.1,
            previous_exhaustion_sma=0.0,
            exhaustion=0.1,
            exhaustion_sma=0.0,
            mid_ma=89.0,
            long_ma=90.0,
        )
        self.assertFalse(MomentumExhaustionStrategy.entry_signal(**blocked_crossover))
        blocked_crossover["rsi"] = 29.0
        self.assertTrue(MomentumExhaustionStrategy.entry_signal(**blocked_crossover))

    def test_short_term_exit_requires_strict_volume_expansion(self) -> None:
        crossunder = signal_values(
            previous_macd=1.0,
            previous_signal=0.0,
            macd=-1.0,
            signal=0.0,
            volume=161.8,
            volume_average=100.0,
        )
        self.assertFalse(MomentumExhaustionStrategy.exit_signal(**crossunder))
        crossunder["volume"] = 161.81
        self.assertTrue(MomentumExhaustionStrategy.exit_signal(**crossunder))

    def test_moving_average_exits_do_not_require_high_volume(self) -> None:
        mid_cross = signal_values(
            previous_short_ma=101.0,
            previous_mid_ma=100.0,
            short_ma=99.0,
            mid_ma=100.0,
            volume=1.0,
        )
        self.assertTrue(MomentumExhaustionStrategy.exit_signal(**mid_cross))
        self.assertTrue(
            MomentumExhaustionStrategy.exit_signal(
                **signal_values(mid_ma=89.0, long_ma=90.0, volume=1.0),
            ),
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = MomentumExhaustionStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.long_ma_length)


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

from strategies.momentum_exhaustion_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MomentumExhaustionStrategy
SLUG = "momentum-exhaustion-strategy"
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = CLS._quantity(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    return strategy_module.MomentumExhaustionStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'max_total_exposure_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _advance=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", OrderSide.BUY, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(close), low=value(low), close=value(close),
                           volume=value(1.0))


BUY, SELL = (True, False), (False, True)


def test_buy_signal_enters_long_when_flat():
    stub, calls, _ = _bar_stub(signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_sell_signal_closes_long_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=SELL)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]


def test_stop_loss_boundary_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, signals=BUY, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(97.01, 98.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(97.0, 98.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(194.5, 195.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(194.0, 195.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_unexpected_short_is_closed_not_held():
    stub, calls, _ = _bar_stub(short=True, signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=BUY)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_held_long_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
