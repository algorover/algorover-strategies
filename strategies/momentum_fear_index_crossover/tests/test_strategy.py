import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_fear_index_crossover import MomentumFearIndexCrossover
from strategies.momentum_fear_index_crossover import MomentumFearIndexCrossoverConfig
from strategies.momentum_fear_index_crossover.strategy import crossed_over
from strategies.momentum_fear_index_crossover.strategy import momentum_value
from strategies.momentum_fear_index_crossover.strategy import vix_fix_value


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _bar(close: float, low: float, ts: int) -> Bar:
    """Build a deterministic two-hour bar for indicator state tests."""
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = MomentumFearIndexCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            momentum_length=50,
            band_upper=5.0,
            band_lower=-5.0,
            vix_fix_length=22,
            warmup_days=5,
            initial_capital=100000.0,
            order_fraction=0.5,
        )
        strategy = MomentumFearIndexCrossover(config)
        self.assertEqual(strategy.config.momentum_length, 50)
        self.assertEqual(strategy.config.vix_fix_length, 22)
        self.assertEqual(strategy.config.band_lower, -5.0)

    def test_pure_indicator_and_crossover_semantics(self):
        closes = [100.0, 98.0, 91.0]
        lows = [99.0, 96.0, 90.0]
        self.assertEqual(momentum_value(closes, 2), -9.0)
        self.assertAlmostEqual(vix_fix_value(closes, lows, 2), (98.0 - 90.0) / 98.0 * 100.0)
        self.assertTrue(crossed_over(-6.0, 4.0, 6.0, 5.0))
        self.assertFalse(crossed_over(6.0, 4.0, 7.0, 5.0))

    def test_advance_enters_below_lower_band(self):
        config = MomentumFearIndexCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            momentum_length=2,
            vix_fix_length=2,
        )
        strategy = MomentumFearIndexCrossover(config)
        strategy._advance(_bar(100.0, 99.0, 1), trade=False)
        strategy._advance(_bar(98.0, 97.0, 2), trade=False)
        signals = strategy._advance(_bar(90.0, 89.0, 3), trade=True)
        self.assertEqual(signals, {"enter_short": True, "exit_short": False})

    def test_advance_exits_on_momentum_crossing_above_vix_fix(self):
        config = MomentumFearIndexCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            momentum_length=2,
            vix_fix_length=2,
        )
        strategy = MomentumFearIndexCrossover(config)
        strategy._advance(_bar(100.0, 99.0, 1), trade=False)
        strategy._advance(_bar(90.0, 89.0, 2), trade=False)
        strategy._advance(_bar(80.0, 79.0, 3), trade=False)
        signals = strategy._advance(_bar(110.0, 109.0, 4), trade=True)
        self.assertEqual(signals, {"enter_short": False, "exit_short": True})

    def test_default_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        config = MomentumFearIndexCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            momentum_length=strategy_data["momentum_length"],
            band_upper=strategy_data["band_upper"],
            band_lower=strategy_data["band_lower"],
            vix_fix_length=strategy_data["vix_fix_length"],
            initial_capital=strategy_data["initial_capital"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.band_upper, config.band_lower)

    def test_local_discovery(self):
        descriptor = resolve_strategy("momentum_fear_index_crossover", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, MomentumFearIndexCrossoverConfig)
        self.assertIs(descriptor.strategy_cls, MomentumFearIndexCrossover)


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

from strategies.momentum_fear_index_crossover import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MomentumFearIndexCrossover
SLUG = "momentum-fear-index-crossover"
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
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
    return strategy_module.MomentumFearIndexCrossoverConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.9},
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
    assert strategy.config.order_fraction == pytest.approx(1.0 * 63924.6 / (100000.0 * 1.0))
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, pending=False, signals=None,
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
        _advance=lambda *args, **kwargs: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(high), low=value(close), close=value(close),
                           volume=value(1.0))


ENTER = {"enter_short": True, "exit_short": False}
EXIT = {"enter_short": False, "exit_short": True}


def test_entry_signal_opens_short_when_flat():
    stub, calls, _ = _bar_stub(signals=ENTER)
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_exit_signal_closes_short_reduce_only():
    stub, calls, _ = _bar_stub(short=True, signals=EXIT)
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]


def test_stop_loss_boundary_from_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, signals=ENTER, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(102.99, 102.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(103.0, 102.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(short=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(205.9, 205.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(206.0, 205.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_unexpected_long_is_closed_not_held():
    stub, calls, _ = _bar_stub(long=True, signals=ENTER)
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=ENTER)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_held_short_does_not_add():
    stub, calls, _ = _bar_stub(short=True, signals=ENTER)
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
