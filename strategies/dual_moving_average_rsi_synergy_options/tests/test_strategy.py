import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_moving_average_rsi_synergy_options import DualMovingAverageRsiSynergyOptions
from strategies.dual_moving_average_rsi_synergy_options import DualMovingAverageRsiSynergyOptionsConfig
from strategies.dual_moving_average_rsi_synergy_options.strategy import crossover_signal
from strategies.dual_moving_average_rsi_synergy_options.strategy import source_exit_prices
from strategies.dual_moving_average_rsi_synergy_options.strategy import source_exit_touched


class DualMovingAverageRsiSynergyOptionsTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertTrue(issubclass(DualMovingAverageRsiSynergyOptionsConfig, StrategyConfig))
        self.assertTrue(issubclass(DualMovingAverageRsiSynergyOptions, Strategy))
        self.assertEqual(
            __import__(
                "strategies.dual_moving_average_rsi_synergy_options",
                fromlist=["__all__"],
            ).__all__,
            [
                "DualMovingAverageRsiSynergyOptions",
                "DualMovingAverageRsiSynergyOptionsConfig",
            ],
        )

    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DualMovingAverageRsiSynergyOptionsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            fast_ma_period=7,
            slow_ma_period=13,
            rsi_period=17,
            initial_capital=100000.0,
            order_fraction=0.00061133,
            rsi_overbought=64,
            rsi_oversold=43,
            take_profit_pct=4,
            stop_loss_pct=0.5,
            warmup_days=1,
        )
        self.assertEqual(
            (
                config.fast_ma_period,
                config.slow_ma_period,
                config.rsi_period,
                config.rsi_overbought,
                config.rsi_oversold,
                config.take_profit_pct,
                config.stop_loss_pct,
            ),
            (7, 13, 17, 64, 43, 4, 0.5),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(strategy["fast_ma_period"], strategy["slow_ma_period"])
        self.assertGreaterEqual(strategy["warmup_days"] * 24, strategy["rsi_period"])
        DualMovingAverageRsiSynergyOptionsConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

    def test_crossover_and_rsi_thresholds_are_strict(self) -> None:
        self.assertEqual(crossover_signal(10, 10, 11, 10, 42.9, 64, 43), 1)
        self.assertEqual(crossover_signal(10, 10, 11, 10, 43, 64, 43), 0)
        self.assertEqual(crossover_signal(10, 10, 9, 10, 64.1, 64, 43), -1)
        self.assertEqual(crossover_signal(10, 10, 9, 10, 64, 64, 43), 0)
        self.assertEqual(crossover_signal(9, 10, 11, 10, 20, 64, 43), 1)
        self.assertEqual(crossover_signal(11, 10, 9, 10, 80, 64, 43), -1)

    def test_source_exit_formulas_apply_unchanged_to_both_sides(self) -> None:
        take_profit, stop_loss = source_exit_prices(100.0, 4.0, 0.5)
        self.assertEqual(take_profit, 104.0)
        self.assertEqual(stop_loss, 99.5)
        self.assertTrue(source_exit_touched(True, 104.0, 100.0, 104.0, 99.5))
        self.assertTrue(source_exit_touched(True, 100.0, 99.5, 104.0, 99.5))
        self.assertTrue(source_exit_touched(False, 100.0, 100.0, 104.0, 99.5))



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.dual_moving_average_rsi_synergy_options import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Strat = DualMovingAverageRsiSynergyOptions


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
        result = Strat._quantity(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.00061133 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.00061133 / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-moving-average-rsi-synergy-options"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    cfg = _sizing_stub().config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(_sizing_stub(), **kwargs) is None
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


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, take_profit_pct=4.0, stop_loss_pct=0.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_exit_hit", "_latch_exit", "_is_flat", "_submit_entry"):
        setattr(stub, name, MethodType(getattr(Strat, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_one_fraction_after_close():
    stub, calls, state = _stub(short=True)
    stub._submit_entry(1, False, True, 101.0)
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"] = []
    Strat.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _stub(long=True)
    stub._submit_entry(-1, True, False, 99.0)
    Strat.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(long=True)
    stub2._submit_entry(-1, True, False, 99.0)
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    Strat.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_uses_actual_average_entry_and_latches():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    assert stub._exit_hit(101.0, 99.51, is_long=True) is False
    assert stub._exit_hit(101.0, 99.5, is_long=True) is True
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_unknown_position_is_closed():
    stub, _, _ = _stub(long=True, open_positions=[])
    assert stub._exit_hit(101.0, 99.9, is_long=True) is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    stub._has_pending_orders = lambda: False
    assert stub._latch_exit(False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMovingAverageRsiSynergyOptionsConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.001},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualMovingAverageRsiSynergyOptions(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualMovingAverageRsiSynergyOptions(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1 HYPE at the real median close 61.133 (2026-05-22..2026-08-20).
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction \
        == pytest.approx(61.133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert manifest["execution_profile"]["shorting_supported"] is True
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
