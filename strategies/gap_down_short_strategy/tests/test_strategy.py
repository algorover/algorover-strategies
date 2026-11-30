from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.gap_down_short_strategy as package
from strategies.gap_down_short_strategy.strategy import GapBarState
from strategies.gap_down_short_strategy.strategy import GapDownShortStrategy
from strategies.gap_down_short_strategy.strategy import GapDownShortStrategyConfig
from strategies.gap_down_short_strategy.strategy import should_exit_short
from strategies.gap_down_short_strategy.strategy import update_gap_bar_state
from strategies.gap_down_short_strategy import strategy as strategy_module
from nautilus_trader.model.enums import OrderSide

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
STRATEGY = GapDownShortStrategy


class GapDownShortStrategyTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_numeric_defaults(self):
        config = GapDownShortStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=10000.0,
            order_fraction=0.186,
        )

        self.assertEqual(config.target_points, 50.0)
        self.assertEqual(config.gap_threshold, 150.0)
        self.assertEqual(config.exit_hour_utc, 11)
        self.assertEqual(config.warmup_days, 2)

    def test_gap_uses_previous_completed_daily_close(self):
        first_day = update_gap_bar_state(
            prior_state=None,
            session_date="2026-08-16",
            open_price=1000.0,
            close=975.0,
            gap_threshold=150.0,
        )
        last_bar = update_gap_bar_state(
            prior_state=first_day,
            session_date="2026-08-16",
            open_price=980.0,
            close=1000.0,
            gap_threshold=150.0,
        )
        next_day = update_gap_bar_state(
            prior_state=last_bar,
            session_date="2026-08-17",
            open_price=849.0,
            close=860.0,
            gap_threshold=150.0,
        )

        self.assertFalse(first_day.gap_down)
        self.assertEqual(next_day.previous_daily_close, 1000.0)
        self.assertTrue(next_day.gap_down)

    def test_gap_threshold_is_strict(self):
        prior = GapBarState(
            session_date="2026-08-16",
            current_daily_close=1000.0,
            previous_daily_close=990.0,
            gap_down=False,
        )

        state = update_gap_bar_state(
            prior_state=prior,
            session_date="2026-08-17",
            open_price=850.0,
            close=860.0,
            gap_threshold=150.0,
        )

        self.assertFalse(state.gap_down)

    def test_short_exit_matches_target_or_time_limit(self):
        self.assertTrue(should_exit_short(low=949.0, target_price=950.0, hour=10, exit_hour=11))
        self.assertTrue(should_exit_short(low=960.0, target_price=950.0, hour=11, exit_hour=11))
        self.assertFalse(should_exit_short(low=960.0, target_price=950.0, hour=10, exit_hour=11))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = GapDownShortStrategyConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            }
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], strategy_data["bar_type"])
        self.assertGreater(config.target_points, 0.0)
        self.assertGreaterEqual(config.warmup_days, 1)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [GapDownShortStrategyConfig])
        self.assertEqual(strategies, [GapDownShortStrategy])

    def test_local_discovery_resolves_strategy(self):
        descriptor = resolve_strategy(
            "gap_down_short_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertEqual(descriptor.strategy_cls.__name__, "GapDownShortStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "GapDownShortStrategyConfig")


# --- Strategy Refactor V3 contract -------------------------------------------------

BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = STRATEGY._qty(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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


def _gap_state(gap_down):
    return GapBarState(session_date="2026-08-17", current_daily_close=1.0,
                       previous_daily_close=1.0, gap_down=gap_down)


def _bar_stub(*, short=False, pending=False, gap_down=False, hour=5, avg_px_open=2000.0,
              own_positions=None, target=None):
    from datetime import datetime, timezone
    calls = []
    net = [SimpleNamespace(avg_px_open=avg_px_open)] if short else []
    own = net if own_positions is None else own_positions
    state = {"net": net, "own": own}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, target_points=50.0,
                               exit_hour_utc=11),
        portfolio=SimpleNamespace(is_net_long=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["own"] if "strategy_id" in kw else state["net"]),
        _exit_pending=False, _target_price=target,
        _update_gap_state=lambda bar: (_gap_state(gap_down),
                                       datetime(2026, 8, 17, hour, tzinfo=timezone.utc)),
        _has_pending_orders=lambda: pending,
        _qty=lambda price: 1.5,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        order_factory=SimpleNamespace(market=lambda **kw: ("market", kw["order_side"], kw["quantity"])),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(STRATEGY, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: open_ if open_ is not None else close))


def test_gap_down_enters_short_through_sizing_path():
    stub, calls, _ = _bar_stub(gap_down=True)
    STRATEGY.on_bar(stub, _market_bar(2010.0, 1990.0, 2000.0, open_=1995.0))
    assert calls == [("submit", ("market", OrderSide.SELL, 1.5))]
    assert stub._target_price == 1945.0


def test_sizing_rejection_submits_nothing():
    stub, calls, _ = _bar_stub(gap_down=True)
    stub._qty = lambda price: None
    STRATEGY.on_bar(stub, _market_bar(2010.0, 1990.0, 2000.0))
    assert calls == []


def test_existing_position_blocks_another_entry():
    stub, calls, _ = _bar_stub(short=True, gap_down=True, target=1900.0)
    STRATEGY.on_bar(stub, _market_bar(2010.0, 1990.0, 2000.0))
    assert calls == []


def test_short_stop_uses_actual_average_entry_boundary():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=2000.0, target=1900.0)
    STRATEGY.on_bar(stub, _market_bar(2099.99, 1990.0, 2050.0))
    assert calls == []
    STRATEGY.on_bar(stub, _market_bar(2100.0, 1990.0, 2050.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_source_target_and_time_exits_are_kept_and_latched():
    stub, calls, _ = _bar_stub(short=True, target=1950.0)
    STRATEGY.on_bar(stub, _market_bar(2010.0, 1949.0, 1960.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _bar_stub(short=True, target=1900.0, hour=11)
    STRATEGY.on_bar(stub, _market_bar(2010.0, 1990.0, 2000.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_target_from_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=2000.0, target=None)
    STRATEGY.on_bar(stub, _market_bar(2010.0, 1990.0, 2000.0))
    assert calls == [] and stub._target_price == 1950.0


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(short=True, own_positions=[])
    STRATEGY.on_bar(stub, _market_bar(2010.0, 1990.0, 2000.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, gap_down=True)
    stub._exit_pending = True
    STRATEGY.on_bar(stub, _market_bar(2010.0, 1990.0, 2000.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    stub._has_pending_orders = lambda: False
    STRATEGY.on_bar(stub, _market_bar(2010.0, 1990.0, 2000.0))
    assert stub._exit_pending is False and calls[-1][0] == "submit"


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return GapDownShortStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy 1 ETH at the benchmark-window median daily close 1860.175 on 10000 capital.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.186)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert profile["shorting_required"] is True


if __name__ == "__main__":
    unittest.main()
