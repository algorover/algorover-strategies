from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.low_point_rebound_strategy.strategy import LowPointReboundStrategy
from strategies.low_point_rebound_strategy.strategy import LowPointReboundStrategyConfig
from strategies.low_point_rebound_strategy.strategy import WilderRsi
from strategies.low_point_rebound_strategy.strategy import entry_signal
from strategies.low_point_rebound_strategy.strategy import position_action


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def source_default_config(**overrides) -> LowPointReboundStrategyConfig:
    """Build the exact representable numeric defaults from the source."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "low_lookback": 5,
        "rsi_period": 2,
        "rsi_upper": 50.0,
        "max_hold_bars": 5,
        "stop_loss_pct": 5.0,
        "warmup_days": 1,
    }
    values.update(overrides)
    return LowPointReboundStrategyConfig(**values)


class LowPointReboundStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = LowPointReboundStrategy(source_default_config())
        self.assertEqual(strategy.config.low_lookback, 5)
        self.assertEqual(strategy.config.rsi_period, 2)
        self.assertEqual(strategy.config.rsi_upper, 50.0)
        self.assertEqual(strategy.config.max_hold_bars, 5)

    def test_entry_uses_only_five_preceding_lows(self) -> None:
        prior_lows = [105.0, 103.0, 101.0, 99.0, 97.0]
        self.assertTrue(entry_signal(96.0, prior_lows, 5))
        self.assertFalse(entry_signal(97.0, prior_lows, 5))
        self.assertFalse(entry_signal(90.0, prior_lows[:4], 5))

    def test_two_period_wilder_rsi(self) -> None:
        rsi = WilderRsi(2)
        self.assertIsNone(rsi.update(100.0))
        self.assertIsNone(rsi.update(98.0))
        self.assertEqual(rsi.update(100.0), 50.0)
        self.assertAlmostEqual(rsi.update(102.0), 75.0)

    def test_position_exit_is_strictly_above_rsi_threshold(self) -> None:
        self.assertIsNone(
            position_action(
                has_long_position=True,
                entry_ready=False,
                rsi_value=50.0,
                rsi_upper=50.0,
                held_bars=4,
                max_hold_bars=5,
            ),
        )
        self.assertEqual(
            position_action(
                has_long_position=True,
                entry_ready=False,
                rsi_value=50.01,
                rsi_upper=50.0,
                held_bars=1,
                max_hold_bars=5,
            ),
            "exit",
        )

    def test_position_exits_on_fifth_held_bar(self) -> None:
        self.assertEqual(
            position_action(
                has_long_position=True,
                entry_ready=False,
                rsi_value=40.0,
                rsi_upper=50.0,
                held_bars=5,
                max_hold_bars=5,
            ),
            "exit",
        )

    def test_flat_strategy_only_enters_long(self) -> None:
        self.assertEqual(
            position_action(
                has_long_position=False,
                entry_ready=True,
                rsi_value=80.0,
                rsi_upper=50.0,
                held_bars=0,
                max_hold_bars=5,
            ),
            "enter_long",
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(document["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = LowPointReboundStrategyConfig(**strategy_values)
        strategy = LowPointReboundStrategy(config)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(strategy.config.instrument_id, config.instrument_id)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "low_point_rebound_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, LowPointReboundStrategy)
        self.assertIs(descriptor.config_cls, LowPointReboundStrategyConfig)

    def test_marketplace_metadata_uses_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["slug"], "low-point-rebound-strategy")
        self.assertTrue(metadata["version"])
        self.assertEqual(metadata["markets"]["timeframes"], ["1-hour"])

    def test_invalid_config_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LowPointReboundStrategy(source_default_config(rsi_upper=100.0))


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

from strategies.low_point_rebound_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.LowPointReboundStrategy
CONFIG_CLS = strategy_module.LowPointReboundStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "low-point-rebound-strategy"
# Legacy fixed 1 BTC x median BTCUSDT daily close 63924.6 (2026-05-22..2026-08-20) / 100000.
LEGACY_NOTIONAL = 0.639246
INVALID = [{"order_fraction": 0.8}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"rsi_upper": 100.0}]
STOP_PARAMS = ["stop_loss_pct"]


# --- Strategy Refactor V3 contract -------------------------------------------------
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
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



# --- Stop / latch behaviour (stubbed engine) -----------------------------------------
INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_latch_exit"]


def _market_bar(low, close):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, pending=False, avg_px_open=100.0, open_positions=None, prior_lows=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=5.0,
                               low_lookback=5, rsi_upper=50.0, max_hold_bars=5),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: positions if open_positions is None else open_positions),
        _exit_pending=False, _held_bars=0,
        _prior_lows=strategy_module.deque(prior_lows or [120.0] * 5, maxlen=5),
        _rsi=SimpleNamespace(update=lambda close: None),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls


def test_stop_from_actual_average_entry_latches_without_entry():
    stub, calls = _stub(long=True)
    Strategy.on_bar(stub, _market_bar(95.0 * 1.0000001, 96.0))
    assert calls == []
    stub, calls = _stub(long=True)
    Strategy.on_bar(stub, _market_bar(95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls = _stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _stub(pending=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(90.0, 90.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    Strategy.on_bar(stub, _market_bar(90.0, 90.0))
    assert stub._exit_pending is False


def test_holding_time_exit_is_reduce_only_and_entry_uses_sizing_path():
    stub, calls = _stub(long=True)
    stub._held_bars = 4
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub, calls = _stub(prior_lows=[105.0, 103.0, 101.0, 99.0, 97.0])
    Strategy.on_bar(stub, _market_bar(95.0, 96.0))
    assert calls == [("enter", 96.0)]


def test_signal_while_long_does_not_add_exposure():
    stub, calls = _stub(long=True, prior_lows=[105.0, 103.0, 101.0, 99.0, 97.0])
    Strategy.on_bar(stub, _market_bar(99.0, 99.5))
    assert not [c for c in calls if c[0] == "enter"]


if __name__ == "__main__":
    unittest.main()
