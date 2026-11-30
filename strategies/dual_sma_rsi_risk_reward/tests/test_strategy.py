import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_sma_rsi_risk_reward import DualSmaRsiRiskReward
from strategies.dual_sma_rsi_risk_reward import DualSmaRsiRiskRewardConfig
from strategies.dual_sma_rsi_risk_reward import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Strategy = DualSmaRsiRiskReward
CONFIG_CLS = DualSmaRsiRiskRewardConfig
SIZE_METHOD = "_qty"
SLUG = "dual-sma-rsi-risk-reward"
LEGACY_NOTIONAL = 63924.6 / 100000.0
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"rsi_oversold": 70.0},
]


class DualSmaRsiRiskRewardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str(
            "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )
        self.config = DualSmaRsiRiskRewardConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = DualSmaRsiRiskReward(self.config)

    def _bar(self, close: float, index: int) -> Bar:
        return Bar(
            bar_type=self.bar_type,
            open=Price.from_str(f"{close - 1.0:.1f}"),
            high=Price.from_str(f"{close + 2.0:.1f}"),
            low=Price.from_str(f"{close - 2.0:.1f}"),
            close=Price.from_str(f"{close:.1f}"),
            volume=Quantity.from_str("10"),
            ts_event=index + 1,
            ts_init=index + 1,
        )

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualSmaRsiRiskRewardConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            short_sma_length=9,
            long_sma_length=21,
            rsi_length=14,
            rsi_overbought=65.0,
            rsi_oversold=35.0,
            atr_length=14,
            atr_multiplier=1.5,
            risk_reward_ratio=2.0,
        )
        self.assertEqual(config.short_sma_length, 9)
        self.assertEqual(config.long_sma_length, 21)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.atr_multiplier * config.risk_reward_ratio, 3.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(preset["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = DualSmaRsiRiskRewardConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertLess(config.short_sma_length, config.long_sma_length)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))

    def test_indicator_path_initializes_and_returns_boolean_signals(self) -> None:
        signals = (False, False)
        for index in range(40):
            signals = self.strategy._advance(self._bar(100.0 + index, index))
        self.assertTrue(self.strategy._ready())
        self.assertIsInstance(signals[0], bool)
        self.assertIsInstance(signals[1], bool)

    def test_take_profit_detection_is_directional(self) -> None:
        self.strategy._take_profit_price = 105.0
        bar = self._bar(104.0, 1)
        self.assertTrue(
            self.strategy._take_profit_hit(bar, is_long=True, is_short=False),
        )
        self.strategy._take_profit_price = 101.0
        self.assertFalse(
            self.strategy._take_profit_hit(bar, is_long=False, is_short=True),
        )

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "dual_sma_rsi_risk_reward",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(descriptor)




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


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
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, take_profit=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions, "advanced": 0}

    def advance(bar):
        state["advanced"] += 1
        return signals

    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0,
                               atr_multiplier=1.5, risk_reward_ratio=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _take_profit_price=take_profit,
        _atr=SimpleNamespace(value=1.0),
        _advance=advance, _ready=lambda: True,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_take_profit_hit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=(True, False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._take_profit_price == pytest.approx(103.0)


def test_no_entry_while_position_or_pending_order():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signals=(False, True))
    Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, state = _bar_stub(long=True, signals=(True, False), avg_px_open=100.0,
                                   take_profit=110.0)
    Strategy.on_bar(stub, _market_bar(101.0, 95.0, 95.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._take_profit_price == 0.0
    assert state["advanced"] == 1


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(104.99, 99.0, 104.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, take_profit=101.0)
    Strategy.on_bar(stub, _market_bar(101.5, 99.5, 101.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)
