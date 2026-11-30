import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_rwma_trend_following import RsiRwmaTrendFollowing
from strategies.rsi_rwma_trend_following import RsiRwmaTrendFollowingConfig
from strategies.rsi_rwma_trend_following import strategy as strategy_module

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = PACKAGE_ROOT
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _source_default_config() -> RsiRwmaTrendFollowingConfig:
    return RsiRwmaTrendFollowingConfig(
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        rsi_length=20,
        ma_type="RWMA",
        ma_length=20,
        rsi_long_threshold=60.0,
        rsi_short_threshold=40.0,
        roc_long_threshold=-1.0,
        roc_short_threshold=1.0,
        take_profit_activation_atr=5.0,
        trailing_stop_pct=3.0,
        stop_loss_atr=3.0,
        initial_capital=50_000.0,
        order_fraction=0.95,
        atr_length=20,
        warmup_days=45,
    )


class StrategyTests(unittest.TestCase):
    def test_source_defaults_and_signal_direction(self) -> None:
        strategy = RsiRwmaTrendFollowing(_source_default_config())
        self.assertEqual(strategy._signals(60.0, -1.0), (True, False))
        self.assertEqual(strategy._signals(40.0, 1.0), (False, True))
        self.assertEqual(strategy._signals(50.0, 0.0), (False, False))

    def test_rwma_preserves_source_weight_assignment(self) -> None:
        strategy = RsiRwmaTrendFollowing(_source_default_config())
        closes = tuple(float(value) for value in range(1, 21))
        newest_first = tuple(reversed(closes))
        expected = (
            sum(newest_first[:4]) + 1.3 * sum(newest_first[4:])
        ) / (4.0 + 1.3 * 16.0)
        self.assertAlmostEqual(strategy._moving_average(closes), expected)

    def test_position_levels_use_atr_and_activation_price(self) -> None:
        strategy = RsiRwmaTrendFollowing(_source_default_config())
        strategy._set_position_state(1, close=100.0, atr=2.0)
        self.assertEqual(strategy._stop_loss, 94.0)
        self.assertEqual(strategy._trail_activation, 110.0)
        self.assertEqual(strategy._trail_distance, 3.3)
        strategy._set_position_state(-1, close=100.0, atr=2.0)
        self.assertEqual(strategy._stop_loss, 106.0)
        self.assertEqual(strategy._trail_activation, 90.0)
        self.assertEqual(strategy._trail_distance, 2.7)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        values = payload["strategy"]
        config = RsiRwmaTrendFollowingConfig(
            **values,
        )
        strategy = RsiRwmaTrendFollowing(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 40)
        self.assertIsInstance(strategy, RsiRwmaTrendFollowing)

    def test_marketplace_version_and_slug(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        major, minor, patch_ = (int(part) for part in payload["version"].split("."))
        self.assertGreaterEqual((major, minor, patch_), (2, 2, 0))
        self.assertEqual(payload["slug"], "rsi-rwma-trend-following")


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = RsiRwmaTrendFollowing._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    return RsiRwmaTrendFollowingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiRwmaTrendFollowing(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
CLS = RsiRwmaTrendFollowing
STATE_ATTRS = ("_direction", "_stop_loss", "_trail_activation", "_trail_distance", "_trailing_stop")


def _stub(*, long=False, short=False, pending=False, signals=(False, False), avg_px_open=100.0,
          open_positions=None, atr=2.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, **{k: v for k, v in cfg.items()
                                                            if k != "instrument_id"}),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _atr_value=atr,
        _direction=0, _stop_loss=None, _trail_activation=None, _trail_distance=None,
        _trailing_stop=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_sync_position_state", "_stop_loss_state_known", "_latch_exit", "_is_flat",
                 "_manage_exit", "_set_position_state", "_clear_position_state",
                 "_exit_position", "_flip_or_open", "_open"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, signals=(True, False))
    stub._set_position_state(-1, 100.0, 2.0)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (1, 100.0, 2.0) and stub._direction == 0
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._direction == 1 and stub._stop_loss == 94.0


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(short=True, signals=(True, False))
    stub._set_position_state(-1, 100.0, 2.0)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(short=True, signals=(True, False))
    stub2._set_position_state(-1, 100.0, 2.0)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_atr_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True, signals=(False, True))
    stub._set_position_state(1, 100.0, 2.0)
    CLS.on_bar(stub, _market_bar(101.0, 94.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._direction == 0


def test_trailing_stop_keeps_protecting_after_activation_bar():
    stub, calls, _ = _stub(long=True)
    stub._set_position_state(1, 100.0, 2.0)
    CLS.on_bar(stub, _market_bar(111.0, 108.0, 110.0))  # activation at 110
    assert calls == [] and stub._stop_loss is None and stub._trailing_stop == pytest.approx(107.7)
    CLS.on_bar(stub, _market_bar(115.0, 112.0, 114.0))
    assert calls == [] and stub._trailing_stop == pytest.approx(111.7)
    CLS.on_bar(stub, _market_bar(113.0, 111.7, 112.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_stop_from_actual_average_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0, atr=4.0)
    CLS.on_bar(stub, _market_bar(201.0, 199.0, 200.0))
    assert calls == []
    assert stub._direction == 1 and stub._stop_loss == 188.0 and stub._trail_activation == 220.0
    CLS.on_bar(stub, _market_bar(201.0, 188.0, 190.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_atr_or_strategy_record_closes():
    stub, calls, _ = _stub(short=True, atr=None)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_stale_state_cleared_when_flat_without_pending():
    stub, calls, _ = _stub(signals=(False, True))
    stub._set_position_state(1, 100.0, 2.0)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)] and stub._direction == -1


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True, signals=(False, True))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_atr": 0.05},
    {"trailing_stop_pct": 0.05},
    {"trailing_stop_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
