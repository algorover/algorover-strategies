from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_ma_trend_following.strategy import RsiMaTrendFollowing
from strategies.rsi_ma_trend_following.strategy import RsiMaTrendFollowingConfig
from strategies.rsi_ma_trend_following.strategy import evaluate_signal
from strategies.rsi_ma_trend_following.strategy import retro_weighted_moving_average


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RsiMaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_period=20,
            ma_period=20,
            ma_type="RWMA",
            rsi_long_threshold=60.0,
            rsi_short_threshold=40.0,
            roc_ma_long_threshold=-1.0,
            roc_ma_short_threshold=1.0,
            take_profit_activation_atr=4.0,
            trailing_stop_pct=3.0,
            stop_loss_atr=3.0,
            warmup_days=45,
        )
        self.assertIsInstance(RsiMaTrendFollowing(config), RsiMaTrendFollowing)

    def test_source_signal_direction(self) -> None:
        self.assertEqual(
            evaluate_signal(60.0, -1.0, 60.0, 40.0, -1.0, 1.0),
            (True, False),
        )
        self.assertEqual(
            evaluate_signal(40.0, 1.0, 60.0, 40.0, -1.0, 1.0),
            (False, True),
        )
        self.assertEqual(
            evaluate_signal(50.0, 0.0, 60.0, 40.0, -1.0, 1.0),
            (False, False),
        )

    def test_rwma_weights_older_values_more_heavily(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        expected = (10.0 * 1.3 + 20.0 + 30.0 + 40.0 + 50.0) / 5.3
        self.assertAlmostEqual(retro_weighted_moving_average(values, 5), expected)
        self.assertIsNone(retro_weighted_moving_average(values, 6))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = RsiMaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertIsInstance(RsiMaTrendFollowing(config), RsiMaTrendFollowing)
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(strategy["rsi_short_threshold"], strategy["rsi_long_threshold"])
        self.assertGreater(strategy["warmup_days"], 0)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "rsi_ma_trend_following", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiMaTrendFollowing)
        self.assertIs(descriptor.config_cls, RsiMaTrendFollowingConfig)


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
from strategies.rsi_ma_trend_following import strategy as strategy_module  # noqa: E402
from strategies.rsi_ma_trend_following.strategy import RsiMaTrendFollowing, RsiMaTrendFollowingConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = RsiMaTrendFollowing._qty(stub, 100.0)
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
    return RsiMaTrendFollowingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_atr": 0.05},
    {"trailing_stop_pct": 0.05},
    {"ma_type": "EMA"},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiMaTrendFollowing(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiMaTrendFollowing(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_atr"]["constraints"]["minimum"] > 0
    assert definitions["trailing_stop_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_package_discovery_resolves_strategy():
    descriptor = resolve_strategy("rsi_ma_trend_following", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is RsiMaTrendFollowing
    assert descriptor.config_cls is RsiMaTrendFollowingConfig


def _trend_stub(*, long=False, short=False, pending=False, advance=(50.0, 0.0), side=0, stop=None,
                activation=None):
    calls = []
    state = {"positions": [object()] if (long or short) else [], "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, rsi_long_threshold=60.0,
                               rsi_short_threshold=40.0, roc_ma_long_threshold=-1.0, roc_ma_short_threshold=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_entry_side=None, _pending_entry_price=0.0, _stopping=False,
        _atr=1.0, _side=side, _stop_loss=stop, _trailing_activation=activation, _trailing_offset=None,
        _trailing_stop=None, _trailing_active=False,
        _advance=lambda bar: advance,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_manage_exit", "_exit_position", "_clear_risk_state", "_set_position", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(RsiMaTrendFollowing, name), stub))
    return stub, calls, state


def _trend_bar(high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close), open=value(close))


CLOSED = SimpleNamespace(instrument_id=INSTRUMENT)
LONG_SIGNAL = (70.0, -2.0)
SHORT_SIGNAL = (30.0, 2.0)


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _trend_stub(advance=SHORT_SIGNAL)
    RsiMaTrendFollowing.on_bar(stub, _trend_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _trend_stub(short=True, side=-1, stop=110.0, activation=90.0, advance=LONG_SIGNAL)
    RsiMaTrendFollowing.on_bar(stub, _trend_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._side == 0 and stub._pending_entry_side == OrderSide.BUY
    RsiMaTrendFollowing.on_position_closed(stub, CLOSED)
    assert not [c for c in calls if c[0] == "enter"]
    stub, calls, state = _trend_stub(short=True, side=-1, stop=110.0, activation=90.0, advance=LONG_SIGNAL)
    RsiMaTrendFollowing.on_bar(stub, _trend_bar(101.0, 99.0, 100.0))
    state.update(positions=[], short=False)
    RsiMaTrendFollowing.on_position_closed(stub, CLOSED)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_atr_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _trend_stub(long=True, side=1, stop=95.0, activation=110.0)
    RsiMaTrendFollowing.on_bar(stub, _trend_bar(101.0, 95.01, 96.0))
    assert calls == []
    RsiMaTrendFollowing.on_bar(stub, _trend_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._side == 0


def test_restart_position_without_stop_state_is_closed():
    stub, calls, _ = _trend_stub(long=True, side=0, advance=LONG_SIGNAL)
    RsiMaTrendFollowing.on_bar(stub, _trend_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _trend_stub(pending=True, advance=SHORT_SIGNAL)
    stub._exit_pending = True
    RsiMaTrendFollowing.on_bar(stub, _trend_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    RsiMaTrendFollowing.on_bar(stub, _trend_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_stale_stop_state_without_position_is_cleared():
    stub, calls, _ = _trend_stub(side=1, stop=95.0, activation=110.0, advance=LONG_SIGNAL)
    RsiMaTrendFollowing.on_bar(stub, _trend_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


if __name__ == "__main__":
    unittest.main()
