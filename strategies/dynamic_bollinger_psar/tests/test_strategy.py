from __future__ import annotations

from datetime import UTC
from datetime import datetime
import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.dynamic_bollinger_psar as package
from strategies.dynamic_bollinger_psar.strategy import DynamicBollingerPsarStrategy
from strategies.dynamic_bollinger_psar.strategy import DynamicBollingerPsarStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class DynamicBollingerPsarStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dynamic_bollinger_psar")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dynamic_bollinger_psar")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [DynamicBollingerPsarStrategyConfig])
        self.assertEqual(concrete_strategies, [DynamicBollingerPsarStrategy])

    def test_discovery_and_recommended_preset_are_loadable(self) -> None:
        descriptor = resolve_strategy("dynamic_bollinger_psar")
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DynamicBollingerPsarStrategyConfig, payload["strategy"])

        self.assertIs(descriptor.strategy_cls, DynamicBollingerPsarStrategy)
        self.assertIs(descriptor.config_cls, DynamicBollingerPsarStrategyConfig)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 12, config.bb_length)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_explicit_source_defaults(self) -> None:
        config = DynamicBollingerPsarStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
        )

        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.bb_stddev, 2.0)
        self.assertEqual(config.psar_start, 0.02)
        self.assertEqual(config.psar_increment, 0.02)
        self.assertEqual(config.psar_max, 0.2)
        self.assertEqual(config.body_ratio_min, 0.33)
        self.assertEqual(config.risk_reward_ratio, 3.0)

    def test_signal_preserves_breakout_direction_and_body_filter(self) -> None:
        common = {
            "open_price": 100.0,
            "high": 112.0,
            "low": 99.0,
            "upper": 108.0,
            "lower": 92.0,
            "body_ratio_min": 0.33,
            "in_session": True,
        }
        self.assertEqual(DynamicBollingerPsarStrategy._entry_direction(close=110.0, **common), 1)
        self.assertEqual(
            DynamicBollingerPsarStrategy._entry_direction(
                open_price=100.0,
                high=101.0,
                low=88.0,
                close=90.0,
                upper=108.0,
                lower=92.0,
                body_ratio_min=0.33,
                in_session=True,
            ),
            -1,
        )
        self.assertEqual(DynamicBollingerPsarStrategy._entry_direction(close=103.0, **common), 0)
        outside_session = {**common, "in_session": False}
        self.assertEqual(DynamicBollingerPsarStrategy._entry_direction(close=110.0, **outside_session), 0)

    def test_session_uses_fixed_gmt_minus_five_boundaries(self) -> None:
        def timestamp_ns(hour: int, minute: int) -> int:
            return int(datetime(2026, 1, 2, hour, minute, tzinfo=UTC).timestamp() * 1_000_000_000)

        self.assertFalse(DynamicBollingerPsarStrategy._is_session_timestamp(timestamp_ns(12, 29)))
        self.assertTrue(DynamicBollingerPsarStrategy._is_session_timestamp(timestamp_ns(12, 30)))
        self.assertTrue(DynamicBollingerPsarStrategy._is_session_timestamp(timestamp_ns(21, 0)))
        self.assertFalse(DynamicBollingerPsarStrategy._is_session_timestamp(timestamp_ns(21, 1)))

    def test_exit_prices_and_stop_first_ordering(self) -> None:
        self.assertEqual(
            DynamicBollingerPsarStrategy._exit_prices(
                direction=1,
                close=110.0,
                high=112.0,
                low=100.0,
                risk_reward_ratio=3.0,
            ),
            (100.0, 140.0),
        )
        self.assertEqual(
            DynamicBollingerPsarStrategy._exit_prices(
                direction=-1,
                close=90.0,
                high=100.0,
                low=88.0,
                risk_reward_ratio=3.0,
            ),
            (100.0, 60.0),
        )
        self.assertEqual(
            DynamicBollingerPsarStrategy._exit_reason(
                direction=1,
                high=145.0,
                low=95.0,
                stop_loss=100.0,
                take_profit=140.0,
            ),
            "stop",
        )

    def test_marketplace_has_semver_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.dynamic_bollinger_psar import strategy as strategy_module  # noqa: E402

INSTRUMENT = "BTCUSDT-PERP.BINANCE"
S = DynamicBollingerPsarStrategy


def _preset() -> dict:
    return json.loads((PACKAGE_ROOT / "configs/default.json").read_text())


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
        result = S._qty(stub, 100.0)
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
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-bollinger-psar"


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
    tree = ast.parse((PACKAGE_ROOT / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _trade_stub(*, flat=True, pending=False, qty=1.0):
    calls = []
    state = {"flat": flat, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        cache=SimpleNamespace(
            positions_open=lambda **kw: [] if state["flat"] else [object()],
            orders_open=lambda **kw: [object()] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        order_factory=SimpleNamespace(market=lambda **kw: ("market", kw["order_side"], kw["quantity"])),
        submit_order=lambda order: calls.append(("submit",) + order),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: qty,
        _in_trade=False, _direction=0, _stop_loss=None, _take_profit=None,
        _exit_pending=False, _deferred_entry=None,
    )
    for name in ("_apply_signal", "_enter", "_latch_exit", "_is_flat", "_has_pending",
                 "_manage_trade", "_clear_trade", "on_position_closed"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    stub._exit_reason = S._exit_reason
    return stub, calls, state


def test_entry_sets_trade_state_only_when_submitted():
    stub, calls, _ = _trade_stub(qty=None)
    stub._apply_signal(1, 95.0, 115.0, 100.0)
    assert calls == [] and stub._in_trade is False
    stub._qty = lambda price: 1.0
    stub._apply_signal(1, 95.0, 115.0, 100.0)
    assert calls == [("submit", "market", strategy_module.OrderSide.BUY, 1.0)]
    assert stub._in_trade and stub._direction == 1 and stub._stop_loss == 95.0


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _trade_stub(flat=False)
    stub._in_trade, stub._direction, stub._stop_loss, stub._take_profit = True, 1, 95.0, 115.0
    stub._apply_signal(-1, 105.0, 85.0, 100.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (-1, 105.0, 85.0, 100.0)
    # Still exposed: no opening.
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "submit"]
    stub._deferred_entry = (-1, 105.0, 85.0, 100.0)
    state["flat"], state["pending"] = True, True
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "submit"]
    stub._deferred_entry = (-1, 105.0, 85.0, 100.0)
    state["pending"] = False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("submit", "market", strategy_module.OrderSide.SELL, 1.0)
    assert stub._direction == -1 and stub._stop_loss == 105.0


def test_same_direction_signal_only_refreshes_exits():
    stub, calls, _ = _trade_stub(flat=False)
    stub._in_trade, stub._direction, stub._stop_loss, stub._take_profit = True, 1, 95.0, 115.0
    stub._apply_signal(1, 97.0, 120.0, 101.0)
    assert calls == [] and (stub._stop_loss, stub._take_profit) == (97.0, 120.0)


def test_stop_exit_cancels_closes_and_latches_until_flat():
    stub, calls, state = _trade_stub(flat=False)
    stub._in_trade, stub._direction, stub._stop_loss, stub._take_profit = True, 1, 95.0, 115.0
    assert stub._manage_trade(100.0, 94.9) is True
    assert stub._latch_exit() is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._in_trade is False
    state["flat"], state["pending"] = True, True
    assert stub._latch_exit() is True and stub._exit_pending is True
    state["pending"] = False
    assert stub._latch_exit() is False and stub._exit_pending is False


def test_short_stop_is_signal_bar_high():
    stub, _, _ = _trade_stub(flat=False)
    stub._in_trade, stub._direction, stub._stop_loss, stub._take_profit = True, -1, 105.0, 85.0
    assert stub._manage_trade(104.9, 95.0) is False
    assert stub._manage_trade(105.0, 95.0) is True


@pytest.mark.parametrize("case", ["no_trade_state", "no_record"])
def test_restart_untracked_position_is_latch_closed_without_entry(case):
    stub, calls, state = _trade_stub(flat=False)
    if case == "no_record":
        stub._in_trade, stub._direction, stub._stop_loss, stub._take_profit = True, 1, 95.0, 115.0
        stub.cache.positions_open = lambda **kw: [] if state["flat"] or kw.get("strategy_id") else [object()]
    stub._untracked_position = MethodType(S._untracked_position, stub)
    stub._update_indicator = lambda close: None
    stub.bollinger = SimpleNamespace(initialized=False, upper=101.0, lower=99.0)
    stub.config = SimpleNamespace(instrument_id=INSTRUMENT, bar_type="bar", body_ratio_min=0.1,
                                  risk_reward_ratio=3.0)
    bar = SimpleNamespace(bar_type="bar", ts_event=0, open=SimpleNamespace(as_double=lambda: 100.0),
                          high=SimpleNamespace(as_double=lambda: 101.0),
                          low=SimpleNamespace(as_double=lambda: 99.0),
                          close=SimpleNamespace(as_double=lambda: 100.5))
    S.on_bar(stub, bar)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._in_trade is False
    S.on_bar(stub, bar)
    assert calls[-1] == ("close", INSTRUMENT, True)
    assert not [c for c in calls if c[0] == "submit"]


def _config(**overrides):
    return DynamicBollingerPsarStrategyConfig(**{**_preset()["strategy"], **overrides})


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicBollingerPsarStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicBollingerPsarStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1 BTC at the 2026-05-22..2026-08-20 median daily close 63939.3.
    assert strategy.config.order_fraction == pytest.approx(63939.3 / 100000.0, abs=1e-4)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
