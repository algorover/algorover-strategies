from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rb_obv_coppock_cmo_strategy.strategy import RbObvCoppockCmoStrategy
from strategies.rb_obv_coppock_cmo_strategy.strategy import RbObvCoppockCmoStrategyConfig
from strategies.rb_obv_coppock_cmo_strategy.strategy import chande_momentum
from strategies.rb_obv_coppock_cmo_strategy.strategy import decide_action
from strategies.rb_obv_coppock_cmo_strategy.strategy import trade_signal
from strategies.rb_obv_coppock_cmo_strategy.strategy import weighted_moving_average


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def source_default_config(**overrides) -> RbObvCoppockCmoStrategyConfig:
    """Construct a config using the numeric defaults from the FMZ source."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "cmo_period": 14,
        "coppock_long": 14,
        "coppock_short": 11,
        "coppock_wma": 10,
        "cmo_buy_threshold": 50,
        "cmo_sell_threshold": -50,
        "warmup_days": 30,
    }
    values.update(overrides)
    return RbObvCoppockCmoStrategyConfig(**values)


class RbObvCoppockCmoStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = RbObvCoppockCmoStrategy(source_default_config())
        self.assertEqual(strategy.config.cmo_period, 14)
        self.assertEqual(strategy.config.coppock_long, 14)
        self.assertEqual(strategy.config.coppock_short, 11)
        self.assertEqual(strategy.config.coppock_wma, 10)
        self.assertEqual(strategy.config.cmo_buy_threshold, 50)
        self.assertEqual(strategy.config.cmo_sell_threshold, -50)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        values = dict(document["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = RbObvCoppockCmoStrategyConfig(**values)
        strategy = RbObvCoppockCmoStrategy(config)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(strategy.config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy.config.bar_type), market["bar_type"])
        self.assertGreater(strategy.config.warmup_days, 0)

    def test_cmo_matches_gain_loss_definition(self) -> None:
        self.assertAlmostEqual(chande_momentum([2.0, 1.0], [0.0, 1.0]), 50.0)
        self.assertEqual(chande_momentum([0.0, 0.0], [0.0, 0.0]), 0.0)

    def test_wma_weights_newest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0]), 14.0 / 6.0)
        with self.assertRaises(ValueError):
            weighted_moving_average([])

    def test_trade_signals_preserve_fmz_direction_and_thresholds(self) -> None:
        self.assertEqual(
            trade_signal(
                obv=11.0,
                previous_obv=10.0,
                coppock=2.0,
                previous_coppock=1.0,
                cmo=51.0,
                cmo_buy_threshold=50,
                cmo_sell_threshold=-50,
            ),
            (True, False),
        )
        self.assertEqual(
            trade_signal(
                obv=9.0,
                previous_obv=10.0,
                coppock=-2.0,
                previous_coppock=-1.0,
                cmo=-51.0,
                cmo_buy_threshold=50,
                cmo_sell_threshold=-50,
            ),
            (False, True),
        )

    def test_position_lifecycle_is_long_only(self) -> None:
        self.assertEqual(decide_action(buy_signal=True, sell_signal=False, is_long=False), "enter_long")
        self.assertIsNone(decide_action(buy_signal=True, sell_signal=False, is_long=True))
        self.assertEqual(decide_action(buy_signal=False, sell_signal=True, is_long=True), "exit_long")
        self.assertIsNone(decide_action(buy_signal=False, sell_signal=True, is_long=False))

    def test_invalid_thresholds_and_warmup_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RbObvCoppockCmoStrategy(source_default_config(cmo_buy_threshold=-50))
        with self.assertRaises(ValueError):
            RbObvCoppockCmoStrategy(source_default_config(warmup_days=1))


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
from strategies.rb_obv_coppock_cmo_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Cls = strategy_module.RbObvCoppockCmoStrategy
CfgCls = strategy_module.RbObvCoppockCmoStrategyConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._position_quantity(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    fraction = _preset()["strategy"]["order_fraction"]
    assert one == pytest.approx(100000.0 * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "rb-obv-coppock-cmo-strategy"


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
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(95000.0)  # Current recommended preset budget.
    assert notional >= 20.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_discovery_resolves_v3_package():
    descriptor = resolve_strategy("rb_obv_coppock_cmo_strategy", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Cls
    assert descriptor.config_cls is CfgCls


def _sbar(high, low, close):
    return SimpleNamespace(
        bar_type="BT",
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _stub(*, long=False, pending=False, positions=None, signals=None):
    calls = []
    st = {"flat": not long, "pending": pending, "positions": positions or []}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": "BT"}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), _exit_pending=False,
        portfolio=SimpleNamespace(is_flat=lambda i: st["flat"], is_net_long=lambda i: not st["flat"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
        _update_indicators=lambda bar: signals,
    )
    stub._has_pending_orders = lambda: st["pending"]
    for name in ("_latch_exit", "_stop_required"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def test_entry_signal_enters_and_pending_blocks():
    stub, calls, _ = _stub(signals=(True, False))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub, calls, _ = _stub(signals=(True, False), pending=True)
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == []


def test_stop_touch_latches_reduce_only_exit_until_flat_without_entry():
    stub, calls, st = _stub(long=True, positions=[SimpleNamespace(avg_px_open=100.0)], signals=(True, False))
    Cls.on_bar(stub, _sbar(101.0, 92.0, 93.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    st.update(flat=True, pending=True, positions=[])
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True
    st["pending"] = False
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    stub, calls, _ = _stub(long=True, positions=[], signals=(False, False))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _stub(long=True, positions=[SimpleNamespace(avg_px_open=100.0)], signals=(False, False))
    Cls.on_bar(stub, _sbar(101.0, 92.01, 95.0))
    assert calls == []
    assert strategy_module.stop_loss_hit(100.0, 92.0, 8.0)
    assert not strategy_module.stop_loss_hit(100.0, 92.01, 8.0)
