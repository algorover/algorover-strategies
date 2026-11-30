import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.bollinger_band_breakout import BollingerBandBreakout, BollingerBandBreakoutConfig


class PresetWarmupTests(unittest.TestCase):
    def test_default_history_is_long_enough_to_initialize_bands(self):
        values = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text())["strategy"]
        config = BollingerBandBreakoutConfig(**{
            **values,
            "instrument_id": InstrumentId.from_str(values["instrument_id"]),
            "bar_type": BarType.from_str(values["bar_type"]),
        })
        strategy = BollingerBandBreakout(config)
        # 按预设周期换算实际可投递根数，直接检查原策略指标而非仅比较配置常量。
        bars = int(config.warmup_days * 86400 / config.bar_type.spec.timedelta.total_seconds())
        for _ in range(bars):
            strategy._update_indicator_state(100.0)
        self.assertTrue(strategy.bollinger.initialized)
