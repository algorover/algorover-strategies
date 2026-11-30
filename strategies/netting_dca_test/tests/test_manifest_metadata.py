"""只验证包声明与源码身份，不代表当前 benchmark 或模拟盘已验收。"""

import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts' / 'publishing'))

from dataset_archive import strategy_source_sha256
from strategy_artifacts.core import directory_entries, validate_manifest_v2_extensions


class ManifestMetadataTests(unittest.TestCase):
    def test_admission_describes_current_source(self):
        entries = directory_entries(ROOT / 'strategies' / 'netting_dca_test')
        manifest = json.loads(entries['marketplace.json'])
        preset = json.loads(entries['configs/default.json'])
        # 省略声明沿用 Host 的 auto / 不接管默认值，避免改变其他交易所的恢复语义。
        self.assertEqual(manifest['live_capabilities']['resume'], 'stateful')
        self.assertEqual(manifest['distribution'], 'none')
        self.assertEqual(manifest['v2_admission']['strategy_source_sha256'], strategy_source_sha256(entries))
        self.assertEqual(manifest['v2_admission']['preset_sha256'], hashlib.sha256(entries['configs/default.json']).hexdigest())
        self.assertTrue(all(check['result'] == 'pending' for check in manifest['v2_admission']['checks'].values()))
        validate_manifest_v2_extensions(manifest, preset, entries=entries)

if __name__ == '__main__':
    unittest.main()
