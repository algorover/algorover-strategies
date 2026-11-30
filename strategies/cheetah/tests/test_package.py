"""Repository format and identity checks, without inventing historical evidence."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import unittest

PACKAGE=Path(__file__).resolve().parents[1]
ROOT=PACKAGE.parents[1]
sys.path.insert(0,str(ROOT/'scripts/publishing'))
from dataset_archive import strategy_source_sha256
from strategy_artifacts.core import (
    PublishError, directory_entries, validate_package_contents,
    validate_manifest_v2_extensions, validate_venue_support, validate_translations,
    validate_v2_manifest, load_exchange_compatibility,
)


class PackageTests(unittest.TestCase):
    def test_repository_static_contracts(self):
        e=directory_entries(PACKAGE);m=json.loads(e['marketplace.json']);c=json.loads(e['configs/default.json'])
        validate_package_contents(e)
        validate_manifest_v2_extensions(m,c,entries=e)
        validate_venue_support(m,e);validate_translations(m['translations'])
        load_exchange_compatibility(PACKAGE.name,PACKAGE)
        if m['benchmark']:
            validate_v2_manifest(m,e)
        else:
            with self.assertRaisesRegex(PublishError,'^manifest benchmark reference is invalid$'):
                validate_v2_manifest(m,e)

    def test_identity_and_no_fabricated_benchmark(self):
        e=directory_entries(PACKAGE);m=json.loads(e['marketplace.json']);a=m['v2_admission']
        self.assertEqual(a['strategy_source_sha256'],strategy_source_sha256(e))
        self.assertEqual(a['preset_sha256'],hashlib.sha256(e['configs/default.json']).hexdigest())
        self.assertEqual(m['distribution'],'none')
        if m['benchmark']:
            self.assertTrue(m['benchmark']['run_id'])
            validate_v2_manifest(m,e)
        self.assertEqual(a['consumption_status'], 'publishable')
        self.assertTrue(all(x['result']=='passed' for x in a['checks'].values()))

    def test_each_parameter_has_one_authority(self):
        e=directory_entries(PACKAGE);m=json.loads(e['marketplace.json']);c=json.loads(e['configs/default.json'])
        definitions={d['name']:d for d in m['parameter_definitions']}
        self.assertEqual(set(definitions),set(c['strategy']))
        self.assertEqual({k for k,v in definitions.items() if v['editable']},
                         {'initial_capital','leverage','order_fraction','max_equivalent_leverage'})
        for v in c['backtest']['venues'].values():
            self.assertEqual(v['starting_balance'],c['strategy']['initial_capital'])
            self.assertEqual(v['default_leverage'],c['strategy']['leverage'])
            self.assertEqual(v['oms_type'],'NETTING')

    def test_all_sizing_calls_supply_actual_exposure(self):
        calls=[]
        for path in PACKAGE.glob('*.py'):
            tree=ast.parse(path.read_text())
            calls.extend(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='capital_fraction_decision')
        self.assertTrue(calls)
        for call in calls:
            args={v.arg:v.value for v in call.keywords}
            for key in ('current_equity','current_gross_exposure','reserved_open_order_exposure'):
                self.assertIn(key,args);self.assertNotIsInstance(args[key],ast.Constant)

    def test_runtime_discovery_surface(self):
        from algorover_backtest_core.discovery import resolve_strategy, instantiate_config_class
        e=directory_entries(PACKAGE);c=json.loads(e['configs/default.json'])
        desc=resolve_strategy(PACKAGE.name,strategies_root=PACKAGE.parent)
        config=instantiate_config_class(desc.config_cls,c['strategy'])
        self.assertIsInstance(desc.strategy_cls(config),desc.strategy_cls)
