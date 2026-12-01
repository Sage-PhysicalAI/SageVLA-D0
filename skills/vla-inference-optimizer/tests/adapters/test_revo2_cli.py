import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
ENTRYPOINTS = ('a15_native', 'revo2_serve', 'revo2_readapt', 'revo2_trials',
               'revo2_accept', 'revo2_batch', 'revo2_report', 'revo2_deliver')


def cli(name, *args, cwd):
    # Exclude installed packages: argument handling must precede model imports.
    return subprocess.run([sys.executable, '-B', '-S', str(TOOLS / (name + '.py')),
                           *map(str, args)], cwd=cwd, capture_output=True, text=True)


@pytest.fixture
def resources(tmp_path):
    result = {}
    for name in ('target', 'source', 'checkpoint', 'vlm_path', 'output'):
        result[name] = tmp_path / (name + ' with spaces')
        result[name].mkdir()
    service = result['target'] / 'EmbodiedDeployment/playground/policy/internvla_a15_server.py'
    service.parent.mkdir(parents=True)
    service.write_text('raise AssertionError("must not import service during argument validation")\n')
    result['service'] = service
    return result


def bindings(resources):
    args = ['--model', 'revo2_base']
    for name in ('target', 'source', 'checkpoint', 'vlm_path'):
        args += ['--' + name.replace('_', '-'), str(resources[name])]
    return args


@pytest.mark.parametrize('name', ENTRYPOINTS)
def test_help_and_missing_arguments_without_model_dependencies(name, tmp_path):
    help_result = cli(name, '--help', cwd=tmp_path)
    assert help_result.returncode == 0, help_result.stderr
    missing = cli(name, cwd=tmp_path)
    assert missing.returncode == 2
    assert 'required' in missing.stderr and 'Traceback' not in missing.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('name', ('a15_native', 'revo2_serve', 'revo2_readapt',
                                  'revo2_trials', 'revo2_accept'))
def test_missing_resource_and_wrong_target_fail_before_model_import(name, resources, tmp_path):
    args = bindings(resources)
    if name == 'revo2_serve':
        args += ['--backend', 'native']
    if name in ('revo2_readapt', 'revo2_trials', 'revo2_accept'):
        args += ['--output', str(resources['output'])]
    args[args.index('--checkpoint') + 1] = str(tmp_path / 'missing checkpoint')
    result = cli(name, *args, cwd=tmp_path)
    assert result.returncode == 2 and '--checkpoint' in result.stderr
    assert 'directory does not exist' in result.stderr and 'Traceback' not in result.stderr
    args[args.index('--checkpoint') + 1] = str(resources['checkpoint'])
    args[args.index('--target') + 1] = str(resources['source'])
    result = cli(name, *args, cwd=tmp_path)
    assert result.returncode == 2 and 'service entry' in result.stderr
    assert not list(resources['output'].iterdir())


def test_native_entry_delivers_explicit_resources_to_external_loader(resources, tmp_path):
    record = tmp_path / 'loader.json'
    resources['service'].write_text('''
import json
from pathlib import Path
from types import SimpleNamespace

class InternVLAPolicyAdapter:
    @staticmethod
    def from_checkpoint(checkpoint, **kwargs):
        Path(RECORD).write_text(json.dumps(dict(checkpoint=str(checkpoint),
                                               **{k: str(v) for k, v in kwargs.items()})))
        return SimpleNamespace(policy=SimpleNamespace(model=SimpleNamespace(
            config=SimpleNamespace(inference_backend=kwargs['inference_backend']))))

class PolicyServer:
    def __init__(self, adapter):
        self.metadata = {}

async def serve_forever(server, host, port):
    assert host == '127.0.0.1'
    assert server.metadata['acceleration'] == 'native'
'''.replace('RECORD', repr(str(record))))
    result = cli('a15_native', *bindings(resources), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(record.read_text()) == dict(
        checkpoint=str(resources['checkpoint']), internvla_src=str(resources['source']),
        vlm_path=str(resources['vlm_path']), inference_backend='standard')


def test_graph_config_errors_precede_service_loading(resources, tmp_path):
    result = cli('revo2_serve', *bindings(resources), '--backend', 'graph', cwd=tmp_path)
    assert result.returncode == 2 and 'requires an explicit --config' in result.stderr
    config = tmp_path / 'graph.json'
    config.write_text(json.dumps(dict(model='revo2_force', structures=[], operators=[])))
    result = cli('revo2_serve', *bindings(resources), '--backend', 'graph', '--config', config, cwd=tmp_path)
    assert result.returncode == 2 and 'model mismatch' in result.stderr


@pytest.mark.parametrize('phase', ('final', 'witness', 'shapes', 'services', 'probes'))
def test_batch_manifest_paths_and_child_bindings_survive_other_cwd(phase, resources, tmp_path):
    manifest = tmp_path / 'runs.json'
    run = {name: path.name for name, path in resources.items() if name != 'service'}
    run['model'] = 'revo2_base'
    manifest.write_text(json.dumps({'runs': [run]}))
    other_cwd = tmp_path / 'elsewhere'
    other_cwd.mkdir()
    logs = tmp_path / 'batch logs'
    result = cli('revo2_batch', '--runs', manifest, '--output', logs,
                 '--phase', phase, '--samples', '7', '--warmups', '2', '--port', '19001',
                 '--dry-run', cwd=other_cwd)
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)
    assert len(rows) == (3 if phase == 'probes' else 1)
    for row in rows:
        cmd = row['command']
        for name, path in resources.items():
            if name != 'service':
                assert cmd[cmd.index('--' + name.replace('_', '-')) + 1] == str(path)
        assert cmd[cmd.index('--samples') + 1] == '7'
        assert cmd[cmd.index('--port') + 1] == '19001'
    assert not logs.exists()
    assert not list(resources['output'].iterdir())


def test_service_subprocess_command_keeps_checkpoint_and_vlm(resources, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    accept = importlib.import_module('revo2_accept')
    args = SimpleNamespace(model='revo2_force', port=19101,
                           **{k: v for k, v in resources.items() if k != 'service'})
    config = resources['output'] / 'acceptance/config.json'
    for backend in ('native', 'graph'):
        cmd = accept.service_command(args, backend, config if backend == 'graph' else None)
        for field in ('target', 'source', 'checkpoint', 'vlm_path'):
            assert cmd[cmd.index('--' + field.replace('_', '-')) + 1] == str(resources[field])
        assert cmd[cmd.index('--model') + 1] == 'revo2_force'
        assert ('--config' in cmd) == (backend == 'graph')


def test_delivery_manifest_needs_no_model_assets_and_external_evidence_paths_work(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    helper = importlib.import_module('_revo2_cli')
    run = tmp_path / 'separate run'
    run.mkdir()
    manifest = tmp_path / 'delivery.json'
    manifest.write_text(json.dumps({'runs': [{'model': 'revo2_base', 'output': run.name}]}))
    runs = helper.load_runs(manifest, resources=False)
    assert runs[0].output == run
    with pytest.raises(ValueError, match='requires'):
        helper.load_runs(manifest, resources=True)
    assert helper.artifact_path(run / 'numerics.json') == str(run / 'numerics.json')
    assert helper.artifact_path(helper.ROOT / 'experiments/run/numerics.json') == 'experiments/run/numerics.json'


@pytest.mark.parametrize('name,flag,value', [
    ('revo2_readapt', '--samples', '0'), ('revo2_trials', '--warmups', '-1'),
    ('revo2_accept', '--samples', '-1'), ('a15_native', '--port', '0'),
    ('revo2_serve', '--port', '65536'), ('revo2_batch', '--samples', '0'),
])
def test_invalid_measurement_arguments_fail_before_imports(name, flag, value, resources, tmp_path):
    args = bindings(resources)
    if name in ('revo2_readapt', 'revo2_trials', 'revo2_accept'):
        args += ['--output', str(resources['output'])]
    if name == 'revo2_serve':
        args += ['--backend', 'native']
    if name == 'revo2_batch':
        manifest = tmp_path/'runs.json'
        manifest.write_text('{}')
        args = ['--runs', str(manifest), '--output', str(resources['output']), '--phase', 'final', '--dry-run']
    result = cli(name, *args, flag, value, cwd=tmp_path)
    assert result.returncode == 2 and flag in result.stderr
    assert 'Traceback' not in result.stderr
    assert not list(resources['output'].iterdir())
