"""Restrict the temporary package endpoint to its fixed paths and byte counts."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def endpoint(tmp_path,monkeypatch):
    path=Path(__file__).resolve().parents[1]/'experiments/gpu/lab/runtime_transfer_server.py'
    spec=importlib.util.spec_from_file_location('runtime_transfer_test_server',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    setup=tmp_path/'setup';setup.mkdir()
    project=tmp_path/'project';project.mkdir()
    config=tmp_path/'manifest.json'
    files={'wheels/example.whl':{'bytes':3,'sha256':hashlib.sha256(b'abc').hexdigest()}}
    config.write_text(json.dumps({'files':files}))
    monkeypatch.setattr(module,'SETUP',setup);monkeypatch.setattr(module,'PROJECT',project)
    monkeypatch.setattr(module,'CONFIG',config)
    monkeypatch.setattr(module.os,'getuid',lambda:1045,raising=False)
    return module,files,setup


def request(module,monkeypatch,header,body=b''):
    monkeypatch.setattr(module.sys,'stdin',SimpleNamespace(buffer=io.BytesIO(json.dumps(header).encode()+b'\n'+body)))
    output=io.StringIO();monkeypatch.setattr(module.sys,'stdout',output)
    module.main()
    return json.loads(output.getvalue())


def test_rejects_non_allowlisted_and_traversal_paths(endpoint):
    module,files,setup=endpoint
    with pytest.raises(ValueError):module.target('../private/models.env',files)
    with pytest.raises(ValueError):module.target('../escape',{'../escape':{}})
    assert not (setup.parent/'escape').exists()


@pytest.mark.parametrize('offset',[-1,4,True])
def test_rejects_offset_outside_declared_file(endpoint,monkeypatch,offset):
    module,files,setup=endpoint
    with pytest.raises(ValueError):request(module,monkeypatch,{'action':'upload','name':'wheels/example.whl','offset':offset},b'abc')
    assert not (setup/'wheels/example.whl').exists()


def test_disconnect_retains_prefix_and_resume_verifies_full_hash(endpoint,monkeypatch):
    module,files,setup=endpoint
    with pytest.raises(RuntimeError):request(module,monkeypatch,{'action':'upload','name':'wheels/example.whl','offset':0},b'a')
    assert (setup/'wheels/example.whl').read_bytes()==b'a'
    result=request(module,monkeypatch,{'action':'upload','name':'wheels/example.whl','offset':1},b'bc')
    assert result['sha256_verified'] and (setup/'wheels/example.whl').read_bytes()==b'abc'


def test_refuses_package_writes_after_experiment_started(endpoint,monkeypatch):
    module,files,setup=endpoint
    (module.PROJECT/'started.json').write_text('{}')
    with pytest.raises(RuntimeError):request(module,monkeypatch,{'action':'upload','name':'wheels/example.whl','offset':0},b'abc')
    assert not (setup/'wheels/example.whl').exists()
