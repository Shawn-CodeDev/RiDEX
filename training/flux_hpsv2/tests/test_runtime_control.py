import json
from unittest.mock import Mock

import pytest

from ridex_flux import runtime
from ridex_flux.progress import Progress


def test_host_collectives_use_cpu_control_group(monkeypatch):
    group = object()
    monkeypatch.setattr(runtime, '_control_group', group)
    monkeypatch.setattr(runtime.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(runtime.dist, 'get_world_size', lambda: 2)
    barrier = Mock()
    monkeypatch.setattr(runtime.dist, 'barrier', barrier)
    def all_gather(output, value, *, group):
        assert group is runtime.control_group()
        output[:] = [value, value]
    monkeypatch.setattr(runtime.dist, 'all_gather_object', all_gather)
    runtime.barrier()
    barrier.assert_called_once_with(group=group)
    assert runtime.gather({'rank': 0}) == [{'rank': 0}, {'rank': 0}]


def test_control_group_must_be_explicit(monkeypatch):
    monkeypatch.setattr(runtime, '_control_group', None)
    monkeypatch.setattr(runtime.dist, 'is_initialized', lambda: True)
    with pytest.raises(RuntimeError, match='CPU control group'):
        runtime.control_group()


def test_initialize_groups(monkeypatch):
    monkeypatch.setenv('WORLD_SIZE', '2')
    monkeypatch.setattr(runtime, '_control_group', None)
    init, new = Mock(), Mock(return_value='host')
    monkeypatch.setattr(runtime.dist, 'init_process_group', init)
    monkeypatch.setattr(runtime.dist, 'new_group', new)
    runtime.initialize_distributed()
    assert init.call_args.args == ('nccl',)
    assert new.call_args.kwargs['backend'] == 'gloo'
    assert runtime._control_group == 'host'


def test_rank_progress_reports_completed_work(tmp_path):
    progress = Progress(tmp_path, 1, 8, stack_timeout=0)
    progress.update('model_load', detail='optimizer')
    progress.update('evaluation', epoch=0, completed=16, total=150)
    progress.close()
    record = json.loads((tmp_path / 'progress' / 'rank_1.json').read_text())
    assert (record['rank'], record['world'], record['phase']) == (1, 8, 'evaluation')
    assert (record['epoch'], record['completed'], record['total']) == (0, 16, 150)


def test_serialized_load_each_rank_has_same_control_calls(monkeypatch):
    collective = Mock(return_value=[None, None])
    monkeypatch.setattr(runtime, 'gather', collective)
    factory = Mock(return_value='model')
    assert runtime.serialized_load(factory, rank=1, world=2) == 'model'
    factory.assert_called_once_with()
    assert collective.call_count == 2


def test_serialized_load_broadcasts_loader_failure(monkeypatch):
    collective = Mock(side_effect=lambda error: [error])
    monkeypatch.setattr(runtime, 'gather', collective)
    factory = Mock(side_effect=ValueError('fixture failure'))
    with pytest.raises(RuntimeError, match='rank 0: ValueError: fixture failure'):
        runtime.serialized_load(factory, rank=0, world=1)


def test_serialized_load_peer_fails_without_loading(monkeypatch):
    monkeypatch.setattr(runtime, 'gather', lambda error: ['rank 0: failure', None])
    factory = Mock()
    with pytest.raises(RuntimeError, match='rank 0: failure'):
        runtime.serialized_load(factory, rank=1, world=2)
    factory.assert_not_called()
