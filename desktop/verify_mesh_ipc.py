"""Check the desktop mesh rendezvous with in-memory messages and no solver."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app_desktop as app
import progress


def worker_protocol():
    runtime = app._SolverRuntime()
    runtime._loaded = True
    runtime._progress = progress
    overlay = {'data': 'x' * 4000}

    def run(data, preview):
        assert not preview and progress.mesh_active()
        for pause in data['pauses']:
            progress.publish_mesh({'overlay': overlay}, pause)
        return {'done': True}

    runtime._engine = SimpleNamespace(run=run)
    runtime._submodel = SimpleNamespace(run_submodel_ui=lambda data: run(data, False))
    pipe, resume = Mock(), Mock()
    pipe.recv.side_effect = [('a', 'run', b'{"pauses":[false,true,true]}'),
                             ('b', 'run', b'{"pauses":[]}'),
                             ('c', 'submodel', b'{"pauses":[false]}'), EOFError()]
    resume.recv.side_effect = [('a', 'second'), ('a', 'second')]
    with patch.object(app, '_SolverRuntime', return_value=runtime), \
            patch.object(app.secrets, 'token_hex', side_effect=['first', 'second', 'third', 'fourth']):
        app._solver_child(pipe, resume)
    messages = [call.args[0] for call in pipe.send.call_args_list]
    assert [m[0] for m in messages] == ['mesh', 'mesh', 'mesh', 'error', 'result', 'mesh', 'result']
    assert [m[2][:2] for m in messages[:3]] == [('first', False), ('second', True), ('third', True)]
    assert resume.recv.call_count == 2
    assert messages[4][1] == 'b' and json.loads(messages[4][2][0]) == {'done': True}
    assert messages[5] == ('mesh', 'c', ('fourth', False, {'overlay': overlay}))
    assert messages[6][1] == 'c' and json.loads(messages[6][2][0]) == {'done': True}
    assert not progress.mesh_active()
    pipe.close.assert_called_once()
    resume.close.assert_called_once()


def parent_protocol():
    with patch.object(app, 'RuntimeTelemetrySampler'):
        runtime = app._ProcessRuntime()
    runtime.worker, runtime.pipe, runtime._resume_writer = Mock(), Mock(), Mock()
    runtime.worker.is_alive.return_value = True
    runtime._sampler.snapshot.return_value = (None, None, {})
    payload = {'overlay': {'data': 'x' * 4000}}

    def messages():
        yield 'mesh', 'old', ('stale', True, payload)
        assert not runtime.status_snapshot()['progress']['mesh_ready']
        yield 'mesh', 'job', ('one', False, payload)
        assert not runtime.resume_mesh('job', 'one')
        yield 'mesh', 'job', ('two', True, payload)
        view = runtime.status_snapshot()['progress']
        assert view['mesh_ready'] and view['mesh_paused'] and view['mesh_id'] == 'two'
        assert 'overlay' not in json.dumps(view)
        assert runtime.take_mesh('job', 'one') is None and runtime.take_mesh('old', 'two') is None
        assert not runtime.resume_mesh('old', 'two') and not runtime.resume_mesh('job', 'one')
        with ThreadPoolExecutor(4) as pool:
            taken = list(pool.map(lambda _: runtime.take_mesh('job', 'two'), range(8)))
            assert [t for t in taken if t] == [dict(job_id='job', mesh_id='two', paused=True, payload=payload)]
            view = runtime.status_snapshot()['progress']
            assert not view['mesh_ready'] and view['mesh_paused']
            assert sum(pool.map(lambda _: runtime.resume_mesh('job', 'two'), range(8))) == 1
        assert not runtime.status_snapshot()['progress']['mesh_paused']
        runtime._resume_writer.send.assert_called_once_with(('job', 'two'))
        yield 'result', 'job', (b'{}', None)

    def pure_thermal():
        yield 'mesh', 'thermal', ('board', False, payload)
        view = runtime.status_snapshot()['progress']
        assert view['action'] == 'submodel' and view['mesh_ready'] and not view['mesh_paused']
        assert runtime.take_mesh('thermal', 'board') == dict(
            job_id='thermal', mesh_id='board', paused=False, payload=payload)
        assert not runtime.resume_mesh('thermal', 'board')
        yield 'result', 'thermal', (b'{}', None)

    runtime.pipe.recv.side_effect = messages()
    with patch.object(app, 'working_set_bytes', return_value=None):
        assert runtime.dispatch('run', b'{}', 'job') == (b'{}', None)
        assert runtime.take_mesh('job', 'two') is None and not runtime.resume_mesh('job', 'two')
        view = runtime.status_snapshot('job')
        assert view['progress'] is None and 'overlay' not in json.dumps(view['last_run'])
        runtime.pipe.recv.side_effect = pure_thermal()
        assert runtime.dispatch('submodel', b'{}', 'thermal') == (b'{}', None)
        runtime._resume_writer.send.assert_called_once_with(('job', 'two'))
        runtime.active = 'next'
        runtime.jobs['next'] = False
        runtime._active_progress = app._new_active_progress('next', 'run', 'CPU')
        runtime._active_progress.update(mesh_id='new', mesh_paused=True, _mesh_payload=payload)
        assert runtime.cancel('next')
        assert runtime.take_mesh('next', 'new') is None and not runtime.resume_mesh('next', 'new')
        runtime.worker.terminate.assert_called_once()


if __name__ == '__main__':
    worker_protocol()
    parent_protocol()
    print('PASS mesh IPC, generation isolation, concurrent take/resume, cancellation and cleanup')
