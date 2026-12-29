"""Run isolated desktop project-library and loopback regression checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import app_desktop, project_library as library
else:
    import app_desktop
    import project_library as library


PROJECT = dict(version='1.0.0', w=24, h=16, layers=2, cu=[35, 35],
               files=[dict(name='顶层.gtl', text='G04 PCB*')], sources=[['Q1', 1, 5, 5, 2, 2, 1]],
               electrical=dict(enabled=True, current_A=10), ecu=dict(enabled=False),
               savedSimulation=dict(data={'flux': [1, 2]}, fieldDataB64='AAAAAA=='),
               signalIntegrity=dict(frequency_kHz=20, receivers=['VCC']))
SAVE = dict(name='驱动板', category='控制器', notes='试验\n工况 A', favorite=True, project=PROJECT,
            summary=dict(layers=2, modes=['thermal', 'electrical', 'signal']))


def key(item):
    return {'id': item['id'], 'revision': item['revision']}


class ProjectLibrary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve() / '本地工程'
        env = patch.dict(os.environ, LOCALAPPDATA=str(root))
        env.start()
        self.addCleanup(env.stop)
        self.path = root / 'PCB-Thermal' / 'projects.sqlite3'
        self.assertEqual(self.path, library.library_path())

    def call(self, op, expected=200, **data):
        code, raw = library.handle_request(op, json.dumps(data).encode())
        obj = json.loads(raw)
        self.assertEqual(code, expected, obj if code != expected else None)
        if code != 200:
            self.assertTrue(obj['error'])
        return obj

    def test_catalogue(self):
        self.assertEqual(self.call('list')['items'], [])
        self.call('category', name='空分类')
        first = self.call('save', **SAVE)['item']
        self.assertTrue(first['favorite'])
        self.assertEqual(first['summary'], SAVE['summary'])
        self.assertIsNone(first['deletedAt'])
        self.assertEqual(first['sizeBytes'], len(library._json(PROJECT)))
        copy = self.call('copy', **key(first), name='对照')['item']
        self.assertNotEqual(first['id'], copy['id'])
        self.assertFalse(copy['favorite'])
        self.assertIsNone(self.call('get', id=copy['id'])['item']['lastOpenedAt'])
        opened = self.call('get', id=copy['id'], opened=True)['item']
        self.assertTrue(opened['lastOpenedAt'])
        self.assertEqual(opened, dict(copy, lastOpenedAt=opened['lastOpenedAt']))
        second = self.call('save', **key(first), **dict(SAVE, project=dict(PROJECT, w=32)))['item']
        self.assertEqual(second['createdAt'], first['createdAt'])
        self.assertEqual(self.call('get', id=first['id'])['project']['w'], 32)
        self.assertEqual(self.call('get', id=copy['id'])['project'], PROJECT)
        self.call('save', 409, **key(first), **SAVE)
        self.call('purge', 409, **key(second))
        trashed = self.call('trash', **key(second))['item']
        self.call('update', 409, **key(trashed), favorite=False)
        self.call('removeCategory', name='控制器')
        result = self.call('list')
        self.assertEqual(result['categories'], ['空分类'])
        self.assertEqual(result['location'], str(self.path.parent))
        by_id = {p['id']: p for p in result['items']}
        self.assertEqual(len(by_id), 2)
        self.assertTrue(all(p['category'] == '' for p in by_id.values()))
        self.assertEqual(by_id[copy['id']]['lastOpenedAt'], opened['lastOpenedAt'])
        self.assertEqual(by_id[copy['id']]['revision'], 2)
        self.assertTrue(by_id[first['id']]['deletedAt'])
        self.call('restore', 409, **key(trashed))
        restored = self.call('restore', **key(by_id[first['id']]))['item']
        self.assertIsNone(restored['deletedAt'])
        updated = self.call('update', **key(restored), name='归档', category='历史', favorite=False)['item']
        self.assertEqual(updated['notes'], SAVE['notes'])
        self.assertIn('历史', self.call('list')['categories'])
        pending = self.call('trash', **key(updated))['item']
        self.assertTrue(self.call('purge', **key(pending))['ok'])
        self.call('get', 404, id=pending['id'])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT id FROM documents').fetchall(), [(copy['id'],)])

    def test_concurrent_writes(self):
        start = self.call('save', **SAVE)['item']
        def write(i):
            obj = dict(**key(start), name='同一编辑基线', project=dict(PROJECT, w=i))
            return library.handle_request('save', json.dumps(obj).encode())[0]
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(sorted(pool.map(write, range(1, 5))), [200, 409, 409, 409])
        self.assertEqual(self.call('get', id=start['id'])['item']['revision'], 2)

    def test_remove_category_with_active_editor(self):
        a = self.call('save', **SAVE)['item']
        b = self.call('save', **key(a), **dict(SAVE, project=dict(PROJECT, w=64), category='第二版'))['item']
        stale = self.call('removeCategory', name=a['category'], **key(a))
        self.assertEqual(stale, {'ok': True})
        self.call('save', 409, **key(a), **SAVE)
        self.assertEqual(self.call('get', id=a['id'])['project']['w'], 64)
        changed = self.call('removeCategory', name=b['category'], **key(b))['item']
        self.assertEqual(changed['category'], '')
        self.assertEqual(changed['revision'], b['revision']+1)
        self.assertEqual(changed, self.call('get', id=a['id'])['item'])

    def test_large_document_and_rollback(self):
        data = dict(SAVE, project=dict(PROJECT, files=[dict(name='a.gtl', text='x'*2**20)]))
        first = self.call('save', **data)['item']
        self.assertLess(len(library.handle_request('list', b'{}')[1]), 2048)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TRIGGER fail BEFORE UPDATE ON documents BEGIN SELECT RAISE(ABORT,'fault'); END;")
        changed = self.call('update', **key(first), notes='仅改备注')['item']
        self.call('save', 500, **key(changed), **dict(SAVE, category='不会创建'))
        self.assertEqual(self.call('list')['categories'], [SAVE['category']])
        self.assertEqual(self.call('get', id=first['id']), dict(item=changed, project=data['project']))

    def test_invalid_input(self):
        for raw in (b'', b'[]', b'{"name":'):
            self.assertEqual(library.handle_request('save', raw)[0], 400)
        for extra in (dict(name='   '), dict(category='x'*61), dict(notes='x'*2001), dict(favorite='false'),
                      dict(project=[]), dict(project={'files': [None]}), dict(project={'w': float('nan')}),
                      dict(project={'sources': [['Q1']]}), dict(project={'probes': ['invalid']}),
                      dict(summary={'field': 'x'*65536}), dict(project={'w': 12, 'version': '2.0.0'})):
            self.call('save', 400, **dict(SAVE, **extra))
        first = self.call('save', **SAVE)['item']
        self.call('update', 400, **key(first), summary={'unexpected': True})
        self.call('trash', 400, id=first['id'], revision=True)
        self.call('save', 400, id=first['id'], **SAVE)
        self.call('get', 400, id='../invalid')
        self.assertEqual(self.call('list')['items'], [first])

    def test_version_guard(self):
        first = self.call('save', **SAVE)['item']
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('PRAGMA user_version=99')
        self.call('save', 409, **key(first), **dict(SAVE, name='拒绝降级'))
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT name FROM projects').fetchone()[0], SAVE['name'])
            self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0], 99)

    def test_http_restart(self):
        @contextmanager
        def session():
            with patch.object(app_desktop.secrets, 'token_urlsafe', return_value='test-session'):
                server, port, runtime = app_desktop.start_server()
            def post(op, obj, expected=200, **extra):
                headers = {'X-Desktop-Token': 'test-session', 'X-Requested-With': 'BLDC-Thermal-Desktop',
                           'Content-Type': 'application/json', **extra}
                with closing(HTTPConnection('127.0.0.1', port, timeout=10)) as client:
                    client.request('POST', '/api/projects/'+op, json.dumps(obj).encode(), headers)
                    response = client.getresponse()
                    self.assertEqual(response.status, expected)
                    reply = json.loads(response.read())
                    if expected != 200:
                        self.assertTrue(reply['error'])
                    return reply
            try:
                yield post
                self.assertIsNone(runtime.worker)
            finally:
                server.shutdown()

        with session() as post:
            post('list', {}, 403, **{'X-Desktop-Token': ''})
            post('save', SAVE, 403, **{'X-Requested-With': ''})
            post('list', {}, 403, Origin='https://example.invalid')
            post('invalid', {}, 404)
            post('list', {'oversized': 'x'*65536}, 413)
            self.assertFalse(self.path.exists())
            initial = post('save', SAVE)['item']
        with session() as post:
            self.assertEqual(post('list', {})['items'], [initial])
            self.assertEqual(post('get', {'id': initial['id']})['project'], PROJECT)
            post('trash', key(initial))
            post('save', {**key(initial), **SAVE}, 409)


if __name__ == '__main__':
    unittest.main(verbosity=2)
