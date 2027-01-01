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
from unittest.mock import Mock, patch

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
        changed = self.call('update', **key(first), notes='仅改备注')['item']
        change = library._change

        def fail_document_update(db, *args):
            db.execute("CREATE TEMP TRIGGER fail BEFORE UPDATE ON documents BEGIN SELECT RAISE(ABORT,'fault'); END;")
            return change(db, *args)

        with patch.object(library, '_change', fail_document_update):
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

    def test_existing_foreign_or_damaged_database_is_never_initialized(self):
        self.path.parent.mkdir(parents=True)
        for schema in ('', 'CREATE TABLE other(id TEXT)',
                       'CREATE TABLE projects(id,updatedAt); CREATE TABLE documents(id);'
                       'CREATE TABLE categories(name); PRAGMA user_version=1',
                       ';'.join(library.SCHEMA).replace('body BLOB NOT NULL', 'body TEXT') + '; PRAGMA user_version=2',
                       ';'.join(library.SCHEMA) + '; PRAGMA user_version=2; CREATE TRIGGER unwanted '
                       'AFTER INSERT ON projects BEGIN DELETE FROM documents; END'):
            with self.subTest(schema=schema):
                with closing(sqlite3.connect(self.path)) as db:
                    db.executescript(schema)
                before = self.path.read_bytes()
                self.call('list', 400)
                self.call('save', 400, **SAVE)
                self.assertEqual(self.path.read_bytes(), before)
                self.path.unlink()

    def test_switch_and_reopen_reject_replaced_database(self):
        directory = self.path.parent.parent / '自选库'
        directory.mkdir(parents=True)
        location = library.LibraryLocation()
        location.pick = lambda: str(directory)
        location.run('chooseDirectory', {})
        target = directory / self.path.name
        target.unlink()
        with closing(sqlite3.connect(target)) as db:
            db.execute('CREATE TABLE other(id TEXT)')
        before = target.read_bytes()
        for active in (location, library.LibraryLocation()):
            with self.assertRaises(library.LibraryError):
                active.run('list', {})
            self.assertEqual(before, target.read_bytes())
        location.run('defaultDirectory', {})
        settings = location.settings.read_bytes()
        with self.assertRaises(library.LibraryError):
            location.run('chooseDirectory', {})
        self.assertEqual(location.path, self.path)
        self.assertEqual(location.settings.read_bytes(), settings)
        self.assertEqual(before, target.read_bytes())

    def test_supported_legacy_schema_migrates(self):
        self.path.parent.mkdir(parents=True)
        with closing(sqlite3.connect(self.path)) as db:
            for sql in library.SCHEMA:
                db.execute(sql.replace(', lastOpenedAt TEXT', '').replace('CREATE TABLE', 'CREATE TABLE IF NOT EXISTS'))
            db.execute('PRAGMA user_version=1')
        self.assertEqual(self.call('list')['items'], [])
        self.assertTrue(self.call('save', **SAVE)['item']['lastOpenedAt'])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0], 2)

    @contextmanager
    def session(self, picker=None):
        with patch.object(app_desktop.secrets, 'token_urlsafe', return_value='test-session'):
            server, port, runtime = app_desktop.start_server()
        runtime.library.pick = picker

        def post(op, obj, expected=200, **extra):
            if op in library.OPS and op != 'list' and 'libraryToken' not in obj:
                obj = dict(obj, libraryToken=runtime.library.token)
            headers = {'X-Desktop-Token': 'test-session', 'X-Requested-With': 'BLDC-Thermal-Desktop',
                       'Content-Type': 'application/json', **extra}
            with closing(HTTPConnection('127.0.0.1', port, timeout=10)) as client:
                client.request('POST', '/api/projects/'+op, json.dumps(obj).encode(), headers)
                response = client.getresponse()
                reply = json.loads(response.read())
                self.assertEqual(response.status, expected, reply)
                if expected != 200:
                    self.assertTrue(reply['error'])
                return reply

        try:
            yield post
            self.assertIsNone(runtime.worker)
        finally:
            server.shutdown()

    def test_http_restart(self):
        with self.session() as post:
            post('list', {}, 403, **{'X-Desktop-Token': ''})
            post('save', SAVE, 403, **{'X-Requested-With': ''})
            post('list', {}, 403, Origin='https://example.invalid')
            post('invalid', {}, 404)
            post('list', {'oversized': 'x'*65536}, 413)
            self.assertFalse(self.path.exists())
            initial = post('save', SAVE)['item']
        with self.session() as post:
            self.assertEqual(post('list', {})['items'], [initial])
            self.assertEqual(post('get', {'id': initial['id']})['project'], PROJECT)
            post('trash', key(initial))
            post('save', {**key(initial), **SAVE}, 409)

    def test_http_switch_library_and_restart(self):
        folder = self.path.parent.parent / '自选工程库'
        folder.mkdir(parents=True)
        picker = Mock(return_value=str(folder))

        with self.session(picker) as post:
            original = post('save', SAVE)['item']
            original_database = self.path.read_bytes()
            self.assertEqual(post('chooseDirectory', {}), {'changed': True, 'location': str(folder)})
            picker.assert_called_once_with()
            catalogue = post('list', {})
            self.assertEqual(catalogue['location'], str(folder))
            self.assertEqual(catalogue['items'], [])
            post('get', {'id': original['id']}, 404)
            custom = post('save', dict(SAVE, name='自选磁盘工程'))['item']
            self.assertEqual(self.path.read_bytes(), original_database)

        with self.session() as post:
            catalogue = post('list', {})
            self.assertEqual(catalogue['location'], str(folder))
            self.assertEqual(catalogue['items'], [custom])
            self.assertEqual(post('get', {'id': custom['id']})['project'], PROJECT)
            self.assertEqual(post('defaultDirectory', {}), {'changed': True, 'location': str(self.path.parent)})
            self.assertEqual(post('list', {})['items'], [original])

        with self.session(picker) as post:
            self.assertEqual(post('list', {})['location'], str(self.path.parent))
            post('chooseDirectory', {})
            self.assertEqual(post('list', {})['items'], [custom])

    def test_switch_rejects_stale_writes_to_identical_backup(self):
        backup = self.path.parent.parent / '副本库'
        backup.mkdir(parents=True)
        with self.session(lambda: str(backup)) as post:
            old = post('list', {})['libraryToken']
            editable = post('save', SAVE)['item']
            deleted = post('trash', key(post('save', SAVE)['item']))['item']
            (backup / self.path.name).write_bytes(self.path.read_bytes())
            post('chooseDirectory', {})
            new = post('list', {})['libraryToken']
            self.assertNotEqual(old, new)
            for token in (old, None):
                post('save', dict(SAVE, **key(editable), libraryToken=token), 409)
                post('purge', dict(key(deleted), libraryToken=token), 409)
            self.assertEqual(post('get', dict(id=editable['id'], libraryToken=new))['item'], editable)
            self.assertEqual(post('get', dict(id=deleted['id'], libraryToken=new))['item'], deleted)

    def test_http_reject_or_cancel_library_switch(self):
        base = self.path.parent.parent
        folder = base / '有效目录'
        folder.mkdir(parents=True)
        unrelated = base / '其他数据'
        unrelated.mkdir()
        unrelated_database = unrelated / self.path.name
        with closing(sqlite3.connect(unrelated_database)) as db:
            db.execute('CREATE TABLE unrelated (id INTEGER PRIMARY KEY)')
        unrelated_contents = unrelated_database.read_bytes()
        settings = self.path.with_name('library-location.json')
        picker = Mock(side_effect=[str(folder), None, 'relative-folder', str(base / '缺失目录'), str(unrelated)])

        with self.session(picker) as post:
            for op in ('chooseDirectory', 'defaultDirectory'):
                post(op, {'folder': str(folder)}, 400)
            picker.assert_not_called()
            self.assertFalse(settings.exists())
            post('chooseDirectory', {})
            saved_settings = settings.read_bytes()
            self.assertEqual(post('chooseDirectory', {}), {'changed': False})
            for _ in range(3):
                post('chooseDirectory', {}, 400)
            self.assertEqual(post('list', {})['location'], str(folder))
            self.assertEqual(settings.read_bytes(), saved_settings)
            self.assertEqual(unrelated_database.read_bytes(), unrelated_contents)
            self.assertFalse((base / '缺失目录').exists())

        with self.session() as post:
            post('chooseDirectory', {}, 400)
            self.assertEqual(post('list', {})['location'], str(folder))


if __name__ == '__main__':
    unittest.main(verbosity=2)
