"""Local project catalogue. Only the desktop host may choose a storage path."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from http import HTTPStatus
import json
import math
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

# Keep the index and the possibly large artwork/field data on separate pages.
# Renaming or moving a project never rewrites its payload.
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS projects(
       id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
       notes TEXT NOT NULL, favorite INTEGER NOT NULL, summary TEXT NOT NULL,
       revision INTEGER NOT NULL, createdAt TEXT NOT NULL, updatedAt TEXT NOT NULL,
       deletedAt TEXT, sizeBytes INTEGER NOT NULL, lastOpenedAt TEXT)""",
    """CREATE TABLE IF NOT EXISTS documents(
       id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE, body BLOB NOT NULL)""",
    "CREATE TABLE IF NOT EXISTS categories(name TEXT PRIMARY KEY)",
)
OPS = {'list', 'get', 'save', 'update', 'copy', 'trash', 'restore', 'purge', 'category', 'removeCategory'}
EDITABLE = {'name', 'category', 'notes', 'favorite'}


class LibraryError(Exception):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def library_path() -> Path:
    local = os.environ.get('LOCALAPPDATA')
    if local and Path(local).is_absolute():
        base = Path(local)
    elif os.name == 'nt':
        base = Path.home() / 'AppData' / 'Local'
    else:
        base = Path.home() / '.local' / 'share'
    return base / 'PCB-Thermal' / 'projects.sqlite3'


def _json(data) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def _text(value, label, limit, *, required=False, multiline=False):
    if not isinstance(value, str) or '\0' in value:
        raise LibraryError(f'{label}格式无效')
    value = value.strip()
    if (required and not value) or len(value) > limit or (not multiline and len(value.splitlines()) > 1):
        raise LibraryError(f'请检查{label}，最多 {limit} 字')
    return value


def _metadata(data, previous):
    values = {**previous, **data}
    favorite = values.get('favorite', False)
    if not isinstance(favorite, bool):
        raise LibraryError('收藏状态无效')
    return (
        _text(values.get('name'), '工程名', 120, required=True),
        _text(values.get('category', ''), '分类', 60),
        _text(values.get('notes', ''), '备注', 2000, multiline=True),
        favorite,
    )


def _serialize_document(data):
    project = data.get('project')
    # Full UI migration and geometry checks stay in project-tools.js/state.js.
    if not isinstance(project, dict) or project.keys().isdisjoint(
            {'w', 'h', 'layers', 'cu', 'sources', 'probes', 'files'}):
        raise LibraryError('请提供 PCB Thermal 工程 JSON')
    if str(project.get('version') or '0').split('.')[0] not in ('0', '1'):
        raise LibraryError('工程版本暂不支持')
    for field in ('w', 'h', 'thick'):
        if project.get(field) is not None:
            value = float(project[field])
            if not math.isfinite(value) or value <= 0:
                raise LibraryError('工程板尺寸无效')
    for field, size in (('sources', 7), ('probes', 6), ('pads', 6)):
        rows = project.get(field)
        if rows is None:
            continue
        start = 0 if field == 'pads' else 1
        if not isinstance(rows, list) or any(
                not isinstance(row, list) or len(row) < size or (start and not isinstance(row[0], str))
                or not all(type(v) in (float, int) and math.isfinite(v) for v in row[start:size])
                for row in rows):
            raise LibraryError(f'工程中的 {field} 区域记录不完整')
    if project.get('files') is not None and (not isinstance(project['files'], list) or any(
            not isinstance(f, dict) or not isinstance(f.get('name'), str)
            or not isinstance(f.get('text'), str) for f in project['files'])):
        raise LibraryError('工程中的 Gerber 文件记录无效')
    summary = data.get('summary', {})
    if not isinstance(summary, dict):
        raise LibraryError('工程摘要格式无效')
    encoded = _json(summary)
    if len(encoded) > 64 * 1024:
        raise LibraryError('工程摘要超过 64 KiB')
    return _json(project), encoded.decode('utf-8')


def _item(row):
    item = dict(row)
    item['favorite'] = bool(item['favorite'])
    item['summary'] = json.loads(item['summary'])
    return item


def _lookup(db, key):
    if not isinstance(key, str) or len(key) != 32:
        raise LibraryError('工程标识无效')
    row = db.execute('SELECT * FROM projects WHERE id=?', (key,)).fetchone()
    if row is None:
        raise LibraryError('工程不存在，请刷新列表', HTTPStatus.NOT_FOUND)
    return _item(row)


def _change(db, op, args, document):
    now = _now()
    if op in ('category', 'removeCategory'):
        name = _text(args.get('name'), '分类', 60, required=True)
        if op == 'category':
            db.execute('INSERT OR IGNORE INTO categories(name) VALUES (?)', (name,))
        else:
            # A window may hold a stale project in the category being removed.
            # Only advance its local revision if this transaction changed that
            # exact version. Guessing revision+1 could hide another tab's save.
            key, rev = args.get('id'), args.get('revision')
            matched = isinstance(key, str) and type(rev) is int and db.execute(
                'SELECT 1 FROM projects WHERE id=? AND revision=? AND category=?',
                (key, rev, name)).fetchone() is not None
            db.execute("UPDATE projects SET category='',revision=revision+1,updatedAt=? WHERE category=?", (now, name))
            db.execute('DELETE FROM categories WHERE name=?', (name,))
            if matched:
                return {'ok': True, 'item': _lookup(db, key)}
        return {'ok': True}

    key = args.get('id')
    new = op == 'save' and key is None and args.get('revision') is None
    previous = {}
    if not new:
        previous = _lookup(db, key)
        revision = args.get('revision')
        if type(revision) is not int or revision < 1:
            raise LibraryError('缺少有效的工程版本号')
        if revision != previous['revision']:
            raise LibraryError('工程已在其他窗口修改，请刷新列表或另存副本', HTTPStatus.CONFLICT)
        if (previous['deletedAt'] is not None) != (op in ('restore', 'purge')):
            raise LibraryError('工程的回收站状态已改变，请刷新列表', HTTPStatus.CONFLICT)

    if op == 'purge':
        db.execute('DELETE FROM projects WHERE id=?', (key,))
        return {'ok': True}
    if op in ('trash', 'restore'):
        db.execute('UPDATE projects SET deletedAt=?,updatedAt=?,revision=revision+1 WHERE id=?',
                   (now if op == 'trash' else None, now, key))
    elif op == 'copy':
        source, key = key, uuid4().hex
        name = _text(args.get('name'), '工程名', 120, required=True)
        db.execute("""INSERT INTO projects
                      SELECT ?,?,category,notes,0,summary,1,?,?,NULL,sizeBytes,NULL FROM projects WHERE id=?""",
                   (key, name, now, now, source))
        copied = db.execute('INSERT INTO documents(id,body) SELECT ?,body FROM documents WHERE id=?', (key, source))
        if copied.rowcount != 1:
            raise LibraryError('找不到原工程数据，复制已取消', HTTPStatus.INTERNAL_SERVER_ERROR)
    else:
        if op == 'update' and (args.keys().isdisjoint(EDITABLE) or args.keys() - EDITABLE - {'id', 'revision'}):
            raise LibraryError('只能修改工程名、分类、备注或收藏状态')
        meta = _metadata(args, previous)
        if meta[1]:
            db.execute('INSERT OR IGNORE INTO categories(name) VALUES (?)', (meta[1],))
        if op == 'update':
            db.execute("""UPDATE projects SET name=?,category=?,notes=?,favorite=?,
                          revision=revision+1,updatedAt=? WHERE id=?""", (*meta, now, key))
        else:
            body, summary = document
            if new:
                key = uuid4().hex
                db.execute('INSERT INTO projects VALUES (?,?,?,?,?,?,1,?,?,NULL,?,?)',
                           (key, *meta, summary, now, now, len(body), now))
                db.execute('INSERT INTO documents(id,body) VALUES (?,?)', (key, body))
            else:
                db.execute("""UPDATE projects SET name=?,category=?,notes=?,favorite=?,summary=?,
                              revision=revision+1,updatedAt=?,sizeBytes=?,lastOpenedAt=? WHERE id=?""",
                           (*meta, summary, now, len(body), now, key))
                if db.execute('UPDATE documents SET body=? WHERE id=?', (body, key)).rowcount != 1:
                    raise LibraryError('原工程数据缺失，请另存副本', HTTPStatus.INTERNAL_SERVER_ERROR)
    return {'item': _lookup(db, key)}


def _run(op: str, args: dict) -> bytes:
    # Encode large uploads before taking the writer lock. Each HTTP handler
    # gets a separate connection. BEGIN IMMEDIATE serializes version checks
    # and writes even if two instances of the desktop program are running.
    document = _serialize_document(args) if op == 'save' else None
    path = library_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        version = db.execute('PRAGMA user_version').fetchone()[0]
        opened = op == 'get' and args.get('opened') is True
        read_only = version == 2 and op in ('get', 'list') and not opened
        db.execute('BEGIN' if read_only else 'BEGIN IMMEDIATE')
        version = db.execute('PRAGMA user_version').fetchone()[0]
        if version > 2:
            raise LibraryError('本地工程库来自较新版本，请升级软件后再打开', HTTPStatus.CONFLICT)
        if not version:
            for sql in SCHEMA:
                db.execute(sql)
        elif version == 1:
            db.execute('ALTER TABLE projects ADD COLUMN lastOpenedAt TEXT')
        if version < 2:
            db.execute('PRAGMA user_version=2')
        if op == 'list':
            items = [_item(r) for r in db.execute('SELECT * FROM projects ORDER BY updatedAt DESC,id')]
            categories = [r[0] for r in db.execute('SELECT name FROM categories ORDER BY name COLLATE NOCASE')]
            return _json(dict(items=items, categories=categories, location=str(path.parent)))
        if op == 'get':
            item = _lookup(db, args.get('id'))
            row = db.execute('SELECT body FROM documents WHERE id=?', (item['id'],)).fetchone()
            if row is None:
                raise LibraryError('找不到工程数据，请检查本地工程库备份', HTTPStatus.INTERNAL_SERVER_ERROR)
            if opened and item['deletedAt'] is None:
                item['lastOpenedAt'] = _now()
                db.execute('UPDATE projects SET lastOpenedAt=? WHERE id=?', (item['lastOpenedAt'], item['id']))
            # body is strictly encoded JSON. Avoid decoding giant Gerber and
            # Base64 strings into Python and re-serializing them on every open.
            return b''.join((b'{"item":', _json(item), b',"project":', row[0], b'}'))
        return _json(_change(db, op, args, document))


def handle_request(op: str, raw: bytes) -> tuple[int, bytes]:
    try:
        if op not in OPS:
            raise LibraryError('未知的工程库操作', HTTPStatus.NOT_FOUND)
        args = json.loads(raw)
        if not isinstance(args, dict):
            raise LibraryError('工程库请求须为 JSON 对象')
        return HTTPStatus.OK, _run(op, args)
    except LibraryError as exc:
        return exc.status, _json({'error': str(exc)})
    except (ValueError, TypeError, RecursionError, OverflowError):
        return HTTPStatus.BAD_REQUEST, _json({'error': '请检查工程 JSON 格式与参数'})
    except (sqlite3.Error, OSError):
        return HTTPStatus.INTERNAL_SERVER_ERROR, _json({'error': '工程库读写失败，请检查磁盘空间、权限或数据库占用'})
