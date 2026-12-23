#!/usr/bin/env python3
"""Read-only local dashboard; never launches ROS or changes collection records."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.processes import same_process

ASSETS = Path(__file__).resolve().parent
SCENES = {'smooth': '光滑走廊', 'mixed': '光滑 → 立柱',
          'turn_mixed': '缓慢转动混合', 'pillars': '全程有柱'}


def read(path, fallback=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {} if fallback is None else fallback


def tail(path):
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 18000))
            return stream.read().decode('utf-8', errors='replace')
    except OSError:
        return ''


def snapshot(root):
    if not (root / 'dataset_lock.json').is_file():
        raise RuntimeError('数据盘未挂载或数据目录不可访问；不会回退到其他目录。')
    manifest = read(root / 'manifest_120.json')
    active = read(root / 'active_runner.json')
    current = read(root / 'current.json')
    alive = bool(active.get('pid') and same_process(active))
    rows = []
    size = 0
    verified = 0
    now = time.time()
    by_scene = {}
    for run in manifest['runs']:
        folder = root / 'runs' / run['run_id']
        attempts = sorted(folder.glob('attempt_*'))
        status = 'pending'
        eligible = False
        rmse = None
        geometry = {}
        for attempt in attempts:
            for bag in attempt.glob('*.bag*'):
                if bag.is_file():
                    size += bag.stat().st_size
            marker = read(attempt / 'complete.json')
            if marker.get('config_hash') == run['config_hash'] and marker.get('status') in ('accepted', 'complete_localization_failed'):
                status = 'completed' if marker['status'] == 'accepted' else 'localization_failed'
                eligible = bool(marker.get('training_eligible'))
                report = read(attempt / 'acceptance.json')
                rmse = report.get('position_rmse_m_offline_only')
                geometry = report.get('geometry_frames', {})
                break
        if status == 'pending':
            if alive and current.get('run_id') == run['run_id']:
                status = 'running'
            elif (folder / 'failed.json').exists():
                status = 'failed'
        verified += int(eligible)
        row = dict(run_id=run['run_id'], scene=SCENES.get(run['scene']['kind'], run['scene']['kind']),
                   split=run['split'], status=status, eligible=eligible, attempts=len(attempts),
                   speed=run['motion']['speed_mps'] if 'speed_mps' in run['motion'] else run['motion'].get('peak_speed_mps'),
                   speed_tier=run['motion']['speed_tier'], heading=run['motion']['heading_degrees'],
                   noise=run['noise']['profile'], rmse=rmse, geometry=geometry,
                   duration_s=run['motion']['duration_s'] + run['motion']['dwell_s'] + run['motion']['post_dwell_s'])
        rows.append(row)
        group = by_scene.setdefault(row['scene'], dict(total=0, completed=0))
        group['total'] += 1
        group['completed'] += status in ('completed', 'localization_failed')
    counts = {name: sum(r['status'] == name for r in rows) for name in
              ('completed', 'localization_failed', 'running', 'failed', 'pending')}
    completed = counts['completed'] + counts['localization_failed']
    attempt_folder = root / 'runs' / current.get('run_id', '_') / ('attempt_%03d' % current.get('attempt', 0))
    try:
        current_elapsed = max(0, now - (root / 'current.json').stat().st_mtime)
    except OSError:
        current_elapsed = 0
    current_row = next((r for r in rows if r['run_id'] == current.get('run_id')), {})
    disk = shutil.disk_usage(root)
    return dict(updated=datetime.now().astimezone().isoformat(), root=str(root), alive=alive,
                pid=active.get('pid'), batch=active.get('batch'), total=len(rows), completed=completed,
                training_eligible=verified, counts=counts, scenes=by_scene, rows=rows,
                elapsed_s=max(0, (now if alive else active.get('stopped', now)) - active.get('started', now)),
                current=dict(run_id=current.get('run_id'), attempt=current.get('attempt'),
                             elapsed_s=current_elapsed if alive else 0, **{'scene': current_row.get('scene')}),
                planned_remaining_s=sum(r['duration_s'] + 15 for r in rows if r['status'] in ('pending', 'running')),
                disk=dict(free_gib=disk.free / 1024**3, total_gib=disk.total / 1024**3,
                          bag_gib=size / 1024**3),
                logs=dict(batch=tail(root / 'formal_console.log'), worker=tail(attempt_folder / 'worker.log')),
                note='只读状态页；不对大文件重复计算哈希。采集入口在恢复运行时执行完整校验。')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    cache = {'time': 0, 'value': None}
    mutex = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/api/status':
                try:
                    with mutex:
                        if time.monotonic() - cache['time'] > 2:
                            cache['value'] = snapshot(root)
                            cache['time'] = time.monotonic()
                        content = json.dumps(cache['value'], ensure_ascii=False, allow_nan=False).encode('utf-8')
                    self.reply(200, 'application/json; charset=utf-8', content)
                except Exception as error:
                    self.reply(503, 'application/json; charset=utf-8', json.dumps({'error': str(error)}).encode())
            elif path in ('/', '/index.html', '/app.js', '/style.css'):
                name = 'index.html' if path == '/' else path[1:]
                kind = {'index.html': 'text/html', 'app.js': 'text/javascript', 'style.css': 'text/css'}[name]
                self.reply(200, kind + '; charset=utf-8', (ASSETS / name).read_bytes())
            else:
                self.reply(404, 'text/plain', b'Not found')

        def reply(self, code, kind, content):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print('Dashboard http://127.0.0.1:%d / data %s' % (args.port, root), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
