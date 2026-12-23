"""Owned process groups only. Never uses pkill/killall or a global ROS cleanup."""
import os
import signal
import subprocess
import time
from pathlib import Path
from .common import read, write


def start_ticks(pid):
    try:
        fields = Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None


def same_process(item):
    return item.get('start_ticks') is not None and start_ticks(item['pid']) == item['start_ticks']


def descendant_of(pid, ancestor):
    """ROS launchers may create new process groups; verify parentage as well."""
    for _ in range(100):
        if pid == ancestor:
            return True
        if pid <= 1:
            break
        try:
            pid = int(Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return False


def signal_owned(item, sig):
    if same_process(item) and os.getpgid(item['pid']) == item['pid']:
        os.killpg(item['pid'], sig)


class Processes:
    def __init__(self, directory, env):
        self.directory, self.env = Path(directory), env
        self.children, self.records, self.logs = {}, [], []

    def launch(self, role, command):
        log = (self.directory / (role + '.log')).open('w')
        self.logs.append(log)
        process = subprocess.Popen(command, env=self.env, cwd=str(self.directory),
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.children[role] = process
        self.records.append(dict(role=role, pid=process.pid, start_ticks=start_ticks(process.pid), command=command))
        write(self.directory / 'owned_processes.json', self.records)
        return process

    def stop(self, role, timeout=15):
        process = self.children.get(role)
        if process is None or process.poll() is not None:
            return
        self.capture_descendants()
        item = next(r for r in self.records if r['pid'] == process.pid)
        signal_owned(item, signal.SIGINT)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            signal_owned(item, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                signal_owned(item, signal.SIGKILL)
                process.wait(timeout=5)

    def capture_descendants(self):
        roots = [r['pid'] for r in self.records if r['role'] != 'descendant' and same_process(r)]
        known = {r['pid'] for r in self.records}
        changed = False
        for path in Path('/proc').glob('[0-9]*/stat'):
            try:
                pid = int(path.parent.name)
                if pid in known or not any(descendant_of(pid, root) for root in roots):
                    continue
                ticks = start_ticks(pid)
                if ticks is not None:
                    self.records.append(dict(role='descendant', pid=pid, start_ticks=ticks))
                    changed = True
            except (OSError, ValueError):
                continue
        if changed:
            write(self.directory / 'owned_processes.json', self.records)

    def close(self):
        self.capture_descendants()
        # Stop source first, flush recorder before estimator/master shutdown.
        for role in ('sensor', 'recorder', 'viewer', 'frame', 'estimator', 'master'):
            self.stop(role)
        # Descendants in their own ROS-created groups may outlive a crashed
        # launcher. Their recorded PID birth times restrict cleanup to our tree.
        emergency_cleanup(self.directory)
        for log in self.logs:
            log.close()


def emergency_cleanup(directory):
    path = Path(directory) / 'owned_processes.json'
    if not path.exists():
        return
    # Used only if our own worker failed to exit cleanly. Validate PID birth time.
    records = read(path)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        for item in reversed(records):
            try:
                signal_owned(item, sig)
            except ProcessLookupError:
                pass
        if not any(same_process(r) for r in records):
            break
        time.sleep(1)
