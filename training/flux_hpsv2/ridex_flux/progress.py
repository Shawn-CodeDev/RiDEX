"""Per-rank, completed-work telemetry, independent of experiment metrics."""
import faulthandler
import json
import os
from pathlib import Path
import time


class Progress:
    def __init__(self, directory, rank, world, *, stack_timeout=600):
        self.directory = Path(directory) / 'progress'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rank, self.world = rank, world
        self.path = self.directory / f'rank_{rank}.json'
        self.stack_timeout = stack_timeout
        self.stack = (self.directory / f'stack_rank_{rank}.log').open('a') if stack_timeout else None

    def update(self, phase, *, epoch=None, completed=0, total=0, detail=''):
        value = dict(phase=phase, epoch=epoch, completed=completed, total=total,
                     detail=detail, rank=self.rank, world=self.world, pid=os.getpid(),
                     timestamp=time.time())
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, allow_nan=False) + '\n')
        temporary.replace(self.path)
        if self.stack:
            faulthandler.cancel_dump_traceback_later()
            faulthandler.dump_traceback_later(self.stack_timeout, repeat=True, file=self.stack)
        print(json.dumps({'progress': value}), flush=True)

    def close(self):
        if self.stack:
            faulthandler.cancel_dump_traceback_later()
            self.stack.close()
