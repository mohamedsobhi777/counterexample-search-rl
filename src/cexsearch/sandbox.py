"""Container-isolated compiler and runner for the research pilot.

No host fallback. Only per-program scratch directories are mounted. Docker is
required; this is not a substitute for a hardened public multi-tenant service.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import os
import subprocess
import tempfile
import uuid

_DRIVER = r'''
import json, resource, subprocess, sys, tempfile, time
payload=json.load(sys.stdin)
def limits():
    resource.setrlimit(resource.RLIMIT_FSIZE,(65536,65536))
    resource.setrlimit(resource.RLIMIT_CPU,(2,2))
start=time.monotonic()
with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
    try:
        proc=subprocess.run(['/program/main'], input=payload['input'].encode(), stdout=out, stderr=err,
                            timeout=payload['timeout'], preexec_fn=limits)
        status='ok' if proc.returncode==0 else 'runtime_error'
        code=proc.returncode
    except subprocess.TimeoutExpired:
        status='timeout'; code=None
    elapsed=time.monotonic()-start
    out.seek(0); err.seek(0)
    stdout=out.read(65536).decode(errors='replace')
    stderr=err.read(65536).decode(errors='replace')
    if len(stdout.encode())>=65536 or len(stderr.encode())>=65536: status='output_limit'
print(json.dumps(dict(status=status,returncode=code,stdout=stdout,stderr=stderr,seconds=elapsed)))
'''

@dataclass
class Execution:
    status: str
    stdout: str = ''
    stderr: str = ''
    returncode: int | None = None
    seconds: float = 0.0

class Sandbox:
    def __init__(self, image='cexsearch-runner:pilot'):
        # Resolve mutable tag once. All compilation/execution in this instance uses this image ID.
        self.image = subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()
        self._scratch=tempfile.TemporaryDirectory(prefix='cex-program-')
        self.path=Path(self._scratch.name)
        os.chmod(self.path,0o755)
        (self.path/'driver.py').write_text(_DRIVER)

    def close(self):
        self._scratch.cleanup()

    def __enter__(self): return self
    def __exit__(self,*args): self.close()

    def _docker(self, command, *, mount_readonly=True, input_text=None, timeout=30):
        name='cex-'+uuid.uuid4().hex
        args=['docker','run','--rm','--name',name,'--network','none','--read-only',
              '--cap-drop','ALL','--security-opt','no-new-privileges',
              '--pids-limit','32','--memory','512m','--memory-swap','512m','--cpus','1',
              '--tmpfs','/tmp:rw,nosuid,nodev,size=64m','--user',f'{os.getuid()}:{os.getgid()}',
              '-v',f'{self.path}:/program'+(':ro' if mount_readonly else ':rw'),'-w','/tmp','-i',self.image,*command]
        try:
            return subprocess.run(args,input=input_text,text=True,capture_output=True,timeout=timeout)
        finally:
            # Also remove surviving containers after timeout or interruption.
            subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)

    def compile(self, source: str) -> Execution:
        (self.path/'main.cpp').write_text(source)
        (self.path/'main').unlink(missing_ok=True)
        try:
            result=self._docker(['g++','-std=c++17','-O2','-pipe','/program/main.cpp','-o','/program/main'],mount_readonly=False,timeout=45)
        except subprocess.TimeoutExpired:
            return Execution('compile_timeout')
        if result.returncode==125:
            raise RuntimeError('Docker infrastructure failure: '+result.stderr[:1000])
        return Execution('compiled' if result.returncode==0 else 'compile_error',stderr=result.stderr[:65536],returncode=result.returncode)

    def run(self, input_text: str, timeout: float=2.5) -> Execution:
        if not (self.path/'main').exists(): raise RuntimeError('Compile a program before running it')
        if len(input_text.encode())>1024*1024: raise ValueError('Pilot input exceeds 1 MiB')
        try:
            result=self._docker(['python3','/program/driver.py'],input_text=json.dumps({'input':input_text,'timeout':timeout}),timeout=timeout+15)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError('Container runner timed out; not a contestant timeout') from e
        if result.returncode:
            raise RuntimeError('Container runner failed: '+result.stderr[:1000])
        try: return Execution(**json.loads(result.stdout))
        except (ValueError,TypeError) as e: raise RuntimeError('Invalid runner result') from e


def tokens_equal(actual: str, expected: str) -> bool:
    """Only for tasks with unique token-based outputs; not a general judge checker."""
    return actual.split()==expected.split()
