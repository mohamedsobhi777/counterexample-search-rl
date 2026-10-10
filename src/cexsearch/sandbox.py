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
import json, math, os, signal, resource, subprocess, sys, tempfile, time
payload=json.load(sys.stdin)
results=[]
for job in payload['jobs']:
    def limits():
        resource.setrlimit(resource.RLIMIT_FSIZE,(job['output_limit'],job['output_limit']))
        cpu=max(1,math.ceil(job['timeout']))
        resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu))
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        for name, text in job['files'].items():
            with open(directory+'/'+name,'w') as file:file.write(text)
        # Per-test working directories prevent stale file outputs between runs.
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            try:
                proc=subprocess.Popen(['/program/main',*job['args']], stdin=subprocess.PIPE,
                                      stdout=out, stderr=err, cwd=directory,
                                      preexec_fn=limits, start_new_session=True)
                try:
                    proc.communicate(job['input'].encode(),timeout=job['timeout'])
                    status='ok' if proc.returncode==0 else 'runtime_error';code=proc.returncode
                except subprocess.TimeoutExpired:
                    status='timeout';code=None
                finally:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    proc.wait()
            except OSError as error:
                status='runner_error';code=None
            elapsed=time.monotonic()-start
            out.seek(0);err.seek(0)
            stdout=out.read(job['output_limit']).decode(errors='replace')
            stderr=err.read(job['output_limit']).decode(errors='replace')
            if len(stdout.encode())>=job['output_limit'] or len(stderr.encode())>=job['output_limit']:status='output_limit'
    results.append(dict(status=status,returncode=code,stdout=stdout,stderr=stderr,seconds=elapsed))
print(json.dumps(results))
'''

@dataclass
class Execution:
    status: str
    stdout: str = ''
    stderr: str = ''
    returncode: int | None = None
    seconds: float = 0.0

class Sandbox:
    def __init__(self, image='cexsearch-runner:pilot', headers: dict[str, str] | None = None):
        # Resolve mutable tag once. All compilation/execution in this instance uses this image ID.
        self.image = subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()
        self._scratch=tempfile.TemporaryDirectory(prefix='cex-program-')
        self.path=Path(self._scratch.name)
        os.chmod(self.path,0o755)
        (self.path/'driver.py').write_text(_DRIVER)
        for name, content in (headers or {}).items():
            if Path(name).name != name or name in {'driver.py','main','main.cpp'}:
                raise ValueError('Headers must be distinct plain filenames')
            (self.path/name).write_text(content)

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

    def run(self, input_text: str, timeout: float=2.5, args: list[str] | None=None, output_limit: int=65536) -> Execution:
        return self.run_many([input_text],timeout=timeout,args=[args or []],output_limit=output_limit)[0]

    def run_many(self, inputs: list[str], timeout: float=2.5, args: list[list[str]] | None=None, output_limit: int=65536, files: list[dict[str,str]] | None=None) -> list[Execution]:
        """Batch inputs for one binary; each test gets a fresh process and directory.

        Expected answers are never sent into the candidate container. This local
        research optimization is not a hostile multi-tenant execution service.
        """
        if not (self.path/'main').exists():raise RuntimeError('Compile a program before running it')
        if not inputs:return []
        if len(inputs)>64 or sum(len(x.encode()) for x in inputs)>16*1024*1024:
            raise ValueError('Batch exceeds input limits')
        if not 0<timeout<=30 or not 1<=output_limit<=1024*1024:raise ValueError('Invalid resource limit')
        if args is None:args=[[] for _ in inputs]
        if len(args)!=len(inputs) or any(not isinstance(a,str) for argv in args for a in argv):
            raise ValueError('Arguments must match inputs')
        if files is None:files=[{} for _ in inputs]
        if len(files)!=len(inputs) or any(Path(name).name!=name or name in {'.','..'} for group in files for name in group):
            raise ValueError('Unsafe auxiliary file path')
        if sum(len(text.encode()) for group in files for text in group.values())>32*1024*1024:
            raise ValueError('Auxiliary files exceed batch limit')
        jobs=[dict(input=text,args=argv,files=group,timeout=timeout,output_limit=output_limit) for text,argv,group in zip(inputs,args,files)]
        try:
            result=self._docker(['python3','/program/driver.py'],input_text=json.dumps({'jobs':jobs}),timeout=timeout*len(inputs)+20)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError('Container runner timed out; not a contestant timeout') from e
        if result.returncode:raise RuntimeError('Container runner failed: '+result.stderr[:1000])
        try:
            values=json.loads(result.stdout)
            if len(values)!=len(inputs):raise ValueError('Result count mismatch')
            return [Execution(**value) for value in values]
        except (ValueError,TypeError) as e:raise RuntimeError('Invalid runner result') from e


def tokens_equal(actual: str, expected: str) -> bool:
    """Only for tasks with unique token-based outputs; not a general judge checker."""
    return actual.split()==expected.split()
