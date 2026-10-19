"""Launch the frozen sampler once and await its actual archive completion."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def await_receipt(receipt, pid):
    while not receipt.exists():
        status = Path('/proc')/str(pid)/'status'
        try:
            state = next(line for line in status.read_text().splitlines() if line.startswith('State:'))
            exited = state.split()[1] == 'Z'
        except FileNotFoundError:
            exited = True
        if exited:
            # Completion may have been written between the loop check and exit.
            if receipt.exists():
                break
            raise RuntimeError('Sampler exited without an archive receipt; inspect, never relaunch automatically')
        time.sleep(2)


def main():
    base = Path('/content')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    launch = json.loads((base/'semantic-online-next-sampling-launch.json').read_text())
    assert launch['role'] == 'corrected_next_online_sampling_launch'
    index = launch['round_index']
    assert type(index) is int and 1 <= index < 32
    script = base/'launch_next_semantic_sampling_v2.py'
    assert digest(script) == 'ef24b555ad2b73a03f206cc5b831f6738015c42e39da7071267b8dbae6cfeb84'
    assert digest(base/'run_next_semantic_online_sampling_v2.py') == launch['runner_sha256']
    assert digest(base/'semantic-online-next-sampling-input.tar.gz') == launch['archive_sha256']
    receipt_path = base/f'semantic-online-round{index:03d}-samples-receipt.json'
    assert not receipt_path.exists() and not (base/f'semantic-online-round{index:03d}-sampling.log').exists()
    started = json.loads(subprocess.check_output([sys.executable,str(script)],text=True))
    assert started['role'] == 'corrected_next_sampling_worker_launched' and started['round_index'] == index
    assert type(started['pid']) is int and started['pid'] > 0
    print('SUPERVISED_SAMPLING_LAUNCHED',json.dumps(started),flush=True)
    await_receipt(receipt_path,started['pid'])
    receipt = json.loads(receipt_path.read_text())
    assert receipt['role'] == 'corrected_online_sample_archive' and receipt['round_index'] == index
    archive = base/f'semantic-online-round{index:03d}-samples.tar.gz'
    assert receipt['path'] == str(archive)
    assert archive.stat().st_size == receipt['bytes'] and digest(archive) == receipt['sha256']
    print('SUPERVISED_SAMPLING_ARCHIVED',json.dumps(receipt),flush=True)


if __name__ == '__main__':
    main()
