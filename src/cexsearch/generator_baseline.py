"""Outcome-independent scheduling for the published-generator baseline."""
import hashlib
import random
import re
from .generator_commands import parse_generator_command


def slot_seed(seed, problem_id, slot):
    raw = f'{seed}:{problem_id}:{slot}'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], 'big') % (2**63-1)


def instrument(source):
    pattern = r'registerGen\s*\(\s*argc\s*,\s*argv\s*,\s*1\s*\)\s*;'
    if 'cex_seed' in source or len(re.findall(pattern, source)) != 1:
        raise ValueError('Ambiguous registration or reserved seed name')
    return re.sub(pattern, lambda m: m.group(0)+'\n    rnd.setSeed(opt<long long>("cex_seed"));', source)


def schedule(command_text, problem_id, seed, slots):
    if slots < 1:
        raise ValueError('Positive slot count required')
    commands = []
    unsupported = []
    for line in command_text.splitlines():
        args, status = parse_generator_command(line)
        if status == 'unsupported':
            unsupported.append(line)
        elif status == 'supported' and args not in commands:
            if any('cex_seed' in a for a in args):
                raise ValueError('Reserved seed argument')
            commands.append(args)
    if not commands:
        raise ValueError('No supported published commands')
    rng = random.Random(slot_seed(seed, problem_id, -1))
    selected = []
    while len(selected) < slots:
        cycle = list(range(len(commands)))
        rng.shuffle(cycle)
        for index in cycle:
            slot = len(selected)
            value = slot_seed(seed, problem_id, slot)
            selected.append(dict(slot=slot, setting_index=index, seed=value,
                                 argv=[*commands[index], '-cex_seed', str(value)]))
            if len(selected) == slots:
                break
    return dict(settings=commands, unsupported_lines=unsupported, proposals=selected)
