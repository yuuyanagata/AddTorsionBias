#!/usr/bin/python3
"""Prepare native GRRM input from a .com containing inline AddTorsionBias settings.

Keep SOURCE.com immutable. A fresh run directory receives JOB.user.com (the
complete source), JOB.com (only AddTorsionBias removed, SubAddExPot inserted), and an
unchanged same-basename ORCA template if needed. No user JSON is required.
"""
from __future__ import print_function
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from universal_bias.input_spec import parse_input, InputSpecError


def sha(data):
    return hashlib.sha256(data).hexdigest()


def native_input(specification, hook):
    text = specification['native_text']
    if re.search(r'^\s*SubAddExPot\s*=', text, re.I | re.M):
        raise InputSpecError('The source already defines SubAddExPot; combining two external-potential hooks is not supported')
    if re.search(r'^\s*Second Input\s*$', text, re.I | re.M):
        raise InputSpecError('Multi-surface Second Input is not validated by this bias launcher')
    if any(b['enabled'] for b in specification['biases']) and 'grrm_xtb_bias.py' in text:
        raise InputSpecError('Use the bare rotated_grrm2xtb.py xTB adapter with this hook to avoid adding a JSON-configured bias twice')
    if any(character.isspace() for character in str(hook)):
        raise InputSpecError('The native SubAddExPot executable path must not contain whitespace')
    newline = '\r\n' if '\r\n' in text else '\n'
    addition = 'SubAddExPot='+str(hook)+newline
    match = re.search(r'^\s*Options\s*$', text, re.I | re.M)
    if match:
        # Anchor insertion after the actual Options line, outside Add Interaction.
        end = text.find('\n', match.start())
        if end == -1:
            return text+newline+addition
        return text[:end+1]+addition+text[end+1:]
    return text.rstrip('\r\n')+newline+'Options'+newline+addition


def prepare(source_path, workdir=None, resume=False):
    source = Path(source_path).resolve()
    if source.suffix.lower() != '.com' or not source.is_file():
        raise InputSpecError('An existing source .com file is required')
    base = source.stem
    if re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]*', base) is None:
        raise InputSpecError('Use an ASCII job basename beginning with a letter, without spaces')
    source_bytes = source.read_bytes()
    specification = parse_input(source_bytes.decode('utf-8'))
    hook = (ROOT/'universal_bias/add_potential.py').resolve()
    generated = native_input(specification, hook).encode('utf-8')
    destination = Path(workdir).resolve() if workdir else source.parent/(base+'.run')
    if source.parent == destination:
        raise InputSpecError('Source and generated run directory must be separate')
    template = source.with_suffix('.inp')
    orca = re.search(r'^\s*%link\s*=\s*orca\s*$', specification['native_text'], re.I | re.M) is not None
    if orca and not template.is_file():
        raise InputSpecError('Native ORCA requires the same-basename template '+str(template))
    expected = {base+'.user.com': source_bytes, base+'.com': generated}
    if template.is_file():
        expected[base+'.inp'] = template.read_bytes()
    manifest = {'schema_version': 1, 'source_file': str(source), 'basename': base,
                'input_sha256': sha(source_bytes), 'native_input_sha256': sha(generated),
                'hook': str(hook), 'source_biases': specification['biases'],
                'implementation_sha256': {path.relative_to(ROOT).as_posix(): sha(path.read_bytes())
                    for path in [hook, ROOT/'universal_bias/native_io.py',
                                 ROOT/'universal_bias/input_spec.py', ROOT/'interface/grrm_io.py',
                                 ROOT/'module/torsion_bias.py']},
                'files_sha256': {name: sha(data) for name, data in expected.items()}}
    if destination.exists() and any(destination.iterdir()):
        if not resume:
            raise InputSpecError('Run directory already contains files. Choose a fresh directory or --resume the unchanged input')
        saved_path = destination/(base+'.prepare.json')
        if not saved_path.is_file():
            raise InputSpecError('Cannot resume a directory without its preparation manifest')
        try:
            saved = json.loads(saved_path.read_text(encoding='utf-8'))
        except ValueError as error:
            raise InputSpecError('Invalid preparation manifest: '+str(error))
        if not isinstance(saved, dict):
            raise InputSpecError('Invalid preparation manifest: expected a JSON object')
        if saved.get('implementation_sha256') != manifest['implementation_sha256']:
            raise InputSpecError('Bias implementation changed; use a fresh run directory')
        if saved.get('files_sha256') != manifest['files_sha256']:
            raise InputSpecError('Source, template or hook path changed; use a fresh run directory')
        for name, data in expected.items():
            path = destination/name
            if not path.is_file() or sha(path.read_bytes()) != sha(data):
                raise InputSpecError('Prepared input was modified: '+str(path))
    else:
        if resume:
            raise InputSpecError('--resume requires a previously prepared directory')
        destination.mkdir(parents=True, exist_ok=True)
        for name, data in expected.items():
            (destination/name).write_bytes(data)
        (destination/(base+'.prepare.json')).write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    return destination, base, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', help='Source .com with an optional AddTorsionBias...END block')
    parser.add_argument('--workdir', help='Fresh run directory; default INPUT.run')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Resume only an exactly matching preserved input')
    parser.add_argument('--grrm', default=os.environ.get('GRRM_BIAS_GRRM', 'GRRM23p'))
    parser.add_argument('--shutdown-seconds', type=int, default=3300)
    args = parser.parse_args()
    try:
        if args.shutdown_seconds < 1:
            raise InputSpecError('Shutdown time must be positive')
        destination, base, manifest = prepare(args.input, args.workdir, args.resume)
        print('PREPARED '+str(destination), flush=True)
        if args.prepare_only:
            return 0
        if os.name != 'nt' and not os.access(manifest['hook'], os.X_OK):
            raise InputSpecError('Give the hook execute permission: chmod +x '+manifest['hook'])
        end = destination/(base+'_message_END.rrm')
        log = destination/(base+'.log')
        if not end.exists():
            command = [args.grrm, base, '-s'+str(args.shutdown_seconds)]
            with (destination/'grrm_driver.out').open('ab') as stream:
                process = subprocess.run(command, cwd=str(destination), stdout=stream, stderr=subprocess.STDOUT)
            (destination/'launcher_status.txt').write_text(str(process.returncode)+'\n')
        errors = list(destination.glob(base+'_message_*ERROR.rrm'))
        normal = log.is_file() and 'Normal termination of the GRRM Program' in log.read_text(encoding='utf-8', errors='replace')
        if errors or not end.exists() or not normal:
            print('GRRM did not complete normally; inspect '+str(destination), file=sys.stderr)
            return 1
        print('COMPLETED '+str(log))
        return 0
    except (ValueError, OSError) as error:
        print('GRRM inline bias: '+str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
