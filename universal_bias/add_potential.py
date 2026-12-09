#!/usr/bin/python3
"""Backend-independent GRRM23 SubAddExPot callback.

Vendor invocation: add_potential.py INTERMEDIATE JOBBASE PROCESS_ID
Configuration is read from the launcher's JOBBASE.user.com, not a JSON file.
SHA transactions avoid re-adding a potential when GRRM rereads an intermediate.
"""
from __future__ import print_function
import contextlib
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from universal_bias.input_spec import parse_input, InputSpecError
from universal_bias.native_io import NativeRecord
from module.torsion_bias import energy_gradient_hessian, torsion_angle

BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_KJ_MOL = 2625.4996394799


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.bias-', dir=str(path.parent))
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2)+'\n').encode('utf-8'))


@contextlib.contextmanager
def file_lock(path, timeout=30.):
    """OS-released advisory lock: works after a callback crash and on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        start = time.monotonic()
        if os.name == 'nt':
            import msvcrt
            def acquire():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            def release():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            def acquire():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            def release():
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        while True:
            try:
                acquire()
                break
            except (OSError, IOError):
                if time.monotonic()-start >= timeout:
                    raise ValueError('Timed out waiting for native bias transaction lock')
                time.sleep(.05)
        try:
            yield
        finally:
            release()


def _evaluate(record, biases):
    coords_bohr = record.coords_angstrom / BOHR_TO_ANGSTROM
    energy, gradient, hessian = 0., np.zeros((record.natom, 3)), np.zeros((3*record.natom, 3*record.natom))
    terms = []
    for bias in biases:
        if not bias['enabled']:
            continue
        indices = [i-1 for i in bias['indices_1based']]
        parameters = {'potential': bias['mode']}
        if 'width_deg' in bias:
            parameters['width_rad'] = math.radians(bias['width_deg'])
        value, g, h = energy_gradient_hessian(coords_bohr, indices,
            bias['k_kj_mol']/HARTREE_TO_KJ_MOL, math.radians(bias['target_deg']), **parameters)
        energy += value
        gradient += g
        hessian += h
        terms.append(dict(bias, phi_deg=math.degrees(torsion_angle(coords_bohr, indices)), energy_bias_hartree=value))
    return energy, gradient, hessian, terms


def process_file(intermediate_path, jobbase, process_id, source_path=None):
    path = Path(intermediate_path).resolve()
    base = Path(jobbase).resolve()
    source = Path(source_path).resolve() if source_path else Path(str(base)+'.user.com')
    if not source.is_file():
        raise InputSpecError('Missing preserved inline input {}. Start through universal_bias/run.py.'.format(source))
    specification = parse_input(source.read_text(encoding='utf-8'))
    biases = specification['biases']
    configuration = {'biases': biases, 'natom': specification['natom'], 'symbols': specification['symbols'],
                     'implementation': digest(b''.join(path.read_bytes() for path in
                        [ROOT/'module/torsion_bias.py', ROOT/'interface/grrm_io.py',
                         ROOT/'universal_bias/native_io.py', ROOT/'universal_bias/input_spec.py',
                         Path(__file__)]))}
    configuration_sha = digest(json.dumps(configuration, sort_keys=True).encode('utf-8'))
    state_directory = Path(str(base)+'.bias_state')
    state_directory.mkdir(parents=True, exist_ok=True)
    # File identity, rather than an OS PID, is stable across restarts. The
    # observed third vendor argument is opaque (the basename in serial runs).
    key = digest(str(path).encode('utf-8'))[:24]
    state_path = state_directory / (key+'.json')
    trace_path = state_directory / (key+'.trace.jsonl')
    with file_lock(state_directory/(key+'.lock')):
        current = path.read_bytes()
        current_sha = digest(current)
        state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else None
        if state and current_sha == state['biased_sha256']:
            if configuration_sha == state['configuration_sha256']:
                return {'status': 'duplicate', 'intermediate': str(path), 'process_id': str(process_id)}
            raw = (state_directory/state['raw_snapshot']).read_bytes()
            if digest(raw) != state['raw_sha256']:
                raise ValueError('Native unmodified snapshot hash mismatch')
        else:
            raw = current
        record = NativeRecord(raw.decode('utf-8'))
        if record.task is None:
            raise ValueError('Unsupported/missing native CALC flag: '+str(record.calc))
        if record.symbols != specification['symbols']:
            raise ValueError('Native atom order/count differs from preserved inline input')
        energy, gradient, hessian, terms = _evaluate(record, biases)
        enabled = bool(terms)
        modified = record.biased_text(energy,
                    gradient if record.calc in ('FORCE', 'FREQUENCY') else None,
                    hessian if record.calc == 'FREQUENCY' else None).encode('utf-8') if enabled else raw
        raw_sha, modified_sha = digest(raw), digest(modified)
        raw_name = raw_sha+'.raw.rrm'
        raw_path = state_directory/raw_name
        if raw_path.exists():
            if digest(raw_path.read_bytes()) != raw_sha:
                raise ValueError('Native snapshot file was modified')
        else:
            atomic_bytes(raw_path, raw)
        next_state = {'schema_version': 1, 'intermediate': str(path), 'process_id': str(process_id),
                      'source': str(source), 'raw_sha256': raw_sha, 'biased_sha256': modified_sha,
                      'configuration_sha256': configuration_sha, 'raw_snapshot': raw_name}
        # Commit the recovery record BEFORE replacing the payload. Either
        # interrupted state (raw or modified) is safe on the following call.
        atomic_json(state_path, next_state)
        if modified != current:
            atomic_bytes(path, modified)
        result = {'status': 'applied' if enabled else 'disabled', 'intermediate': str(path),
                  'process_id': str(process_id), 'calc': record.calc, 'bare_energy_hartree': record.energy,
                  'bias_energy_hartree': energy, 'total_energy_hartree': record.energy+energy,
                  'terms': terms, 'raw_sha256': raw_sha, 'biased_sha256': modified_sha,
                  'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00', 'Z')}
        with io.open(str(trace_path), 'a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(result, sort_keys=True)+'\n')
        return result


def main():
    if len(sys.argv) != 4:
        print('Usage: add_potential.py INTERMEDIATE JOBBASE PROCESS_ID', file=sys.stderr)
        return 2
    try:
        process_file(sys.argv[1], sys.argv[2], sys.argv[3])
        return 0
    except Exception as error:
        # Some GRRM builds may ignore a callback exit code. Preserve the
        # original payload and make a failed hook unmistakably unreadable.
        path = Path(sys.argv[1])
        try:
            if path.is_file():
                raw = path.read_bytes()
                backup = Path(str(path)+'.bias_failure.'+digest(raw)[:16]+'.rrm')
                if not backup.exists():
                    atomic_bytes(backup, raw)
                atomic_bytes(path, ('ERROR: external bias callback failed: '+str(error)+'\n').encode('utf-8'))
        except Exception as preservation_error:
            print('Could not quarantine intermediate: '+str(preservation_error), file=sys.stderr)
        print('SubAddExPot bias: '+str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
