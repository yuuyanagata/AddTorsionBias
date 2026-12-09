# AddTorsionBias

Version 0.1.0rc3. Released under the [MIT License](LICENSE).

AddTorsionBias adds conservative dihedral potentials to GRRM23 through its native
SubAddExPot interface. One implementation supplies additional Cartesian energy,
gradient, and Hessian terms for Gaussian, ORCA, and general-link xTB workflows.
The supported potentials are cosine, harmonic, pseudo-Huber, periodic Gaussian,
and compact polynomial. Multiple terms can be combined.

## Requirements and installation

Use Python 3.6+ and NumPy 1.14+. Keep `universal_bias/`, `module/`, and `interface/`
together. Extract the source to a Linux path without whitespace. No compiled
extension or global installation is required. The callback uses `/usr/bin/python3`,
so NumPy must also be available to that interpreter.

```sh
/usr/bin/python3 -c 'import numpy; print(numpy.__version__)'
chmod u+x universal_bias/add_potential.py interface/rotated_grrm2xtb.py
```

GRRM23 and the selected electronic-structure program must be installed separately.
Configure their environment, licenses and scheduler allocation for your system.
No quantum-chemistry executable is included.

## Prepare and run a small example

The HOOH example uses HF/STO-3G to illustrate syntax. This is not a recommended
level for quantitative rotational barriers.

```sh
python3 universal_bias/run.py examples/hooh_orca.com --workdir hooh.prepared --prepare-only
```

Inspect the generated input and the unchanged ORCA template before a calculation.
With the normal GRRM/ORCA environment configured, use a new run directory:

```sh
python3 universal_bias/run.py examples/hooh_orca.com --workdir hooh.run --grrm /path/to/GRRM23p --shutdown-seconds 3300
```

The example requests two ORCA processes. Match these resources to the scheduler,
and leave enough wall time after Save&Shutdown for output to be written.
The [input reference](INPUT_REFERENCE.md) describes parameters, units and restrictions.

For the optional xTB rotation adapter, install a compatible `grrm2xtb` executable
on PATH or set `GRRM_XTB_ORIGINAL_BACKEND` to its full path. The standalone JSON
adapter uses `GRRM_XTB_BACKEND`; do not combine an enabled JSON bias with the
native AddTorsionBias hook, since that would add the contribution twice.

## Numerical tests

These commands run local tests using numerical fixtures and mocked backends.

```sh
python3 -m unittest discover -s universal_bias/tests
python3 universal_bias/test_input_spec.py
python3 module/test_torsion_modes.py
python3 -m unittest discover -s interface -p 'test_*.py'
```

The [fixture documentation](universal_bias/tests/fixtures/README.md) explains
which records are synthetic and which were captured from native interfaces. The
[validation summary](validation/summary.json) records the test results for this version.

## Physical interpretation and restart

K is a potential coefficient, not an AFIR gamma or a physical barrier. A finite
restraint need not reach its target exactly. Remove every added term before
free stationary-point optimization, frequency analysis and IRC validation.
Biased convergence or a scan maximum alone does not identify a physical TS.

Changed parameters require a new run directory. `--resume` accepts only verified
unchanged inputs and implementation hashes. Runtime snapshots, file hashes and
transaction records support restart integrity. Frozen/external-atom reduced
coordinates, multiple surfaces, duplicate hooks and degenerate torsions are
rejected explicitly. Wrapped harmonic and pseudo-Huber terms also reject their
antipodal cusp.
