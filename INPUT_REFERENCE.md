# Common GRRM23 dihedral-bias module

This implementation uses the native GRRM23 `SubAddExPot` hook. Gaussian,
ORCA and the general xTB link keep their normal electronic-structure
interfaces. One common hook adds the requested bias energy, gradient and
Hessian after electronic-structure evaluation and before GRRM reads them.

`AddTorsionBias` is this package's input extension, not a new keyword understood
directly by the GRRM binary. Always start an extended input through `run.py`.
No user-maintained JSON configuration is required.

Use the `AddTorsionBias` keyword exactly as shown below. Unsupported custom
headers are rejected before a calculation starts.

Requires Python 3.6+ and NumPy 1.14+. Keep `universal_bias/`, `module/` and
`interface/` together. See README.md for installation and an executable example.

## Inline settings

Put a block after `Options` in the ordinary GRRM `.com` input:

```text
AddTorsionBias
Dihedral 3 1 2 4 K=20 Target=60 Mode=Cosine
END
```

The atom numbers are **one based** and follow the complete input geometry.
`Target` and `Width` are in degrees. The mode-specific meaning and units of
`K` are listed below. The formulas use radians. In the bundled hydrogen peroxide
example, atoms 1 and 2 are the oxygens. The quartet `3 1 2 4` measures the
H-O-O-H torsion about the O-O bond. Update the indices if you reorder the atoms.

Each Dihedral line contributes one term. Multiple lines are summed. Modes:

- `Cosine` (default): `V = K [1 - cos(phi - target)]`.
- `Harmonic`: `V = K/2 * wrap(phi-target)^2`; the antipodal cusp is rejected.
- `PseudoHuber`: `V = K [sqrt(delta^2+a^2)-a]`, with `delta=wrap(phi-target)`
  and `a=Width` converted to radians. K is the asymptotic torque magnitude.
- `Gaussian`: `V = K sum_m exp[-(delta+2*pi*m)^2/(2*sigma^2)]`, with
  `sigma=Width` in radians. This is a fixed positive periodic hill.
- `Polynomial`: `V = K [max(0,1-(delta/w)^2)]^3`, with `w=Width` in radians.
  This fixed positive hill has compact support and continuous E/G/H.

| Mode | K input units / meaning | Width | Target meaning |
|---|---|---|---|
| Cosine | kJ/mol, amplitude coefficient | forbidden | minimum |
| Harmonic | kJ mol^-1 rad^-2, curvature | forbidden | minimum |
| PseudoHuber | kJ mol^-1 rad^-1, limiting torque | required, >0 degrees | minimum |
| Gaussian | kJ/mol, coefficient of each periodic image | required, >0 degrees | repulsive hill center |
| Polynomial | kJ/mol, hill height | required, 0<Width<180 degrees | repulsive hill center |

Use ONE of these lines to select a mode (keeping the surrounding block):

```text
Dihedral 3 1 2 4 K=20 Target=60 Mode=Harmonic
Dihedral 3 1 2 4 K=20 Target=60 Mode=PseudoHuber Width=30
Dihedral 3 1 2 4 K=20 Target=60 Mode=Gaussian Width=30
Dihedral 3 1 2 4 K=20 Target=60 Mode=Polynomial Width=60
```

The HOOH input demonstrates the syntax. Choose the strength for the system
you are studying. The program adds the potential from each `Dihedral` line. Mode/key names are case insensitive. A missing width or a width
on a mode that does not accept it is rejected before GRRM starts. There is no implicit width.

Harmonic and PseudoHuber are local restraints: both have an antipodal cusp
and fail clearly within 1e-8 rad of it. Gaussian uses periodic images (and an
equivalent Fourier representation for broad widths), not one Gaussian of a
wrapped angle. Its image-overlap means K is not exactly the total peak height
for broad hills. Polynomial is identically zero outside its support, including
its antipodal seam. Both hills have zero torque at their centers; offset the
center behind the starting angle to choose an initial rotation direction.
The hill width must cover the barrier region that needs driving. None of these
modes updates its parameters or history during a GRRM optimization.

Angles in these formulas are radians; wrap returns the principal difference
between -pi and pi. Input Target values remain in degrees.

`Enabled=false` anywhere inside AddTorsionBias disables its terms. Removing AddTorsionBias
also yields an unmodified calculation. `K` is a potential strength, not the
physical reaction barrier. The finite-strength potential need not make the
optimized angle exactly equal to Target. A cosine term has zero torque
exactly opposite its target; change targets incrementally for a scan.

The preserved source is parsed without executing its contents. Duplicate or
unknown keys, invalid indices, nonfinite values and exact duplicate terms fail
before GRRM starts. The launcher supports full Cartesian coordinates on one electronic surface.

## Gaussian and ORCA

Gaussian keeps its usual GRRM route, for example `# MIN/HF/STO-3G`, and
`GauProc`, `GauMem` settings. ORCA keeps `%link=orca`, its `OrcaProc`, and the
standard same-basename `.inp` template with `@job` and `@geometry`. The launcher
copies that template without modifying its method, charge or multiplicity.
Set the charge/multiplicity consistently in both ORCA and GRRM inputs.

The ORCA example is in `examples/`. Its HF/STO-3G level is a demonstration
setting; choose the electronic method appropriate for the calculation.

Configure the executable path and MPI environment for your installed ORCA version.
ORCA's MPI process count must match scheduler `mpiprocs` and `OrcaProc`; for
two processes use `ncpus=2:mpiprocs=2:ompthreads=1` and `OMP_NUM_THREADS=1`.
Gaussian uses shared-memory processor allocation instead.

For xTB use the bare `rotated_grrm2xtb.py` adapter under `sublink`, together
with the existing gas/charge/GFN2 environment. Do not combine this hook with
an enabled `grrm_xtb_bias.py` JSON bias: that would add the term twice.

## Run and restart

Give the hook execute permission once and run through the launcher:

```sh
chmod u+x universal_bias/add_potential.py
python3 universal_bias/run.py examples/hooh_orca.com \
    --workdir hooh.run --grrm /path/to/GRRM23p --shutdown-seconds 3300
```

Use `--prepare-only` to inspect the generated files. The run directory contains
`JOB.user.com` with the original input and `JOB.com` with the native `SubAddExPot`
setting. For ORCA, the launcher copies the matching `.inp` template. The launcher
expects a fresh or empty destination for a new calculation.

`--resume` requires unchanged source, template, generated input and bias-code
hashes. Reuse the same command with --resume after a GRRM Save&Shutdown.
Changing bias settings or implementation requires a fresh run directory.
For a scheduler submission, choose a distinct run directory for each job.
To resume, explicitly reuse the existing directory and add --resume.
Place any other auxiliary files referenced by relative paths in the run directory.
The `JOB.prepare.json` manifest records the input and implementation hashes used
for restart checks.

## Units, requested derivatives and recovery

The hook receives `INTERMEDIATE JOBBASE PROCESS_ID` from SubAddExPot; the third
argument is an opaque process tag, not necessarily an operating-system PID. Real
GRRM23-3902 Gaussian and ORCA captures have coordinates in Angstrom and
Cartesian derivatives in Hartree/bohr and Hartree/bohr^2. The mathematical
module evaluates the additional terms in bohr using second-order automatic
differentiation. The bias Hessian is analytic; the electronic backend may
compute its Hessian analytically or numerically.

Native `CALC=ENERGY` changes energy only, `FORCE` changes energy/gradient, and
`FREQUENCY` changes energy/gradient/Hessian. Unrequested placeholder Hessians,
coordinates, dipoles and other electronic properties retain their original
bytes. The common serializer is `interface/grrm_io.py`; the xTB adapter
uses the same numerical serialization.

`JOB.bias_state/` contains original native snapshots, SHA256 transaction
records and traces. These are automatically generated recovery/diagnostic
files, not external configuration. Locking and content hashes prevent a
repeated or concurrent callback from adding the same term twice. Recovery
metadata is saved before the modified payload is committed. A failed callback
preserves its input and replaces the intermediate with an explicit error so
GRRM cannot silently continue using an unmodified potential.

Keep the complete run directory for restart and provenance. For final TS,
frequency and IRC on the physical surface, use a fresh source/run directory
with AddTorsionBias removed or disabled, then verify the imaginary mode and both
IRC endpoint structures.

## Validation

The tests use actual native Gaussian/ORCA captures, independent finite
differences of the potential, derivative-task masking, duplicate/concurrent
callbacks, interrupted transactions, parser rejection and safe preparation.
`validate_real.py` checks live GRRM runs, including that GRRM read the modified
energy and unrelated properties were preserved. See `validation/summary.json` for the tests executed on this source version.
Live validation requires an allocated compute node and separately installed
licensed programs; replay-test success is not reported as a new live calculation.

The syntax authority is the GRRM23 manual's `SubAddExPot` option: it invokes
the user command immediately before reading a standard electronic-structure
intermediate and permits modification of its energy and derivatives.
