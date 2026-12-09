# Native hook regression fixtures

`general_interface_reference.rrm` is a **synthetic** GRRM-compatible interchange
record. Its generator and expected numerical values are included. It has a
FREQUENCY header so hook tests can distinguish requested derivatives from
placeholder fields. It is not represented as a Gaussian calculation.

`native_gaussian/` contains three unmodified files captured immediately before
the GRRM23 `SubAddExPot` hook reads them: one real HF/STO-3G HOOH frequency
evaluation and two real force evaluations from a minimum optimization.
`native_orca/` contains a real native ORCA HOOH frequency evaluation at the
same method/geometry. Provenance JSON files retain backend/method descriptions, capture dates,
expected energies and SHA256 values. Coordinates in both native interfaces were
verified as Angstrom against the supplied input; derivative values remain
in atomic units.

FORCE records contain a full zero Hessian placeholder. The tests deliberately
also present a FORCE header with a nonzero Hessian payload to ensure that
`CALC`, rather than numerical zeros, selects which derivatives receive bias.
All native prefixes and unrelated property sections must remain unchanged.

Run `python3 universal_bias/tests/test_native_hook.py` from the project root.
The suite performs no quantum calculations or remote actions. It writes only
temporary test records, including two concurrent local callback processes.
It independently finite-differences the scalar projected-vector cosine
potential to check units and added gradient/Hessian values, and checks repeat
reads, backend regeneration, configuration changes, recovery around atomic
commit boundaries, and CLI failure quarantine with raw-byte preservation.
