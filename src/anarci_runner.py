"""WSL-side ANARCI runner, invoked as a subprocess from src/numbering.py.

ANARCI and its HMMER dependency have no native Windows build path: bioconda
(the only channel that ships prebuilt ANARCI/HMMER packages) only publishes
linux-64/osx-64/osx-arm64 builds. On this Windows development machine, both
are installed in a WSL Ubuntu conda environment named ``anarci`` instead
(``conda create -n anarci -c conda-forge -c bioconda hmmer anarci python=3.10``).

This script is the small, dependency-light bridge that runs inside that WSL
environment: it reads a JSON list of ``{"id": ..., "sequence": ...}`` records
from stdin, runs ``anarci.anarci`` with the IMGT scheme, and writes a JSON
list of per-sequence results to stdout - one entry per input sequence, in
order, each either ``null`` (ANARCI found no domain) or an object with
``chain_type``, ``e_value``, and ``numbering`` (a list of
``[position, insertion, residue]`` triples for the first identified domain,
insertion-code residues included so callers can drop them if unwanted).

Not intended to be imported - run standalone inside the ``anarci`` conda env.
"""

import contextlib
import io
import json
import sys


def run(records):
    from anarci import anarci

    sequences = [(record["id"], record["sequence"]) for record in records]
    # ANARCI prints diagnostic messages (e.g. species-restriction fallback
    # notices) directly to stdout rather than stderr or a logger. Since
    # stdout here is the JSON channel back to the Windows-side caller, those
    # messages must be swallowed rather than let them corrupt the payload.
    with contextlib.redirect_stdout(io.StringIO()):
        numbering, alignment_details, _hit_tables = anarci(
            sequences, scheme="imgt", output=False
        )

    results = []
    for domains, details in zip(numbering, alignment_details):
        if not domains or not details:
            results.append(None)
            continue

        numbered_sequence, _start, _end = domains[0]
        detail = details[0]
        results.append(
            {
                "chain_type": detail.get("chain_type"),
                "e_value": detail.get("evalue"),
                "numbering": [
                    [position, insertion, residue]
                    for (position, insertion), residue in numbered_sequence
                    if residue != "-"
                ],
            }
        )
    return results


def main():
    records = json.load(sys.stdin)
    results = run(records)
    json.dump(results, sys.stdout)


if __name__ == "__main__":
    main()
