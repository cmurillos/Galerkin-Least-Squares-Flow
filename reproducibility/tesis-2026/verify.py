"""Check the chapter 6 sources, installed revisions and four small numerical cases."""

import hashlib
import importlib
import json
import sys
from importlib.metadata import distribution
from pathlib import Path

COMMITS = {
    "galerkin-least-squares-flow": "d9bb1cbc9747d45a25ef4ff73836487c4e8817fe",
    "numerical-galerkin-field": "9bc9fc5cd05fd6d61659d2abe0ad8c1ef7c08936",
}
# Files of the experiment revision dd2dbd7230957e6398d2f695d540ed3b21f7fa55.
FILES = {
    "GLSF_experimentos_cap6.ipynb": "39a779adda85d0aee26570a4e7c9d7222d8aaa5e23d3b2f47df81ace14be7b11",
    "experimentos_tesis.py": "184eacb29cffc9c3a3a121c2a78520e15f6841028456b14773bc57b49678b62b",
    "figuras_tesis.py": "486e7bf882577219b0b273799c9e0eb332f5ca0592fce24d329f711d23b7039a",
}


def check_sources(directory):
    for name, digest in FILES.items():
        data = (directory / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"{name} differs from the chapter 6 revision dd2dbd7.")
    print("Chapter 6 sources match dd2dbd7.")


def check_installation():
    for name, expected in COMMITS.items():
        info = json.loads(distribution(name).read_text("direct_url.json") or "{}")
        actual = info.get("vcs_info", {}).get("commit_id")
        if actual != expected:
            raise RuntimeError(
                f"{name}: expected {expected}, found {actual}. Install requirements.txt."
            )
        print(name, actual)


def main():
    directory = Path("experiments/tesis_cap6").resolve()
    check_sources(directory)
    check_installation()
    import torch

    sys.path.insert(0, str(directory))
    ex = importlib.import_module("experimentos_tesis")
    importlib.import_module("figuras_tesis")
    torch.set_num_threads(1)
    cases = [
        (ex.heat_problem, 1),
        (ex.wave_problem, 1),
        (ex.kdv_problem, 2),
        (ex.navier_stokes_problem, 2),
    ]
    for build, degree in cases:
        problem = build(8)
        radius = ex.initial_radius(problem)
        flow, _ = ex.fit(problem, radius, degree, 4 * ex.feature_count(8, degree))
        z = ex.held_out_states(8, radius, count=16, seed=782)
        torch.testing.assert_close(flow.velocity(z), problem.field(z), rtol=1e-9, atol=1e-10)
        z0 = problem.coordinates()[0]
        times = torch.tensor([0.0, 0.001], dtype=z0.dtype)
        exact = problem.field.solve(z0, times, tolerance=ex.TOLERANCE)
        fitted = flow.solve(z0, times, tolerance=ex.TOLERANCE)
        torch.testing.assert_close(fitted, exact, rtol=1e-7, atol=1e-9)
        print(f"{problem.name}: field and short trajectory OK")


if __name__ == "__main__":
    main()
