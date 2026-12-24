"""Run the public finite, MLFMM, and periodic performance profiles.

The individual profiling scripts remain useful for targeted work.  This small
orchestrator provides one reproducible command for refreshing the documented
finite, MLFMM, and periodic snapshots without sharing CuPy allocator state
between cases. Every finite backend/dtype case includes one far/near
postprocessing run; when both cache modes are requested, the profile script
reuses the primary solved result instead of repeating that field work. The
MLFMM family runs the table's full solves and one-iteration large-size probes.
Pairwise periodic W-cache-on cases likewise include the documented NumPy and
CuPy exterior-xy, interior-xy, and xz field maps.
Periodic NumPy cache-off is retained as a one-iteration reference probe: its
full solve is impractical for the 500-particle profile geometry, but its
single-iteration cost remains useful for extrapolation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "pyceles").is_dir():
            return parent
    raise FileNotFoundError("Could not locate the pyceles repository root.")


def _case_has_summary(case: dict[str, Any]) -> bool:
    output_dir = Path(case["output_dir"])
    summary_name = str(
        case.get("summary_name")
        or (
            "profile_periodic_summary.json"
            if Path(case["script"]).name == "periodic_phases.py"
            else "profile_summary.json"
        )
    )
    summary_path = output_dir / summary_name
    if not summary_path.is_file():
        return False
    required_phases = {str(phase) for phase in case.get("required_phases", ())}
    required_n_values = {int(value) for value in case.get("required_n_values", ())}
    if not required_phases and not required_n_values:
        return True
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    if required_n_values:
        rows = payload.get("results")
        if payload.get("status") != "completed" or not isinstance(rows, list):
            return False
        expected_residual_check = case.get("required_terminal_true_residual")
        completed_n_values: set[int] = set()
        for row in rows:
            if not isinstance(row, dict) or row.get("status") != "completed":
                continue
            if row.get("coupling_backend") != "mlfmm":
                continue
            try:
                n_particles = int(row["n_particles"])
            except (KeyError, TypeError, ValueError):
                continue
            if expected_residual_check is not None:
                solver_result = row.get("solver_result")
                if (
                    not isinstance(solver_result, dict)
                    or solver_result.get("terminal_true_residual_checked")
                    is not expected_residual_check
                ):
                    continue
                if expected_residual_check and solver_result.get("info") != 0:
                    continue
            completed_n_values.add(n_particles)
        if not required_n_values.issubset(completed_n_values):
            return False
    if not required_phases:
        return True
    phases = payload.get("phases", ())
    if not isinstance(phases, list):
        return False
    completed_phases = {
        str(phase.get("phase")) for phase in phases if isinstance(phase, dict) and "phase" in phase
    }
    return required_phases.issubset(completed_phases)


def _case(
    *,
    name: str,
    script: str,
    arguments: list[str],
    output_dir: Path,
    skipped_reason: str | None = None,
    required_phases: tuple[str, ...] = (),
    summary_name: str | None = None,
    required_n_values: tuple[int, ...] = (),
    required_terminal_true_residual: bool | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "script": script,
        "arguments": arguments,
        "output_dir": str(output_dir),
        "skipped_reason": skipped_reason,
        "required_phases": list(required_phases),
        "summary_name": summary_name,
        "required_n_values": list(required_n_values),
        "required_terminal_true_residual": required_terminal_true_residual,
    }


def _field_arguments(
    args: argparse.Namespace,
    *,
    periodic: bool,
    include_postprocessing: bool,
) -> list[str]:
    if args.skip_farfield and not args.skip_nearfield:
        raise ValueError(
            "--skip-farfield also requires --skip-nearfield because the finite "
            "profile uses the far-field payload for near-field evaluation."
        )
    result: list[str] = []
    if not include_postprocessing:
        result.append("--skip-nearfield")
        if not periodic:
            result.append("--skip-farfield")
        return result
    if args.skip_nearfield:
        result.append("--skip-nearfield")
    if args.skip_farfield and not periodic:
        result.append("--skip-farfield")
    return result


def _periodic_precision_arguments(args: argparse.Namespace) -> list[str]:
    return [
        "--compute-dtype",
        str(args.periodic_compute_dtype),
        "--accum-dtype",
        str(args.periodic_accum_dtype),
    ]


def _finite_required_phases(
    args: argparse.Namespace,
    *,
    include_postprocessing: bool,
) -> tuple[str, ...]:
    if not include_postprocessing:
        return ()
    phases: list[str] = []
    if not args.skip_farfield:
        phases.append("farfield")
    if not args.skip_nearfield:
        phases.append("nearfield")
    return tuple(phases)


def _periodic_required_phases(
    args: argparse.Namespace,
    *,
    include_postprocessing: bool,
) -> tuple[str, ...]:
    if include_postprocessing and not args.skip_nearfield:
        return ("nearfield_xy", "nearfield_xy_interior", "nearfield_xz")
    return ()


def _mlfmm_cases(args: argparse.Namespace, output_root: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    sizes = ((2_000, False), (10_000, False), (250_000, True), (500_000, True), (1_000_000, True))
    for backend in args.backends:
        for dtype in ("complex128", "complex64"):
            for n_particles, is_probe in sizes:
                if backend == "numpy" and n_particles != 2_000:
                    continue
                if is_probe and args.skip_mlfmm_probes:
                    continue

                measurement = "probe" if is_probe else "solve"
                name = f"mlfmm_{backend}_{dtype}_n{n_particles}_{measurement}"
                case_dir = output_root / name
                command = [
                    "--out-dir",
                    str(case_dir),
                    "--n-values",
                    str(n_particles),
                    "--couplings",
                    "mlfmm",
                    "--operator-backend",
                    backend,
                    "--compute-dtype",
                    dtype,
                    "--accum-dtype",
                    "complex128",
                    "--lmax",
                    "3",
                    "--solver",
                    "bicgstab",
                    "--solver-rtol",
                    "1e-4",
                    "--solver-maxiter",
                    "1" if is_probe else "1000",
                    "--target-volume-fraction",
                    "0.10",
                    "--mlfmm-max-leaf-particles",
                    "32",
                    "--mlfmm-leaf-size-radius-factor",
                    "4",
                    "--mlfmm-accuracy-level",
                    "3",
                    "--mlfmm-order-additive",
                    "2",
                ]
                if is_probe:
                    command.append("--skip-final-residual-check")
                cases.append(
                    _case(
                        name=name,
                        script="benchmarks/scaling/finite_pairwise_mlfmm.py",
                        arguments=command,
                        output_dir=case_dir,
                        summary_name="summary.json",
                        required_n_values=(n_particles,),
                        required_terminal_true_residual=not is_probe,
                    )
                )
    return cases


def _build_cases(args: argparse.Namespace, output_root: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    backends = tuple(str(backend) for backend in args.backends)
    if args.suite in ("finite", "all"):
        for backend in backends:
            for dtype in ("complex128", "complex64"):
                name = f"finite_{backend}_{dtype}"
                case_dir = output_root / name
                command = [
                    "--operator-backend",
                    backend,
                    "--compute-dtype",
                    dtype,
                    "--accum-dtype",
                    "complex128",
                    "--solver",
                    "bicgstab",
                    "--cache-mode",
                    args.finite_cache_mode,
                    "--dx",
                    "40",
                    "--out-dir",
                    str(case_dir),
                ]
                include_postprocessing = not args.skip_postprocessing
                command.extend(
                    _field_arguments(
                        args,
                        periodic=False,
                        include_postprocessing=include_postprocessing,
                    )
                )
                cases.append(
                    _case(
                        name=name,
                        script="benchmarks/profiling/finite_phases.py",
                        arguments=command,
                        output_dir=case_dir,
                        required_phases=_finite_required_phases(
                            args,
                            include_postprocessing=include_postprocessing,
                        ),
                    )
                )

    if args.suite in ("mlfmm", "all"):
        cases.extend(_mlfmm_cases(args, output_root))

    if args.suite in ("periodic", "all"):
        periodic_precision = _periodic_precision_arguments(args)
        for backend in backends:
            name = f"periodic_ewald_{backend}_cache_on"
            case_dir = output_root / name
            include_postprocessing = not args.skip_postprocessing
            cases.append(
                _case(
                    name=name,
                    script="benchmarks/profiling/periodic_phases.py",
                    arguments=[
                        "--coupling-backend",
                        "pairwise",
                        "--operator-backend",
                        backend,
                        *periodic_precision,
                        "--periodic-method",
                        "ewald",
                        "--cache-mode",
                        "on",
                        "--solver",
                        "gmres",
                        "--solver-maxiter",
                        str(args.periodic_maxiter),
                        "--out-dir",
                        str(case_dir),
                        *_field_arguments(
                            args,
                            periodic=True,
                            include_postprocessing=include_postprocessing,
                        ),
                    ],
                    output_dir=case_dir,
                    required_phases=_periodic_required_phases(
                        args,
                        include_postprocessing=include_postprocessing,
                    ),
                )
            )

            if not args.skip_periodic_cache_off:
                cache_off_name = f"periodic_ewald_{backend}_cache_off"
                cache_off_dir = output_root / cache_off_name
                if backend == "numpy":
                    cache_off_name = f"{cache_off_name}_1iter"
                    cache_off_dir = output_root / cache_off_name
                    cases.append(
                        _case(
                            name=cache_off_name,
                            script="benchmarks/profiling/periodic_phases.py",
                            arguments=[
                                "--coupling-backend",
                                "pairwise",
                                "--operator-backend",
                                backend,
                                *periodic_precision,
                                "--periodic-method",
                                "ewald",
                                "--cache-mode",
                                "off",
                                "--solver",
                                "gmres",
                                "--solver-maxiter",
                                str(args.numpy_cache_off_maxiter),
                                "--skip-final-residual-check",
                                "--out-dir",
                                str(cache_off_dir),
                                *_field_arguments(
                                    args,
                                    periodic=True,
                                    include_postprocessing=False,
                                ),
                            ],
                            output_dir=cache_off_dir,
                        )
                    )
                else:
                    cases.append(
                        _case(
                            name=cache_off_name,
                            script="benchmarks/profiling/periodic_phases.py",
                            arguments=[
                                "--coupling-backend",
                                "pairwise",
                                "--operator-backend",
                                backend,
                                *periodic_precision,
                                "--periodic-method",
                                "ewald",
                                "--cache-mode",
                                "off",
                                "--solver",
                                "gmres",
                                "--solver-maxiter",
                                str(args.periodic_maxiter),
                                "--out-dir",
                                str(cache_off_dir),
                                *_field_arguments(
                                    args,
                                    periodic=True,
                                    include_postprocessing=False,
                                ),
                            ],
                            output_dir=cache_off_dir,
                        )
                    )

            if not args.skip_direct:
                name = f"periodic_ewald_direct_{backend}"
                case_dir = output_root / name
                cases.append(
                    _case(
                        name=name,
                        script="benchmarks/profiling/periodic_phases.py",
                        arguments=[
                            "--coupling-backend",
                            "pairwise",
                            "--operator-backend",
                            backend,
                            *periodic_precision,
                            "--periodic-method",
                            "ewald",
                            "--cache-mode",
                            "off",
                            "--solver",
                            "direct",
                            "--skip-nearfield",
                            "--skip-final-residual-check",
                            "--out-dir",
                            str(case_dir),
                        ],
                        output_dir=case_dir,
                    )
                )

        if not args.skip_rayleigh:
            coupling = "pairwise"
            method = "rayleigh"
            method_name = "rayleigh"
            name = f"periodic_{method_name}_cupy"
            case_dir = output_root / name
            cases.append(
                _case(
                    name=name,
                    script="benchmarks/profiling/periodic_phases.py",
                    arguments=[
                        "--coupling-backend",
                        coupling,
                        "--operator-backend",
                        "cupy",
                        *periodic_precision,
                        "--periodic-method",
                        method,
                        "--cache-mode",
                        "off",
                        "--solver",
                        "gmres",
                        "--solver-maxiter",
                        str(args.periodic_maxiter),
                        "--out-dir",
                        str(case_dir),
                        *_field_arguments(
                            args,
                            periodic=True,
                            include_postprocessing=False,
                        ),
                    ],
                    output_dir=case_dir,
                )
            )
            if "numpy" in backends:
                name = f"periodic_{method_name}_numpy_1iter"
                case_dir = output_root / name
                cases.append(
                    _case(
                        name=name,
                        script="benchmarks/profiling/periodic_phases.py",
                        arguments=[
                            "--coupling-backend",
                            coupling,
                            "--operator-backend",
                            "numpy",
                            *periodic_precision,
                            "--periodic-method",
                            method,
                            "--cache-mode",
                            "off",
                            "--solver",
                            "gmres",
                            "--solver-maxiter",
                            str(args.numpy_advanced_maxiter),
                            "--skip-final-residual-check",
                            "--out-dir",
                            str(case_dir),
                            *_field_arguments(
                                args,
                                periodic=True,
                                include_postprocessing=False,
                            ),
                        ],
                        output_dir=case_dir,
                    )
                )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the reproducible public finite, MLFMM, and periodic performance profiles."
    )
    parser.add_argument("--suite", choices=("finite", "mlfmm", "periodic", "all"), default="all")
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("numpy", "cupy"),
        default=("numpy", "cupy"),
        help="Operator backends to include (default: numpy cupy).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/performance_suite"),
        help="Root directory for one subdirectory per benchmark case.",
    )
    parser.add_argument(
        "--finite-cache-mode",
        choices=("off", "on", "both"),
        default="off",
        help="Translation-cache mode for the finite-cluster profiles.",
    )
    parser.add_argument("--periodic-maxiter", type=int, default=800)
    parser.add_argument(
        "--periodic-compute-dtype",
        choices=("complex64", "complex128"),
        default="complex128",
        help="Compute dtype for all periodic profile cases.",
    )
    parser.add_argument(
        "--periodic-accum-dtype",
        choices=("complex64", "complex128"),
        default="complex128",
        help="Accumulation dtype for all periodic profile cases.",
    )
    parser.add_argument(
        "--numpy-cache-off-maxiter",
        type=int,
        default=1,
        help="Iteration count for the slow NumPy periodic cache-off reference probe.",
    )
    parser.add_argument(
        "--numpy-advanced-maxiter",
        type=int,
        default=1,
        help="Iteration count for the slow NumPy Rayleigh probe.",
    )
    parser.add_argument("--skip-periodic-cache-off", action="store_true")
    parser.add_argument("--skip-direct", action="store_true")
    parser.add_argument("--skip-rayleigh", action="store_true")
    parser.add_argument(
        "--skip-mlfmm-probes",
        action="store_true",
        help="Skip the one-iteration MLFMM cases at 250,000 particles and above.",
    )
    parser.add_argument(
        "--skip-postprocessing",
        action="store_true",
        help="Skip all finite far/near and periodic near-field postprocessing cases.",
    )
    parser.add_argument("--skip-nearfield", action="store_true")
    parser.add_argument("--skip-farfield", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse cases with an existing completed summary.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = _repo_root()
    output_root = (root / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    try:
        cases = _build_cases(args, output_root)
    except ValueError as exc:
        parser.error(str(exc))

    manifest: dict[str, Any] = {
        "suite": args.suite,
        "python": sys.executable,
        "output_root": str(output_root),
        "cases": [],
    }
    for case in cases:
        record = dict(case)
        if case["skipped_reason"] is not None:
            print(f"SKIP {case['name']}: {case['skipped_reason']}")
            record["status"] = "skipped"
            manifest["cases"].append(record)
            continue
        if args.reuse_existing and _case_has_summary(case):
            print(f"REUSE {case['name']}: existing profile summary")
            record["status"] = "reused"
            manifest["cases"].append(record)
            continue
        command = [sys.executable, str(root / Path(case["script"])), *case["arguments"]]
        record["command"] = command
        print(f"\n=== {case['name']} ===")
        print(subprocess.list2cmdline(command))
        if args.dry_run:
            record["status"] = "planned"
            manifest["cases"].append(record)
            continue
        completed = subprocess.run(command, cwd=root, check=False)
        record["returncode"] = int(completed.returncode)
        record["status"] = "completed" if completed.returncode == 0 else "failed"
        manifest["cases"].append(record)
        if completed.returncode != 0 and not args.continue_on_error:
            manifest["status"] = "failed"
            (output_root / "suite_manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            raise SystemExit(completed.returncode)

    manifest["status"] = "planned" if args.dry_run else "completed"
    manifest_path = output_root / "suite_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote suite manifest: {manifest_path}")
    if any(case.get("status") == "failed" for case in manifest["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
