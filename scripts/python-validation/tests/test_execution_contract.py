"""Execution-contract tests with real children and synthetic backend evidence."""

from __future__ import annotations

import ast
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from test_runner import runner


class ExecutionContractTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name)
        self.case = {
            "id": "case.py",
            "path": "case.py",
            "kind": "example",
            "disposition": "run",
            "compute_scope": "fdtd_cuda",
            "gpu_contract": "cuda_dispatch",
            "reason": "Synthetic execution contract probe.",
            "tier": ["smoke"],
            "timeout_seconds": 10,
            "comparison": {"mode": "normalized_stdout", "ignore_regex": []},
            "command": ["{python}", "-S", "{path}"],
        }
        artifact = {"path": str(self.root / "artifact"), "sha256": "0" * 64}
        self.runtime = {
            name: dict(artifact)
            for name in (
                "python_executable", "meep_module", "extension", "libmeep",
                "fontconfig_file",
            )
        }
        self.runtime.update({
            "receipt_id": "synthetic",
            "build_home": str(self.root / "sealed-build"),
            "qualification_home": str(self.root / "sealed-qualification"),
            "installed_environment": str(self.root / "sealed-environment"),
        })
        stats = {
            name: self.runtime[name]
            for name in ("python_executable", "meep_module", "extension", "libmeep")
        }
        stats.update({
            "capture_status": "captured",
            "gpu_api_available": True,
            "single_precision": True,
            "with_mpi": True,
            "gpu_compiled": True,
            "runtime_available": True,
            "requested_backend": "cpu",
            "active_backend": "cpu",
            "selected_device": -1,
            "statistics": {"dispatch": {"cpu_curl_calls": 1}},
            "backend_guard": {
                "schema": "gpmeep-validation-backend-guard-events-v2",
                "mode": "disabled", "reason": None, "events": [],
            },
        })
        (self.root / "case.py").write_text(
            "import json, os, pathlib\n"
            f"stats = {stats!r}\n"
            "stats['run_nonce'] = os.environ['GPMEEP_VALIDATION_RUN_NONCE']\n"
            "stats['build_receipt_id'] = os.environ['GPMEEP_VALIDATION_BUILD_RECEIPT_ID']\n"
            "stats['strict_cuda_marker'] = os.environ.get('GPMEEP_VALIDATION_STRICT_CUDA') == '1'\n"
            "pathlib.Path(os.environ['GPMEEP_VALIDATION_STATS_FILE']).write_text(json.dumps(stats))\n"
            "print(json.dumps(dict(os.environ)))\n",
            encoding="utf-8",
        )

    def run_case(self, backend):
        return runner.run_backend(
            self.case, backend, self.root, pathlib.Path(sys.executable),
            self.root / "unused-build", self.root / "unused-hook",
            self.root / "evidence", self.runtime,
        )

    def child_environment(self, run):
        return json.loads(
            (self.root / "evidence" / run["stdout_log"]).read_text()
        )

    def test_declared_team_and_host_route_reach_child_in_cuda_suite(self):
        self.case.update({
            "compute_scope": "host_only",
            "gpu_contract": "none",
            "execution": {
                "backend": "cpu", "omp_num_threads": 2, "omp_dynamic": False,
            },
        })
        runner.validate_case(self.case, self.root)
        with mock.patch.dict(
            os.environ, {"OMP_NUM_THREADS": "9", "OMP_DYNAMIC": "TRUE"}
        ):
            run = self.run_case("cuda")
        self.assertEqual(run["outcome"], "PASS", run["backend_contract_problems"])
        self.assertEqual(run["backend"], "cpu")
        env = self.child_environment(run)
        self.assertEqual(env["OMP_NUM_THREADS"], "2")
        self.assertEqual(env["OMP_DYNAMIC"], "FALSE")
        self.assertEqual(env["MEEP_GPU_BACKEND"], "cpu")
        self.assertEqual(env["GPMEEP_VALIDATION_EXPECTED_BACKEND"], "cpu")
        self.assertNotIn("GPMEEP_VALIDATION_STRICT_CUDA", env)
        ok, problems = runner.verify_backend_contract(
            self.case, "cuda", run["statistics"], self.runtime, run["run_nonce"]
        )
        self.assertTrue(ok, problems)

    def test_ordinary_case_still_gets_one_thread(self):
        with mock.patch.dict(
            os.environ, {"OMP_NUM_THREADS": "9", "OMP_DYNAMIC": "TRUE"}
        ):
            run = self.run_case("cpu")
        self.assertEqual(run["outcome"], "PASS")
        env = self.child_environment(run)
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        self.assertEqual(env["OMP_DYNAMIC"], "FALSE")

    def use_suite_backend_evidence(self):
        path = self.root / "case.py"
        path.write_text(path.read_text().replace(
            "stats['run_nonce'] =",
            "stats['requested_backend'] = os.environ['MEEP_GPU_BACKEND']\n"
            "stats['active_backend'] = os.environ['MEEP_GPU_BACKEND']\n"
            "stats['selected_device'] = 0 if stats['active_backend'] == 'cuda' else -1\n"
            "stats['run_nonce'] =",
        ))

    def test_ordinary_host_only_case_keeps_cuda_backend(self):
        self.case.update(compute_scope="host_only", gpu_contract="none")
        self.use_suite_backend_evidence()
        run = self.run_case("cuda")
        self.assertEqual(run["outcome"], "PASS", run["backend_contract_problems"])
        self.assertEqual(run["backend"], "cuda")
        env = self.child_environment(run)
        self.assertEqual(env["MEEP_GPU_BACKEND"], "cuda")
        self.assertEqual(env["GPMEEP_VALIDATION_EXPECTED_BACKEND"], "cuda")
        self.assertEqual(env["GPMEEP_VALIDATION_STRICT_CUDA"], "1")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        self.assertEqual(env["OMP_DYNAMIC"], "FALSE")
        stats = {**run["statistics"], "active_backend": "cpu"}
        ok, problems = runner.verify_backend_contract(
            self.case, "cuda", stats, self.runtime, run["run_nonce"]
        )
        self.assertFalse(ok)
        self.assertIn("active backend is 'cpu', not 'cuda'", problems)

    def test_strict_cuda_case_still_refuses_cpu_execution(self):
        run = self.run_case("cuda")
        self.assertEqual(run["outcome"], "BACKEND_CONTRACT_FAILED")
        env = self.child_environment(run)
        self.assertEqual(env["MEEP_GPU_BACKEND"], "cuda")
        self.assertEqual(env["GPMEEP_VALIDATION_STRICT_CUDA"], "1")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        problems = run["backend_contract_problems"]
        self.assertIn("requested backend is 'cpu', not 'cuda'", problems)
        self.assertIn("active backend is 'cpu', not 'cuda'", problems)
        self.assertIn("strict CUDA run recorded 1 CPU fallback calls", problems)

    def test_inconsistent_declarations_refused_before_launch(self):
        valid = {"backend": "suite", "omp_num_threads": 1, "omp_dynamic": False}
        invalid = [None, {}, {**valid, "extra": 1}]
        invalid.extend(
            {**valid, "backend": value} for value in ("cpu", "cuda", None)
        )
        invalid.extend(
            {**valid, "omp_num_threads": value}
            for value in (True, 0, -1, 2.0, "2")
        )
        invalid.extend(
            {**valid, "omp_dynamic": value} for value in (True, 0, "FALSE")
        )
        for execution in invalid:
            with self.subTest(execution=execution):
                self.case["execution"] = execution
                manifest = {
                    "schema_version": runner.SCHEMA_VERSION,
                    "inventory": [{**self.case, "glob": "case.py"}],
                }
                manifest_path = self.root / "manifest.json"
                manifest_path.write_text(json.dumps(manifest))
                with mock.patch.object(runner, "validation_snapshot") as snapshot:
                    self.assertEqual(runner.main([
                        "--repo", str(self.root), "--manifest", str(manifest_path),
                        "--output", str(self.root / "evidence"),
                    ]), runner.EXIT_MANIFEST_INVALID)
                snapshot.assert_not_called()
                with mock.patch.object(runner, "run_bounded_process") as launch:
                    with self.assertRaises(runner.ManifestError):
                        self.run_case("cuda")
                launch.assert_not_called()
        self.case.update(
            compute_scope="host_only", gpu_contract="none", execution=valid
        )
        runner.validate_case(self.case, self.root)
        self.assertEqual(
            runner.case_execution_contract(self.case, "cuda")["backend"], "cuda"
        )
        self.case["execution"] = {**valid, "backend": "cpu"}
        self.case["gpu_contract"] = "cuda_dispatch"
        with self.assertRaises(runner.ManifestError):
            runner.case_execution_contract(self.case, "cuda")

    def test_checked_in_manifest_changes_only_material_team(self):
        repo = pathlib.Path(__file__).resolve().parents[3]
        manifest = runner.load_json(
            repo / "scripts/python-validation/manifest.json"
        )
        material_path = "python/tests/test_material_omp.py"
        declarations = [
            rule for rule in manifest["inventory"] + manifest["overrides"]
            if "execution" in rule
        ]
        self.assertEqual([rule["glob"] for rule in declarations], [material_path])
        cases = runner.materialize_cases(manifest, repo)
        case = next(case for case in cases if case["path"] == material_path)
        self.assertEqual(runner.case_execution_contract(case, "cuda"), {
            "backend": "cpu", "omp_num_threads": 2, "omp_dynamic": False,
        })
        self.assertEqual(case["expected_unittest"]["count"], 4)
        for case in cases:
            if case["disposition"] == "run" and case["path"] != material_path:
                with self.subTest(path=case["path"]):
                    self.assertEqual(runner.case_execution_contract(case, "cuda"), {
                        "backend": "cuda", "omp_num_threads": 1, "omp_dynamic": False,
                    })

    def test_new_host_registrations_pin_source_identities(self):
        repo = pathlib.Path(__file__).resolve().parents[3]
        cases = runner.materialize_cases(runner.load_json(
            repo / "scripts/python-validation/manifest.json"
        ), repo)
        for name in ("test_backend_memory_estimate", "test_dft_decay"):
            path = f"python/tests/{name}.py"
            case = next(case for case in cases if case["path"] == path)
            tree = ast.parse((repo / path).read_text())
            identities = sorted(
                f"{name}.{cls.name}.{method.name}"
                for cls in tree.body if isinstance(cls, ast.ClassDef)
                for method in cls.body if isinstance(method, ast.FunctionDef)
                and method.name.startswith("test_")
            )
            with self.subTest(path=path):
                self.assertEqual(case["expected_unittest"], {
                    "count": len(identities), "identities": identities,
                })
                self.assertEqual(case["compute_scope"], "host_only")
                self.assertEqual(case["gpu_contract"], "none")
                self.assertNotIn("execution", case)

    def run_paired_suite(self):
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(json.dumps({
            "schema_version": runner.SCHEMA_VERSION,
            "inventory": [{**self.case, "glob": "case.py"}],
        }))
        snapshot = {"available": True, "runtime_contract": self.runtime}
        provenance = {
            "git_head": {}, "manifest": str(manifest_path),
            "python_executable": sys.executable, "build_python": "synthetic",
        }
        with (
            mock.patch.object(runner, "validation_snapshot", return_value=snapshot),
            mock.patch.object(runner, "collect_provenance", return_value=provenance),
            mock.patch.object(runner, "run_backend", wraps=runner.run_backend) as launch,
        ):
            status = runner.main([
                "--repo", str(self.root), "--manifest", str(manifest_path),
                "--output", str(self.root / "evidence"), "--backend", "both",
            ])
        self.assertEqual(status, runner.EXIT_OK)
        report = json.loads((self.root / "evidence/report.json").read_text())
        return launch, report

    def test_explicit_cpu_case_runs_once_in_paired_suite(self):
        self.case.update(compute_scope="host_only", gpu_contract="none", execution={
            "backend": "cpu", "omp_num_threads": 2, "omp_dynamic": False,
        })
        launch, report = self.run_paired_suite()
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[1], "cpu")
        self.assertEqual(set(report["results"][0]["runs"]), {"cpu"})
        self.assertEqual(report["results"][0]["runs"]["cpu"]["outcome"], "PASS")
        self.assertEqual(
            report["results"][0]["comparison"]["outcome"], "SINGLE_BACKEND_ONLY"
        )

    def test_ordinary_host_only_case_runs_in_both_suites(self):
        self.case.update(compute_scope="host_only", gpu_contract="none")
        self.case["comparison"]["ignore_regex"] = [r"^\{.*\}$"]
        self.use_suite_backend_evidence()
        path = self.root / "case.py"
        path.write_text(path.read_text() + "print('host oracle passed')\n")
        launch, report = self.run_paired_suite()
        self.assertEqual([call.args[1] for call in launch.call_args_list], ["cpu", "cuda"])
        self.assertEqual(set(report["results"][0]["runs"]), {"cpu", "cuda"})
        for run in report["results"][0]["runs"].values():
            self.assertEqual(run["outcome"], "PASS")


if __name__ == "__main__":
    unittest.main()
