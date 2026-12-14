from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DockerLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.docker_dir = root / "repo" / "docker"
        self.docker_dir.mkdir(parents=True)
        (root / "dchan").mkdir()
        self.bin_dir = root / "bin"
        self.bin_dir.mkdir()
        for name in ("docker_run", "docker_build", "docker_config"):
            shutil.copy2(ROOT / "docker" / name, self.docker_dir / name)
        self._command("docker", 'printf "%s\\n" "$@"')
        self._command("nvidia-smi", 'printf "7.5\\n"')
        self._command(
            "xauth",
            'if [ "$1" = nlist ]; then echo "0100abcd"; else cat >/dev/null; fi',
        )
        self.env = {
            "HOME": str(root),
            "PATH": f"{self.bin_dir}:/usr/bin:/bin",
            "DISPLAY": "",
        }

    def _command(self, name, body):
        path = self.bin_dir / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)

    def _run(self, script="docker_run", **variables):
        return subprocess.run(
            [str(self.docker_dir / script)],
            env={**self.env, **variables},
            text=True,
            capture_output=True,
            check=False,
        )

    def test_mounts_and_headless_launch(self):
        output = Path(self.temp.name) / "output data"
        input_data = Path(self.temp.name) / "stereopolis"
        reference = Path(self.temp.name) / "reference"
        output.mkdir()
        input_data.mkdir()
        reference.mkdir()
        result = self._run(HOST_OUTPUT_DATA_ROOT=str(output), HOST_INPUT_STEREOPOLIS_DATA_ROOT=str(input_data), HOST_REFERENCE_DATA_ROOT=str(reference))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"{output}:/mnt/store_dai:rw", result.stdout)
        self.assertIn(f"/mnt/store_dai={output}", result.stdout)
        self.assertIn(f"{input_data}:/mnt/store_opolis:ro", result.stdout)
        self.assertIn(f"/mnt/store_opolis={input_data}", result.stdout)
        self.assertIn(f"{reference}:/mnt/store_ref:ro", result.stdout)
        self.assertIn(f"/mnt/store_ref={reference}", result.stdout)
        self.assertIn("DISPLAY=\n", result.stdout)
        self.assertNotIn("XAUTHORITY=", result.stdout)
        self.assertNotIn("--build", result.stdout)

    def test_ssh_x11_cookie_is_mounted_and_cleaned_up(self):
        result = self._run(DISPLAY="localhost:10.0", TMPDIR=self.temp.name)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DISPLAY=localhost:10.0", result.stdout)
        self.assertIn("XAUTHORITY=/tmp/mast3r-xauth", result.stdout)
        self.assertEqual(list(Path(self.temp.name).glob("mast3r-xauth.*")), [])

    @unittest.skipUnless(shutil.which("xauth"), "xauth is required")
    def test_real_xauth_cookie_is_copied_for_container(self):
        xauth = shutil.which("xauth")
        assert xauth is not None
        (self.bin_dir / "xauth").unlink()
        (self.bin_dir / "xauth").symlink_to(xauth)
        authority = Path(self.temp.name) / "authority"
        subprocess.run(
            [xauth, "-f", str(authority), "add", "localhost:10", "MIT-MAGIC-COOKIE-1", "0123456789abcdef0123456789abcdef"],
            check=True,
            capture_output=True,
        )
        self._command(
            "docker",
            'for arg do case "$arg" in *:/tmp/mast3r-xauth:ro) '
            'file="${arg%:/tmp/mast3r-xauth:ro}"; xauth -f "$file" nlist ;; esac; done',
        )
        result = self._run(
            DISPLAY="localhost:10.0",
            XAUTHORITY=str(authority), TMPDIR=self.temp.name,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ffff", result.stdout)
        self.assertIn("0123456789abcdef0123456789abcdef", result.stdout)
        self.assertEqual(list(Path(self.temp.name).glob("mast3r-xauth.*")), [])

    def test_missing_explicit_mount_fails(self):
        for variable in ("HOST_OUTPUT_DATA_ROOT", "HOST_INPUT_STEREOPOLIS_DATA_ROOT", "HOST_REFERENCE_DATA_ROOT", "HOST_DATA_ROOT"):
            with self.subTest(variable=variable):
                result = self._run(**{variable: str(Path(self.temp.name) / "missing")})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"{variable} does not exist", result.stderr)
                self.assertNotIn("compose", result.stdout)

    def test_existing_data_root_remains_supported(self):
        data = Path(self.temp.name) / "data"
        data.mkdir()
        result = self._run(HOST_DATA_ROOT=str(data))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"{data}:/mast3r_ign/data:rw", result.stdout)
        self.assertIn(f"/mast3r_ign/data={data}", result.stdout)

    def test_architecture_is_discovered_and_exported_for_build(self):
        self._command("docker", 'printf "%s\\n" "$TORCH_CUDA_ARCH_LIST" "$GPU_ID" "$@"')
        result = self._run("docker_build", GPU_ID="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith("7.5\n1\n"))

    def test_run_does_not_require_architecture_detection(self):
        self._command("nvidia-smi", "exit 1")
        result = self._run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("mast3r-cuda", result.stdout)


if __name__ == "__main__":
    unittest.main()
