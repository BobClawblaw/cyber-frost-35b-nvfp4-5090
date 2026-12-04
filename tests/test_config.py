"""Unit tests for recipe configuration, validation, and command rendering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cuda import config, systemd


class TestConfig(unittest.TestCase):
    def test_defaults_validate_cleanly(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={})
        self.assertEqual(config.validate(s), [])
        self.assertEqual(s.repo, "Blackfrost-AI/Cyber-Frost-35B-NVFP4")
        self.assertTrue(s.vision)
        self.assertEqual(s.context, 196608)
        self.assertEqual(s.chunk, 512)
        self.assertEqual(s.sm, 120)
        self.assertTrue(s.effective_drafts)
        env = s.serve_env()
        self.assertEqual(env["TF_FLASHNEXT_CHUNK"], "512")
        self.assertEqual(env["TF_FLASHNEXT_CHUNK_SOLO"], "512")
        args = s.serve_args()
        self.assertIn("--vision", args)
        self.assertIn("--context", args)
        self.assertIn("196608", args)
        self.assertNotIn("--no-drafts", args)
        self.assertIn("--no-thinking", args)

    def test_text_only_262k_override(self) -> None:
        s = config.load(
            local_path=Path("/nonexistent/local.toml"),
            environ={"VISION": "false", "CONTEXT": "262144"},
        )
        self.assertEqual(config.validate(s), [])
        self.assertFalse(s.vision)
        self.assertEqual(s.context, 262144)
        args = s.serve_args()
        self.assertNotIn("--vision", args)
        self.assertIn("262144", args)

    def test_lib_dir_wires_jpeg_and_webp_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ld = Path(td)
            (ld / "libturbojpeg.so.0").write_bytes(b"")
            (ld / "libwebpdecoder.so.3").write_bytes(b"")
            s = config.load(
                local_path=Path("/nonexistent/local.toml"),
                environ={"LIB_DIR": str(ld)},
            )
            self.assertEqual(config.validate(s), [])
            env = s.serve_env()
            self.assertEqual(env["TENSORFOLD_LIBTURBOJPEG"], str(ld / "libturbojpeg.so.0"))
            self.assertEqual(env["TENSORFOLD_LIBWEBP"], str(ld / "libwebpdecoder.so.3"))

    def test_reference_profile_disables_drafts(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={"PROFILE": "reference"})
        self.assertEqual(config.validate(s), [])
        self.assertFalse(s.effective_drafts)
        self.assertIn("--no-drafts", s.serve_args())

    def test_env_and_local_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local = Path(td) / "local.toml"
            local.write_text(
                '[local]\nport = 8888\n[serve]\ncontext = 131072\nchunk = 1024\nprompt_cache_gib = 1\n',
                encoding="utf-8",
            )
            s = config.load(local_path=local, environ={"PORT": "9999", "THINKING": "true"})
            self.assertEqual(config.validate(s), [])
            self.assertEqual(s.port, 9999)
            self.assertEqual(s.context, 131072)
            self.assertEqual(s.chunk, 1024)
            self.assertEqual(s.prompt_cache_gib, 1.0)
            self.assertTrue(s.thinking)
            self.assertIn("--thinking", s.serve_args())

    def test_validation_rejects_bad_values(self) -> None:
        s = config.load(
            local_path=Path("/nonexistent/local.toml"),
            environ={"SM": "75", "CONTEXT": "500000", "PROFILE": "invalid"},
        )
        problems = config.validate(s)
        self.assertTrue(any("engine.sm" in p for p in problems))
        self.assertTrue(any("serve.context" in p for p in problems))
        self.assertTrue(any("serve.profile" in p for p in problems))

    def test_systemd_unit_renders(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={})
        unit = systemd.render(s, host="0.0.0.0", port=30000)
        self.assertIn("TF_FLASHNEXT_CHUNK=512", unit)
        self.assertIn("Environment=HOST=0.0.0.0", unit)
        self.assertIn("Environment=PORT=30000", unit)
        self.assertIn("-m cuda up --foreground --no-download", unit)


if __name__ == "__main__":
    unittest.main()
