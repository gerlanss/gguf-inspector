"""Testes do gguf-inspector.

Usa um GGUF sintético mínimo e válido (tests/synthetic.py) e verifica os
campos extraídos pelo inspector, a saída JSON, o resumo legível e os erros
para arquivos inválidos/truncados. Não baixa nada nem precisa de GPU.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inspector import GGUFError, parse_gguf  # noqa: E402
from synthetic import build_synthetic_gguf  # noqa: E402


def run_inspector(path, *extra_args):
    return subprocess.run(
        [sys.executable, str(HERE / "inspector.py"), str(path), *extra_args],
        capture_output=True, text=True, cwd=HERE,
    )


class TestSyntheticGGUF(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gguf = build_synthetic_gguf(Path(self.tmp.name) / "sintetico.gguf")

    def tearDown(self):
        self.tmp.cleanup()

    def test_metadata_fields(self):
        info = parse_gguf(str(self.gguf))
        self.assertEqual(info["gguf_version"], 3)
        self.assertEqual(info["architecture"], "llama")
        self.assertEqual(info["name"], "Modelo Sintetico de Teste")
        self.assertEqual(info["file_type"], 2)
        self.assertEqual(info["file_type_name"], "MOSTLY_Q4_0")
        self.assertEqual(info["quantization_version"], 2)
        self.assertEqual(info["context_length"], 4096)
        self.assertEqual(info["embedding_length"], 2048)
        self.assertEqual(info["block_count"], 12)
        self.assertEqual(info["feed_forward_length"], 5504)
        self.assertEqual(info["attention_head_count"], 16)
        self.assertEqual(info["attention_head_count_kv"], 4)
        self.assertEqual(info["rope_dimension_count"], 128)
        self.assertAlmostEqual(info["rope_freq_base"], 10000.0)
        self.assertEqual(info["tokenizer_model"], "llama")
        self.assertEqual(info["tokenizer_token_count"], 5)
        self.assertEqual(info["tokenizer_bos_token_id"], 1)
        self.assertEqual(info["tokenizer_eos_token_id"], 2)
        # Metadados brutos: array de strings e array de int32 preservados.
        self.assertEqual(
            info["metadata"]["tokenizer.ggml.tokens"],
            ["<unk>", "<s>", "</s>", "olá", "mundo"],
        )
        self.assertEqual(
            info["metadata"]["tokenizer.ggml.token_type"], [1, 3, 3, 1, 1]
        )
        self.assertAlmostEqual(
            info["metadata"]["llama.attention.layer_norm_rms_epsilon"], 1e-5
        )

    def test_tensors(self):
        info = parse_gguf(str(self.gguf))
        self.assertEqual(info["tensor_count"], 2)
        self.assertEqual(info["tensor_types"], {"F32": 1, "Q4_0": 1})
        # Parâmetros: 2048*5 (token_embd) + 2048 (attn_norm) = 12288.
        self.assertEqual(info["total_parameters"], 12288)
        # Dados: Q4_0 10240 elem -> 320 blocos x 18 B = 5760 B;
        # F32 2048 elem x 4 B = 8192 B; total 13952 B.
        self.assertEqual(info["tensor_data_bytes_estimated"], 13952)
        names = [t["name"] for t in info["tensors"]]
        self.assertEqual(names, ["token_embd.weight", "blk.0.attn_norm.weight"])
        self.assertEqual(info["tensors"][0]["dimensions"], [2048, 5])
        self.assertEqual(info["tensors"][0]["type"], "Q4_0")
        self.assertEqual(info["file_size_bytes"], self.gguf.stat().st_size)

    def test_cli_human_summary(self):
        r = run_inspector(self.gguf)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Arquitetura: llama", r.stdout)
        self.assertIn("MOSTLY_Q4_0", r.stdout)
        self.assertIn("context_length: 4096", r.stdout)
        self.assertIn("block_count (camadas): 12", r.stdout)
        self.assertIn("tokens (tokenizer.ggml.tokens): 5", r.stdout)
        self.assertIn("quantidade: 2", r.stdout)
        self.assertIn("Q4_0 x1", r.stdout)
        self.assertIn("F32 x1", r.stdout)

    def test_cli_json(self):
        r = run_inspector(self.gguf, "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertEqual(data["architecture"], "llama")
        self.assertEqual(data["context_length"], 4096)
        self.assertEqual(data["tokenizer_token_count"], 5)
        self.assertEqual(data["tensor_count"], 2)
        self.assertEqual(data["total_parameters"], 12288)
        self.assertEqual(
            data["metadata"]["tokenizer.ggml.tokens"],
            ["<unk>", "<s>", "</s>", "olá", "mundo"],
        )

    def test_cli_metadata_flag(self):
        r = run_inspector(self.gguf, "--metadata")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("general.architecture = 'llama'", r.stdout)
        self.assertIn("llama.context_length = 4096", r.stdout)

    def test_missing_file(self):
        r = run_inspector(Path(self.tmp.name) / "nao-existe.gguf")
        self.assertEqual(r.returncode, 2)
        self.assertIn("não encontrado", r.stderr)

    def test_invalid_magic(self):
        bad = Path(self.tmp.name) / "ruim.gguf"
        bad.write_bytes(b"NOPE" + b"\x00" * 100)
        with self.assertRaises(GGUFError):
            parse_gguf(str(bad))
        r = run_inspector(bad)
        self.assertEqual(r.returncode, 2)
        self.assertIn("magic inválido", r.stderr)

    def test_truncated_file(self):
        short = Path(self.tmp.name) / "curto.gguf"
        short.write_bytes(b"GGUF" + b"\x03\x00\x00\x00")  # só magic + versão
        with self.assertRaises(GGUFError):
            parse_gguf(str(short))

    def test_unsupported_version(self):
        bad = Path(self.tmp.name) / "v99.gguf"
        bad.write_bytes(b"GGUF" + (99).to_bytes(4, "little") + b"\x00" * 32)
        with self.assertRaises(GGUFError):
            parse_gguf(str(bad))


@unittest.skipUnless(
    (HERE / "samples" / "stories260K.gguf").is_file(),
    "samples/stories260K.gguf não baixado (ver README, seção 'Arquivo real')",
)
class TestRealGGUF(unittest.TestCase):
    """Teste com um GGUF real bem pequeno (TinyLlama stories260K, ~1,1 MB).

    Valores verificados em 2026-12-09 contra o arquivo baixado de
    https://huggingface.co/ggml-org/models (tinyllamas/stories260K.gguf).
    """

    def test_stories260k(self):
        info = parse_gguf(str(HERE / "samples" / "stories260K.gguf"))
        self.assertEqual(info["gguf_version"], 3)
        self.assertEqual(info["architecture"], "llama")
        self.assertEqual(info["context_length"], 2048)
        self.assertEqual(info["embedding_length"], 64)
        self.assertEqual(info["block_count"], 5)
        self.assertEqual(info["tokenizer_token_count"], 512)
        self.assertEqual(info["tensor_count"], 48)
        self.assertEqual(info["total_parameters"], 292800)
        # Modelo antigo: general.file_type não existe no metadata.
        self.assertIsNone(info["file_type_name"])
        r = run_inspector(HERE / "samples" / "stories260K.gguf", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertEqual(data["architecture"], "llama")


if __name__ == "__main__":
    unittest.main()
