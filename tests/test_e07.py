import unittest
from unittest.mock import patch
from types import SimpleNamespace
from ruasr.config import DecoderConfig, from_dict, to_dict
from ruasr.cli import main as cli
from ruasr.runtime.model import ASRModel
from e07.lexicon import convert, reduce_vowels


class IntegrationTests(unittest.TestCase):
    def test_roundtrip(self):
        old = DecoderConfig()
        self.assertNotIn("lookahead", to_dict(old))
        for mode in ("legacy", "e06"):
            cfg = old.preset(mode)
            self.assertEqual(cfg, from_dict(DecoderConfig, to_dict(cfg)))
        self.assertEqual(old.max_active, 768)
        with self.assertRaises(ValueError):
            old.preset("typo")

    def test_cli(self):
        for command, args in [("recognize", ["sample.wav"]), ("live", []),
                              ("evaluate", ["--data","dev"])]:
            with patch.object(cli, "cmd_"+command) as cmd, patch.object(ASRModel,"load") as load:
                load.return_value.decoder_cfg = DecoderConfig()
                cli.main([command, "--model","model","--decoder","e06","--no-recombine-first",
                          "--word-penalty","-5","--lexicon","other.txt",*args])
                _, cfg = cli._load(cmd.call_args.args[0])
                load.assert_called_with("model",lexicon_path="other.txt")
                self.assertEqual((cfg.max_active,cfg.lm_scale,cfg.word_penalty),(192,10,-5))
                self.assertTrue(cfg.lookahead)
                self.assertFalse(cfg.recombine_first)

    def test_runtime(self):
        m = SimpleNamespace(decoder_cfg=DecoderConfig())
        with patch("ruasr.runtime.model.StreamingRecognizer") as rec:
            ASRModel.recognizer(m,mode="e06")
            rec.assert_called_once_with(m,m.decoder_cfg.preset("e06"))

    def test_phones(self):
        self.assertEqual(convert("ɲː"),["nj"])
        self.assertEqual(convert("t̪s̪"),["ts"])
        with self.assertRaises(ValueError):
            convert("spn")
        milk = tuple("moloko")
        self.assertEqual(reduce_vowels("молоко",milk,5),tuple("malako"))
        self.assertEqual(reduce_vowels("молоко",milk,-1),milk)
