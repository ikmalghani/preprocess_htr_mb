import torch

from htrmb_ft.charset import Charset
from htrmb_ft.metrics import cer_wer, per_sample, summarise


def test_cer_wer_known_values():
    cer, wer = cer_wer(["kitten", "abc"], ["sitting", "abc"])
    assert abs(cer - 100 * 3 / 9) < 1e-9          # kitten -> sitting = 3 edits over 6 + 3 chars
    assert abs(wer - 50.0) < 1e-9                 # one of two single-word references is wrong
    s = summarise(per_sample(["a b c", ""], ["a x c", ""]))
    assert s["n"] == 2 and abs(s["WER"] - 100 / 3) < 1e-9


def test_charset_roundtrip(tmp_path):
    cs = Charset.from_labels(["Napa", "Seclo 20"])
    assert cs.nb_cls == len(cs) + 1 and cs.stoi[" "] >= 1
    cs.save(tmp_path / "c.json")
    assert Charset.load(tmp_path / "c.json").chars == cs.chars
    flat, lengths = cs.encode_batch(["Napa", "20"])
    assert lengths.tolist() == [4, 2] and int(flat.min()) >= 1
    # greedy CTC decode: repeats collapse, blank (0) separates genuine double letters
    a, p = cs.stoi["a"], cs.stoi["p"]
    assert cs.decode_greedy(torch.tensor([[0, a, a, 0, a, p, p, 0]])) == ["aap"]
    assert cs.unknown("Napa$") == ["$"]
