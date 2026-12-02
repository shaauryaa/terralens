"""Tests for the independent output checks in scripts/check_delivery.py."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_delivery", ROOT / "scripts" / "check_delivery.py")
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)


def test_raw_ids_keep_exact_strings(tmp_path):
    p = tmp_path / "input.csv"
    p.write_bytes(b"\xef\xbb\xbfId,text,notes\n00042,a,x\n 58,b,y\n3e5,c,z\n12345678901234567890123,d,w\n")
    assert cd.raw_ids(p) == ["00042", " 58", "3e5", "12345678901234567890123"]


def test_check_output_bytes_pass_with_duplicates():
    ids = ["00042", " 58", "00042", "-9"]
    data = b"Id,label\n00042,Favour\n 58,None\n00042,Against\n-9,None\n"
    c = cd.check_output_bytes(data, ids)
    assert cd.passed(c)
    assert c["ids_preserved_pct"] == 100.0 and c["first_id_difference_row"] is None
    assert c["label_counts"] == {"Favour": 1, "Against": 1, "None": 2}


def test_check_output_bytes_detects_problems():
    ids = ["00042", " 58", "3e5"]
    changed = cd.check_output_bytes(b"Id,label\n42,Favour\n 58,None\n3e5,None\n", ids)
    assert not cd.passed(changed) and changed["first_id_difference_row"] == 1
    assert round(changed["ids_preserved_pct"], 2) == 66.67
    short = cd.check_output_bytes(b"Id,label\n00042,Favour\n 58,None\n", ids)
    assert not cd.passed(short) and short["first_id_difference_row"] == 3
    bom = cd.check_output_bytes(b"\xef\xbb\xbfId,label\n00042,Favour\n 58,None\n3e5,None\n", ids)
    assert not bom["no_bom"] and not bom["header_ok"]
    bad = cd.check_output_bytes(b"Id,label\n00042,favour\n 58,None\n3e5,None\n", ids)
    assert not bad["labels_valid"]
