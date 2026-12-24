"""Adapt only extracted predecessor programs to Xianglu b076cdb214d3.

Never rewrite the e52cbdd Python/C++ oracle. Check that the port differs from
each retained program by exactly the syntax changes below before running it.
"""
from pathlib import Path
import argparse
import re


def adapt(source):
    lines = source.splitlines(keepends=True)
    for i, line in enumerate(lines):
        line = line.replace("【山雷颐卦】", "【九章】")
        for old, new in (("与", "位交"), ("或", "位并"), ("异", "位异")):
            line = line.replace(f"【水火既济卦】 {old} ", f"【水火既济卦】 {new} ")
        read = re.search(r'召 "(line|wire)" 【水风井卦】 汲水$', line)
        if read and lines[i + 1].strip().startswith(f'艮 {read[1]} == ""'):
            line = line.replace("汲水", '汲水 备 ""')
        # The scheduler copies this predicate before testing it a second time.
        line = line.replace('乾 "used_prefill" 0', '乾 "used_prefill" 非')
        line = line.replace('乾 "take_actual" 0', '乾 "take_actual" 非')
        line = line.replace("艮 take_actual == 1 {", "艮 take_actual == 是 {")
        lines[i] = line
        query = re.search(r'召 "(\w+)" 【(?:风雷益卦|巽为风卦)】 (?:含|有实) ', line)
        if query:
            test = re.compile(r"((?:艮|讼) " + query[1] + r" == )([01])\b")
            for j in (i + 1, i + 2):
                if test.search(lines[j]):
                    lines[j] = test.sub(lambda m: m[1] + ("是" if m[2] == "1" else "非"), lines[j])
                    break
            else:
                raise ValueError(f"Unrecognized legacy predicate at line {i + 1}")
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    fixture = args.fixture.resolve()
    if fixture == root or root in fixture.parents:
        parser.error("use a temporary extraction outside the project")
    for name in args.names:
        path = (fixture / name).resolve()
        if not path.is_relative_to(fixture) or path.suffix != ".dao":
            parser.error("expected relative fixture .dao paths")
        upgraded = adapt(path.read_bytes().decode()).encode()
        if upgraded != (root / name).read_bytes():
            raise ValueError(f"Unexpected change in retained Dao code: {name}")
        path.write_bytes(upgraded)


if __name__ == "__main__":
    main()
