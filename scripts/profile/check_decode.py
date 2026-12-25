# SPDX-License-Identifier: Apache-2.0

import argparse
import re
from pathlib import Path


def compare(path: Path) -> None:
    """Check paired llm bench runs captured in a single serial log."""
    runs = {"q8": {}, "spec": {}}
    mode = None
    prompt = generated = None
    for line in path.read_text(errors="replace").splitlines():
        if match := re.search(r"decode=(\w+), context cleared", line):
            if prompt is not None:
                raise ValueError("Mode changed before the previous benchmark ended")
            mode = match[1]
            prompt = generated = None
        if mode not in runs:
            continue
        if line.startswith("PROMPT_TOKENS:"):
            if prompt is not None:
                raise ValueError("Missing result for the previous prompt")
            prompt = tuple(map(int, line.split()[1:]))
            generated = None
        if line.startswith("GEN_TOKENS:"):
            generated = tuple(map(int, line.split()[1:]))
        if not line.startswith("[stats]") or prompt is None:
            continue
        timing = re.search(
            r"prompt=(\d+) tok .*decode=(\d+) tok \((\d+) steps, ([\d.]+) ms,", line
        )
        if (not generated or not timing or len(prompt) != int(timing[1])
                or len(generated) != int(timing[2])):
            raise ValueError(f"Incomplete capture: {line}")
        steps, ms = int(timing[3]), float(timing[4])
        if not 0 < ms or steps not in (len(generated), len(generated) - 1):
            raise ValueError(f"Invalid timing: {line}")
        if prompt in runs[mode]:
            raise ValueError("Use a log with one run per mode and prompt")
        runs[mode][prompt] = (generated, steps, ms)
        prompt = generated = None

    if prompt is not None or not runs["spec"] or runs["q8"].keys() != runs["spec"].keys():
        raise ValueError("Expected matching Q8 and speculative prompts")
    print("case  input  output  Q8 tok/s  spec tok/s")
    for i, (tokens, (answer, steps, ms)) in enumerate(runs["spec"].items(), 1):
        reference, count, elapsed = runs["q8"][tokens]
        if answer != reference or count != steps:
            raise ValueError(f"Output mismatch in case {i}")
        print(f"{i:4} {len(tokens):6} {len(answer):7} "
              f"{1000 * count / elapsed:9.2f} {1000 * steps / ms:11.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=compare.__doc__)
    parser.add_argument("log", type=Path)
    compare(parser.parse_args().log)
