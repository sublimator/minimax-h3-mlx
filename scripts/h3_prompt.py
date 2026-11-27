"""H3's prompt dialect from the command line: a skeleton to fill in, and a check of the filled-in prompt.

Set H3MLX_GUIDES_DIR to the local MiniMax-H3 download containing the two prompt guides in docs/.

usage:
    uv run python scripts/h3_prompt.py skeleton ref2va --frames 158 --ref picture:subject=her.png \\
        --ref audio:voice:S1=song.wav "she sings the last chorus in the rain" > prompt.txt
    # fill every {{...}} in prompt.txt (you, or an agent that knows the film), delete the #! lines, then:
    uv run python scripts/h3_prompt.py check ref2va --frames 158 --ref picture:subject --ref audio:voice:S1 prompt.txt
    uv run python scripts/h3_prompt.py check fl2va --frames 124 --lines lyrics.txt prompt.txt   # <d> lines verbatim

Tasks: t2va, i2va, fl2va, l2va (MiniMax's base guide) and ref2va (its full-reference guide). `--frames` (at 24 fps) or
`--seconds` gives the duration the instruction lines and shot times are checked against. A reference is
`kind:role[:S1][=path]`: picture (subject, first-frame, keyframe, last-frame, storyboard), video (subject,
edit-source, continuation, structure), audio (voice:Sx, reuse, reuse-part, music-style, sound), in the order the run
passes them. A video passed with its sound adds the sound's audio role (`video:edit-source:reuse-part`,
`video:subject:voice:S1`): the run numbers that track as the next <Audio N>. `check` exits 1 on any error; warnings
are printed but pass. See h3mlx/context_ir.py.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from h3mlx import context_ir as ir  # noqa: E402


def positive(kind):
    def parse(s):
        x = kind(s)
        if not (math.isfinite(x) and x > 0):
            raise argparse.ArgumentTypeError(f"must be positive, not {s}")
        return x
    parse.__name__ = kind.__name__  # argparse names it in "invalid int value"
    return parse


def duration(a) -> float:
    if a.seconds is not None and a.frames is not None:
        raise ValueError("give --frames or --seconds, not both")
    if a.seconds is not None:
        return float(a.seconds)
    if a.frames is not None:
        return a.frames / 24.0
    raise SystemExit("give --frames or --seconds")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("skeleton", "check"):
        p = sub.add_parser(name)
        p.add_argument("task", choices=ir.TASKS)
        p.add_argument("--guides-dir", type=Path, help="MiniMax-H3 model directory (default: H3MLX_GUIDES_DIR)")
        p.add_argument("--frames", type=positive(int))
        p.add_argument("--seconds", type=positive(float))
        p.add_argument("--ref", action="append", default=[], help="kind:role[:S1][=path], in run order (ref2va); a "
                       "video with its sound: video:role:sound-role[:S1]")
        p.add_argument("--last-shot", type=positive(int),
                       help="the final shot's number, for the FL2VA / L2VA instruction line")
    sub.choices["skeleton"].add_argument("request", help="the basic request, in plain words")
    sub.choices["check"].add_argument("prompt", type=Path)
    sub.choices["check"].add_argument("--lines", type=Path, help="lines that must appear verbatim inside <d>")
    a = ap.parse_args(argv)
    try:
        refs = [ir.Ref.parse(s) for s in a.ref]
        dur = duration(a)
        guides = ir.PromptGuides.load(a.guides_dir)
        if a.cmd == "skeleton":
            sys.stdout.write(ir.skeleton(a.task, a.request, dur, refs, a.last_shot or 1, guides=guides))
            return 0
    except ValueError as e:
        ap.error(str(e))
    verbatim = [x for x in a.lines.read_text().splitlines() if x.strip()] if a.lines else None
    rep = ir.check(a.prompt.read_text(), a.task, dur, refs if a.ref else None, a.last_shot, verbatim, guides=guides)
    for e in rep.errors:
        print("error:", e)
    for w in rep.warnings:
        print("warning:", w)
    print("ok" if rep.ok else f"{len(rep.errors)} error(s)", f"({len(rep.warnings)} warning(s))")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
