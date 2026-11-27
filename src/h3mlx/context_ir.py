"""H3's prompt dialect ("Context-IR"): a skeleton to fill in, and a checker for the filled-in text. No model inside.

MiniMax's hosted H3-Context-IR is a model that rewrites a plain request and its references into the structured prompt
H3 was trained on, the Context Intermediate Representation. MiniMax publishes two guides for building prompts locally:
`docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md` (T2VA, I2VA, FL2VA, L2VA) and
`docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` (full-reference mode, our ref2va), at
https://huggingface.co/MiniMaxAI/MiniMax-H3 (read at revision 12253298).

This module splits that job the way a film workflow wants it. The format is deterministic, so code produces it:
`skeleton` lays out the exact instruction line, the sections in order and the reference labels (numbered the way the
pipeline presents the references), derives the summary's task prefix and suggested retention markers from each
reference's role, and lists the rules that matter for the task. The content needs someone who knows the film (the
story, the shot before and after, the song), so a person or any agent with that context writes it into the skeleton.
`check` then holds the result to the format: it reports errors (the text is outside the dialect) and warnings (inside
it, but against the guides' advice). The rules here are our reading of the guides, not MiniMax's text.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from dataclasses import dataclass, field

GUIDE_REV = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
GUIDE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/" + GUIDE_REV + "/docs/VIDEO_PROMPT_WRITING_GUIDE_{}_en.md"
TASKS = ("t2va", "i2va", "fl2va", "l2va", "ref2va")
BASE_SECTIONS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
REF_SECTIONS = ("subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape",
                "non_diegetic_music")
SUMMARY_TYPES = ("video editing", "video continuation", "keyframe completion", "reference generation",
                 "audio reference", "audio reuse")  # the order skeletons write them in
VISIBLE_MARKERS = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference")
AUDIO_MARKERS = ("fully_copy", "partially_copy", "reference", "weak_reference")
ROLES = {
    "picture": ("subject", "first-frame", "keyframe", "last-frame", "storyboard"),
    "video": ("subject", "edit-source", "continuation", "structure"),
    "audio": ("voice", "reuse", "reuse-part", "music-style", "sound"),
}
LABEL = re.compile(r"<(Subject|Picture|Video|Audio) (\d+)>")
SHOT = re.compile(r"\[Shot (\d+)\](?: At (\d\d):(\d\d)\.(\d{3}),)?")
# what a shot header follows: the start of the text or a line, a sentence's end (. ! ? and closing quotes) or a </d>
HEADER_AFTER = re.compile(r"(?:\A|\n|[.!?][\"'”’)]*|</d>)[ \t]*\Z")
# '<Label> (...): marker - ...'; the parenthesis may hold colons (a time, a list)
RETENTION = re.compile(r"<(Subject|Picture|Video|Audio) (\d+)>(?:[^:(]|\([^)]*\))*:\s*([a-z_]+)\s*(\S?)")
SPEAKER = re.compile(r"\((S\d+(?:,\s*S\d+)*)\)")
DIALOGUE = re.compile(r"<d>(.*?)</d>", re.S)
PLACEHOLDER = re.compile(r"\{\{.*?\}\}", re.S)
MARKERS = re.compile(r"<(?:scenetrans|cutoff)>")  # the guide's continuity markers: never part of what is said


@dataclass(frozen=True)
class PromptGuides:
    """Verbatim prompt lines from the local MiniMax model distribution."""

    base_templates: dict[str, str]
    edit_prefix: str
    edit_source: str

    @classmethod
    def load(cls, directory: Path | str | None = None) -> PromptGuides:
        root = directory or os.environ.get("H3MLX_GUIDES_DIR")
        if not root:
            raise ValueError("set H3MLX_GUIDES_DIR or pass --guides-dir with the MiniMax-H3 download directory")
        docs = Path(root).expanduser() / "docs"

        def read(kind):
            path = docs / f"VIDEO_PROMPT_WRITING_GUIDE_{kind}_en.md"
            try:
                return path.read_text(encoding="utf-8")
            except OSError as exc:
                raise ValueError(f"cannot read prompt guide {path}: {exc.strerror}") from exc

        base = read("base")
        ref = read("ref")
        fence = r"^```text[ \t]*\n([^\n]+)\n```[ \t]*$"
        templates = {}
        for task in ("i2va", "fl2va", "l2va"):
            match = re.search(rf"^\*\*{task.upper()}\*\*[^\n]*\n\s*{fence}", base, re.M)
            if not match:
                raise ValueError(f"missing {task.upper()} instruction template in the base prompt guide under {docs}")
            line = match[1]
            if task != "i2va" and not ("Shot N" in line and "S.SS" in line):
                raise ValueError(f"missing shot or duration placeholder in the {task.upper()} template under {docs}")
            templates[task] = line

        def reference_line(heading):
            section = re.search(rf"^#{{2,3}} [\d.]+ {re.escape(heading)}[ \t]*\n(.*?)(?=^#{{2,3}} |\Z)",
                                ref, re.M | re.S)
            lines = re.findall(fence, section[1], re.M) if section else []
            if len(lines) != 1:
                raise ValueError(f"expected one single-line text block in reference guide section {heading} under {docs}")
            return lines[0]

        return cls(templates, reference_line("`summary`"), reference_line("`<Video N>`"))


def instruction_line(task: str, duration: float, last_shot: int = 1, *, guides: PromptGuides | None = None) -> str | None:
    if task not in ("i2va", "fl2va", "l2va"):
        return None
    template = (guides or PromptGuides.load()).base_templates[task]
    return template.replace("Shot N", f"Shot {last_shot}").replace("S.SS", f"{duration:.2f}")


def i2va_line() -> str:
    return PromptGuides.load().base_templates["i2va"]


def fl2va_line(duration: float, last_shot: int = 1) -> str:
    return instruction_line("fl2va", duration, last_shot)


def l2va_line(duration: float, last_shot: int = 1) -> str:
    return instruction_line("l2va", duration, last_shot)


@dataclass(frozen=True)
class Ref:
    """A reference as the run passes it: kind (picture / video / audio), its role, and for a voice the speaker ID. A
    video passed with its sound has `sound`, the audio role of that track (the ref guide's "enabled synchronized audio
    track"); the pipeline numbers it as an <Audio N>. A video passed without sound has none, whatever its file holds."""

    kind: str
    role: str
    speaker: str | None = None
    path: str | None = None
    sound: str | None = None

    @property
    def has_audio(self) -> bool:
        return self.kind == "audio" or self.sound is not None

    @classmethod
    def parse(cls, spec: str) -> "Ref":
        """`kind:role[:S1][=path]`, e.g. `picture:subject=her.png`, `audio:voice:S1`, `audio:reuse=song.wav`; a video
        with its sound adds the sound's audio role: `video:edit-source:reuse-part`, `video:subject:voice:S1`."""
        spec, _, path = spec.partition("=")
        parts = spec.split(":")
        kind, role = parts[0], parts[1] if len(parts) > 1 else None
        if kind not in ROLES:
            raise ValueError(f"reference kind must be one of {', '.join(ROLES)}, not {kind!r}")
        role = role or ("voice" if kind == "audio" else "subject")
        if role not in ROLES[kind]:
            raise ValueError(f"a {kind} reference's role must be one of {', '.join(ROLES[kind])}, not {role!r}")
        sound = parts.pop(2) if kind == "video" and len(parts) > 2 else None
        if sound is not None and sound not in ROLES["audio"]:
            raise ValueError(f"a video's sound role must be one of {', '.join(ROLES['audio'])}, not {sound!r}")
        voice = (sound or role) == "voice"
        if len(parts) > (3 if voice else 2):
            raise ValueError(f"unexpected fields in {spec!r}: kind:role[:sound-role][:S1] only")
        speaker = parts[2] if len(parts) > 2 else None
        if voice and not (speaker and re.fullmatch(r"S[1-9]\d*", speaker)):
            raise ValueError("a voice reference names its speaker (S1, S2, ...): audio:voice:S1, video:subject:voice:S1")
        return cls(kind, role, speaker, path or None, sound)


def summary_types(refs: list[Ref]) -> list[str]:
    """The summary's task types, from what each reference does (the ref guide's table)."""
    found = set()
    for r, *_ in _labels(refs):
        if r.kind == "picture":
            found.add("keyframe completion" if r.role in ("first-frame", "keyframe", "last-frame")
                      else "reference generation")
        elif r.kind == "video":
            found.add({"edit-source": "video editing", "continuation": "video continuation"}.get(
                r.role, "reference generation"))
        else:
            found.add("audio reuse" if r.role in ("reuse", "reuse-part") else "audio reference")
    return [t for t in SUMMARY_TYPES if t in found]


def _labels(refs: list[Ref]) -> list[tuple[Ref, str, str | None, str | None]]:
    """Each label the run presents: (reference, asset label numbered per kind in the order given, the subject it
    defines, the video a sound track comes from). A video with sound adds its track, as an audio Ref with the sound's
    role, as the next <Audio N> (presentation.build_presentation numbers a video's audio among the audio)."""
    counts = {"picture": 0, "video": 0, "audio": 0}
    subject = 0
    out = []
    for r in refs:
        counts[r.kind] += 1
        asset = f"<{r.kind.capitalize()} {counts[r.kind]}>"
        subj = None
        if r.role == "subject":
            subject += 1
            subj = f"<Subject {subject}>"
        out.append((r, asset, subj, None))
        if r.kind == "video" and r.sound:
            counts["audio"] += 1
            out.append((Ref("audio", r.sound, r.speaker, r.path), f"<Audio {counts['audio']}>", None, asset))
    return out


def edit_source_problem(refs: list[Ref]) -> str | None:
    """An edit uses the first numbered video as its source."""
    for r, asset, _, _ in _labels(refs):
        if r.role == "edit-source" and asset != "<Video 1>":
            return f"the edit source is {asset}; the guide's edit prefix names <Video 1>, so list it first"
    return None


def ref2va_skeleton(refs: list[Ref], duration: float, *, guides: PromptGuides | None = None) -> str:
    guides = guides or PromptGuides.load()
    problem = edit_source_problem(refs)
    if problem:
        raise ValueError(problem)
    defs, retention = [], []
    for r, asset, subj, src in _labels(refs):
        if r.kind == "picture":
            if subj:
                defs.append(f"{subj} is {{{{who or what}}}} in {asset}, {{{{the features to keep}}}}.")
                retention.append(f"{subj} (appears in [Shot 1]): fully_preserved - {{{{what is kept}}}}.")
            elif r.role == "storyboard":
                defs.append(f"{asset} is a storyboard reference for [Shot 1], defining {{{{viewpoint, placement, order}}}}.")
                retention.append(f"{asset} (storyboard for [Shot 1]): fully_preserved - {{{{what it fixes}}}}.")
            else:
                frame = {"first-frame": "the first frame", "keyframe": "a keyframe", "last-frame": "the last frame"}[r.role]
                defs.append(f"{asset} is {frame} of [Shot 1], showing {{{{what the frame shows}}}}.")
                retention.append(f"{asset} ([Shot 1] {frame.split(' ', 1)[1]}): fully_preserved - {{{{what is kept}}}}.")
        elif r.kind == "video":
            if subj:
                defs.append(f"{subj} is {{{{who or what}}}} in {asset}, {{{{the features to keep}}}}.")
                retention.append(f"{subj} (appears in [Shot 1]): fully_preserved - {{{{what is kept}}}}.")
            else:
                definition = {"edit-source": guides.edit_source,
                              "continuation": f"{asset} is the source video the target video continues.",
                              "structure": f"{asset} is the reference for {{{{camera movement, cuts or pacing}}}}."}
                defs.append(definition[r.role])
                retention.append(f"{asset} ({{{{its role}}}}): "
                                 + ("fully_preserved" if r.role != "structure" else "weak_reference")
                                 + " - {{what is kept}}.")
        else:
            role = {"voice": f"the voice-timbre reference for {{{{the speaker}}}} ({r.speaker})",
                    "reuse": "{{what it is}}, used unchanged for the entire soundtrack",
                    "reuse-part": "{{what it is}}, partly reused in the target video",
                    "music-style": "the music-style reference for the score",
                    "sound": "the sound-texture reference for {{what}}"}[r.role]
            if src:
                role = f"audio supplied by {src}, " + role.replace("{{what it is}}, ", "")
            marker = {"reuse": "fully_copy", "reuse-part": "partially_copy"}.get(r.role, "reference")
            defs.append(f"{asset} is {role}.")
            retention.append(f"{asset}: {marker} - {{{{how the target uses it}}}}.")
    types = " + ".join(summary_types(refs)) or "reference generation"
    edit = guides.edit_prefix + " " if "video editing" in types else ""
    return "\n\n".join([
        "subject_definitions:\n" + "\n".join(defs),
        f"summary:\n[{types}] {edit}{{{{one short paragraph: the target video and what each reference does}}}}",
        "retention_analysis:\n" + "\n".join(retention),
        "detailed_description:\nThe target video is in {{style: one or two sentences}}.\n"
        "[Shot 1] {{composition, subjects with their labels, environment and light, action, camera, sound}}",
        "overall_soundscape:\n{{1-4 sentences: ambience, physical sounds, non-verbal human sounds}}",
        "non_diegetic_music:\n{{1-3 sentences: instruments, tempo, dynamics; or N/A}}",
    ])


def base_skeleton(task: str, duration: float, last_shot: int = 1, *, guides: PromptGuides | None = None) -> str:
    line = instruction_line(task, duration, last_shot, guides=guides)
    body = "\n\n".join([
        "integrated_multimodal_description: [Shot 1] {{style}}, {{composition}}, {{subjects, scene, action, camera, "
        "speech and diegetic sound along the timeline}}",
        "overall_soundscape: {{1-4 sentences: ambience, physical sounds, non-verbal human sounds}}",
        "non_diegetic_music: {{1-3 sentences: instruments, tempo, dynamics; or N/A}}",
    ])
    return f"{line}\n\n{body}" if line else body


def guidance(task: str, duration: float, refs: list[Ref]) -> list[str]:
    """The rules that matter for this task, in short (our reading of MiniMax's guides; links to the guides)."""
    shared = [
        f"Duration {duration:.2f} s. [Shot 1] has no timestamp; later shots start '[Shot N] At MM:SS.mmm, the camera "
        "cuts to ...', numbered in order, times increasing and inside the duration. Prefer camera motion to a cut "
        "when only distance or angle changes.",
        "Camera motion in plain English inside the shot: type (push in / pull out / pan / truck / tilt / pedestal / "
        "arc shot / tracking / static / POV / roll / zoom), with 'with small|large amplitude' and 'at slow|fast "
        "speed' only when they matter.",
        "Speakers and singers get stable IDs (S1), (S2) in order of first voice; (S1,S2) together. Lines go in "
        "<d>[Language] exact words</d>, the user's words verbatim. Voiceover: 'says in an off-screen voiceover:' "
        "then state the lips stay closed. Visible text in double quotes, verbatim.",
        "overall_soundscape: 1-4 sentences, no dialogue or singing (those are in the description). "
        "non_diegetic_music: 1-3 sentences on instruments, tempo, dynamics; N/A if none; music the characters hear "
        "belongs in the description.",
        "Everything described must be visible or audible. Write it all in English except <d> content and visible text.",
    ]
    if task == "ref2va":
        lines = [
            "Full-reference mode (" + GUIDE_URL.format("ref") + ").",
            "Six sections in order: subject_definitions, summary, retention_analysis, detailed_description, "
            "overall_soundscape, non_diegetic_music. A label keeps its meaning in all of them.",
            "<Subject N> is visible content to reuse (a person, place, prop, style, action); <Picture N> only when the "
            "image itself is a frame or storyboard; <Video N> only for whole-video relations (edit, continuation, "
            "structure); <Audio N> for audio copied or referenced. A video's sound is an <Audio N> only when the run "
            "passes it (--ref video:role:sound-role), numbered among the audio in run order.",
            "summary starts with the bracketed task types (derived here from the reference roles) and introduces no "
            "new labels.",
            "retention_analysis: one line per label; visible markers " + "/".join(VISIBLE_MARKERS) + "; audio "
            "markers " + "/".join(AUDIO_MARKERS) + "; no (Sx) here. Don't count new actions or places as losses.",
            "detailed_description: style in one or two sentences before [Shot 1]; about 350-500 words for "
            "generation (editing scales with the source). Cite labels where they first appear and where they act: "
            "'the shot begins from <Picture 1>'. A referenced subject who speaks is '<Subject N> (S1)'.",
            "Words reused from reference audio stay exact ([unclear] where unintelligible); when only timbre or "
            "delivery is referenced, don't carry the reference's words over.",
        ]
        order = ", ".join(f"{asset} = " + (f"the sound of {src}, as " if src else "")
                          + f"{r.kind}:{r.role}{':' + r.speaker if r.speaker and r.kind == 'audio' else ''}"
                          + (f" ({r.path})" if r.path and not src else "") for r, asset, _, src in _labels(refs))
        if order:
            lines.append("Labels in the order the run presents them: " + order + ". With scripts/run_ref2va.py, the "
                         "--image is <Picture 1> and each --ref-audio is the next <Audio N>.")
        return lines + shared
    lines = ["Base mode (" + GUIDE_URL.format("base") + ")."]
    lines += {
        "t2va": ["T2VA: no instruction line; build the whole timeline from the text."],
        "i2va": ["I2VA: the instruction line is fixed. Start from <Picture 1>'s style, subjects, composition and "
                 "scene, then the action: first-frame anchor, action onset, development, result."],
        "fl2va": ["FL2VA: describe the path from Picture 1 to Picture 2 (usually one shot), not two still frames: "
                  "first state, visible intermediate changes, narrowing differences, last state reached at the end."],
        "l2va": ["L2VA: <Picture 1> is the last frame of the final shot; infer a plausible earlier state and converge "
                 "on the picture by the end."],
    }[task]
    lines.append("Open [Shot 1] with the style and the initial composition (Live-action / cinematic / 2D-animated / "
                 "3D CG / claymation / watercolor / vintage film ...).")
    return lines + shared


def skeleton(task: str, request: str, duration: float, refs: list[Ref] | None = None, last_shot: int = 1, *,
             guides: PromptGuides | None = None) -> str:
    """The template for one prompt: `#!` guidance lines (the request and the rules), then the sections with `{{...}}`
    placeholders. The writer fills the placeholders and deletes the `#!` lines; `check` refuses either left over."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {', '.join(TASKS)}")
    refs = list(refs or [])
    if task != "ref2va" and refs:
        raise ValueError("references with roles are for ref2va; the keyframe tasks take their pictures from the run")
    if task == "ref2va" and not refs:
        raise ValueError("ref2va needs at least one reference (kind:role, in run order); with none, the task is t2va")
    head = [f"#! H3 prompt skeleton: {task}, {duration:.2f} s. Fill every {{{{...}}}}, then delete the #! lines.",
            f"#! The request: {request}"]
    head += ["#! - " + g for g in guidance(task, duration, refs)]
    guides = guides or PromptGuides.load()
    body = (ref2va_skeleton(refs, duration, guides=guides) if task == "ref2va" else
            base_skeleton(task, duration, last_shot, guides=guides))
    return "\n".join(head) + "\n\n" + body + "\n"


# --- checking -----------------------------------------------------------------------------------------------------


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def split_sections(text: str, names: tuple[str, ...]) -> tuple[str, dict[str, str], list[str]]:
    """(text before the first section, {section: body}, section names in the order they occur). Headers are found in
    the masked text (a quoted sign or a spoken line that reads like a header is not one); bodies come from `text`."""
    pattern = re.compile(r"^(" + "|".join(names) + r"):[ \t]*", re.M)
    hits = list(pattern.finditer(_mask_dialogue(text)))
    pre = text[:hits[0].start()] if hits else text
    bodies, order = {}, []
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        bodies.setdefault(m.group(1), text[m.end():end].strip())
        order.append(m.group(1))
    return pre, bodies, order


def _sentences(s: str) -> int:
    return len([x for x in re.split(r"(?<=[.!?])\s+", s.strip()) if x.strip()])


def _mask_dialogue(text: str) -> str:
    """`text` with what is literal blanked, its length (and so every position) kept: each <d> block's content (what is
    said) and each double-quoted span (on-screen text, which the base guide puts in double quotes, 4.5). Neither is
    structure: no cut, speaker ID or reference label is read from them."""
    text = re.sub(r"<d>.*?</d>", lambda m: "<d>" + " " * (len(m.group(0)) - 7) + "</d>", text, flags=re.S)
    return re.sub(r'"[^"]{0,400}"|“[^”]{0,400}”',  # a sign may run over lines; a stray quote does not mask the rest
                  lambda m: m.group(0)[0] + re.sub(r"[^\n]", " ", m.group(0)[1:-1]) + m.group(0)[-1], text)


def _last_speaker(text: str) -> str | None:
    """The last speaker ID named in `text` (structure only: pass masked text), or None."""
    ids = SPEAKER.findall(text)
    return ids[-1].replace(" ", "") if ids else None


def shot_headers(body: str) -> list[re.Match]:
    """The cuts in a description: each [Shot N] that carries its cut time, opens the text or a line, follows the end
    of a sentence or a </d>, or is the first one named. A [Shot N] inside a sentence ("the mug from [Shot 1]") refers
    back and is not a cut, and spoken words are not cuts."""
    text = _mask_dialogue(body)
    out, seen = [], 0
    for i, m in enumerate(SHOT.finditer(text)):
        n = int(m.group(1))
        # a shot not yet named cannot be referred back to: wherever it stands, it is a cut (and must be a well-formed
        # header, which _check_shots holds it to)
        if i == 0 or m.group(2) or n > seen or HEADER_AFTER.search(text, 0, m.start()):
            out.append(m)
        seen = max(seen, n)
    return out


def _check_shots(body: str, duration: float, rep: Report, where: str) -> None:
    shots = shot_headers(body)
    if not shots:
        rep.errors.append(f"{where}: no [Shot 1]")
        return
    last_t = 0.0
    for i, m in enumerate(shots, start=1):
        n = int(m.group(1))
        if n != i:
            rep.errors.append(f"{where}: shots out of order: [Shot {n}] where [Shot {i}] was expected")
        if i == 1:
            if m.group(2):
                rep.errors.append(f"{where}: [Shot 1] takes no timestamp")
            continue
        if not m.group(2):
            rep.errors.append(f"{where}: [Shot {n}] needs 'At MM:SS.mmm,' after it")
            continue
        if int(m.group(3)) >= 60:
            rep.errors.append(f"{where}: [Shot {n}] At {m.group(2)}:{m.group(3)}.{m.group(4)}: MM:SS.mmm seconds run "
                              "00-59")
            continue
        t = int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000
        if t <= last_t:
            rep.errors.append(f"{where}: [Shot {n}] at {t:.3f} s does not come after the previous cut ({last_t:.3f} s)")
        if duration and t >= duration:
            rep.errors.append(f"{where}: [Shot {n}] at {t:.3f} s is not inside the {duration:.2f} s video")
        last_t = t


def _check_dialogue(body: str, rep: Report, where: str, verbatim: list[str] | None) -> list[str]:
    if body.count("<d>") != body.count("</d>"):
        rep.errors.append(f"{where}: unbalanced <d> ... </d>")
    lines, spans = [], []  # each line's speech (markers removed), and its raw text and position
    for m in DIALOGUE.finditer(body):
        inner = m.group(1).strip()
        tag = re.match(r"\[([A-Za-z][A-Za-z \-]*)\]\s*(.*)", inner, re.S)
        if not tag:
            rep.errors.append(f"{where}: a <d> line lacks its [Language] tag: <d>{inner[:40]}")
            continue
        speech = " ".join(MARKERS.sub(" ", tag.group(2)).split())
        if not speech:
            rep.errors.append(f"{where}: <d>[{tag.group(1)}]</d> has nothing to say")
            continue
        lines.append(speech)
        spans.append((tag.group(2).strip(), m.start(), m.end()))
    if verbatim:
        cuts = [h.start() for h in shot_headers(body)]
        # line i runs on into line i + 1 (the guide's dialogue across a cut): <scenetrans> ends the first part and
        # starts the second (inside each <d>, or between them), and a cut lies between them
        masked = _mask_dialogue(body)
        link, prev_end = [], 0
        for (a, a_start, a_end), (b, b_start, _) in zip(spans, spans[1:]):
            between = [c for c in cuts if a_end <= c < b_start]
            if not between:
                link.append(False)
            else:
                # one marker on each side of the cut: ending the first part (inside it, or before the cut) and
                # starting the second (inside it, or after the cut); one marker cannot serve both
                ends = a.endswith("<scenetrans>") or "<scenetrans>" in masked[a_end:between[0]]  # not a quoted one
                starts = b.startswith("<scenetrans>") or "<scenetrans>" in masked[between[-1]:b_start]
                said_by = [_last_speaker(masked[prev_end:a_start]), _last_speaker(masked[a_end:b_start])]
                link.append(ends and starts and not (None not in said_by and said_by[0] != said_by[1]))
            prev_end = a_end
        said = set(lines)
        for i in range(len(lines)):
            j = i
            while j < len(link) and link[j]:
                j += 1
                said.add(" ".join(lines[i:j + 1]))
        for want in verbatim:
            if " ".join(want.split()) not in said:
                rep.errors.append(f"{where}: the line {want.strip()!r} is not a whole <d> line (or its parts joined "
                                  "by <scenetrans> across a cut) verbatim")
    for m in re.finditer(r"off-screen voiceover", body):
        tail = body[m.end():m.end() + 400]
        if not re.search(r"lips (remain|stay) (completely )?closed", tail):
            rep.warnings.append(f"{where}: a voiceover without saying the speaker's lips remain closed")
    return lines


def _speaker_ids(text: str) -> list[str]:
    """Every speaker ID in order of first appearance, from (S1) and from a group's (S1,S2); not from spoken words."""
    seen: list[str] = []
    for m in SPEAKER.finditer(_mask_dialogue(text)):
        for sid in re.split(r",\s*", m.group(1)):
            if sid not in seen:
                seen.append(sid)
    return seen


def _check_speakers(body: str, rep: Report, where: str) -> list[str]:
    seen = _speaker_ids(body)
    for i, sid in enumerate(seen, start=1):
        if sid != f"S{i}":
            rep.errors.append(f"{where}: speaker IDs are assigned in order of first voice; {sid} appears where S{i} "
                              f"was expected")
            break
    return seen


def check(text: str, task: str, duration: float, refs: list[Ref] | None = None, last_shot: int | None = None,
          verbatim: list[str] | None = None, *, guides: PromptGuides | None = None) -> Report:
    """Hold a filled-in prompt to H3's format. Errors: outside the dialect; warnings: against the guides' advice."""
    rep = Report()
    if task not in TASKS:
        raise ValueError(f"task must be one of {', '.join(TASKS)}")
    guides = guides or PromptGuides.load()
    for k, n in sorted({(m.group(1), int(m.group(2))) for m in LABEL.finditer(_mask_dialogue(text))}):
        if n < 1:
            rep.errors.append(f"<{k} {n}>: labels count from 1")
    if refs is not None and edit_source_problem(refs):
        rep.errors.append(edit_source_problem(refs))
    if PLACEHOLDER.search(text):
        rep.errors.append("unfilled {{...}} placeholders remain")
    if re.search(r"^#!", text, re.M):
        rep.errors.append("the skeleton's #! guidance lines remain")
    names = REF_SECTIONS if task == "ref2va" else BASE_SECTIONS
    pre, bodies, order = split_sections(text, names)
    if [n for n in order] != [n for n in names if n in bodies] or len(order) != len(set(order)):
        rep.errors.append(f"sections out of order or repeated: {order}")
    for n in names:
        if n not in bodies:
            rep.errors.append(f"missing section {n}")
        elif not bodies[n].strip():
            rep.errors.append(f"empty section {n}")
    main = "detailed_description" if task == "ref2va" else "integrated_multimodal_description"
    desc = bodies.get(main, "")

    if task == "ref2va":
        if pre.strip():
            rep.errors.append("text before subject_definitions")
        _check_ref2va(bodies, refs, rep, guides)
    else:
        lead = pre.strip()
        if task == "t2va":
            if lead:
                rep.errors.append("T2VA takes no instruction line before integrated_multimodal_description")
        else:
            shots = [int(m.group(1)) for m in shot_headers(desc)]
            n_last = last_shot or (shots[-1] if shots else 1)
            want = instruction_line(task, duration, n_last, guides=guides)
            first = text.lstrip("\n").split("\n", 1)[0].strip()
            if first != want:
                rep.errors.append(f"the first line must be exactly: {want}")
            elif not re.match(r"^[^\n]*\n\n" + re.escape(names[0]), text.lstrip("\n")):
                rep.errors.append("one blank line, then integrated_multimodal_description, after the instruction line")
        if LABEL.search(desc) and task == "t2va":
            rep.warnings.append("T2VA uses no reference labels")
        if desc and not desc.startswith("[Shot 1]"):
            rep.errors.append("integrated_multimodal_description starts with [Shot 1]")

    if desc:
        _check_shots(desc, duration, rep, main)
        _check_dialogue(desc, rep, main, verbatim)
        _check_speakers(desc, rep, main)
    for n in ("overall_soundscape", "non_diegetic_music"):
        b = bodies.get(n, "").strip()
        if not b:
            continue
        if "<d>" in b:
            rep.errors.append(f"{n}: dialogue and lyrics belong in {main}, not here")
        limit = 4 if n == "overall_soundscape" else 3
        if b != "N/A" and _sentences(b) > limit:
            rep.warnings.append(f"{n}: {_sentences(b)} sentences; the guide asks for 1-{limit}")
        if n == "overall_soundscape" and b == "N/A":
            rep.warnings.append("overall_soundscape N/A is for a video that is silent throughout, by request")
    return rep


def _check_ref2va(bodies: dict[str, str], refs: list[Ref] | None, rep: Report, guides: PromptGuides) -> None:
    defs = bodies.get("subject_definitions", "")
    # a <Subject N> is defined by a line of its own ("<Subject 1> is ..."); a picture, video or audio label may also
    # be defined by being cited inside another definition (the ref guide, section 2)
    openers = [LABEL.match(line.strip()) for line in defs.splitlines()]
    opened = [(m.group(1), int(m.group(2))) for m in openers if m]
    for k, n in sorted({x for x in opened if opened.count(x) > 1}):
        rep.errors.append(f"subject_definitions: <{k} {n}> is defined on more than one line")
    defined = {(m.group(1), int(m.group(2))) for m in openers if m}
    defined |= {(k, int(n)) for k, n in LABEL.findall(_mask_dialogue(defs)) if k != "Subject"}
    for name, body in bodies.items():
        for k, n in LABEL.findall(_mask_dialogue(body)):
            if (k, int(n)) not in defined:
                rep.errors.append(f"{name}: <{k} {n}> is used but not defined in subject_definitions")
    # the prompt numbers its subjects; the run's reference list numbers the assets, so a prompt that leaves a reference
    # out skips its number (the ref guide, section 2.5: an index is only the order within its kind)
    nums = sorted(n for k, n in defined if k == "Subject")
    if nums and nums != list(range(1, len(nums) + 1)):
        rep.errors.append(f"subject_definitions: <Subject N> labels must run 1..{len(nums)}, found {nums}")
    if refs is not None:
        have = {"Picture": 0, "Video": 0, "Audio": 0}
        for r, *_ in _labels(refs):
            have[r.kind.capitalize()] += 1
        for kind, count in have.items():
            used = max([n for k, n in defined if k == kind], default=0)
            if used > count:
                rep.errors.append(f"<{kind} {used}> is defined but the run passes {count} {kind.lower()} reference(s)"
                                  + (" (a video's sound counts when passed as video:role:sound-role)"
                                     if kind == "Audio" else ""))
    for line in defs.splitlines():
        if line.strip() and not LABEL.match(line.strip()):
            rep.warnings.append(f"subject_definitions: a line that defines no label: {line.strip()[:50]}")

    summary = bodies.get("summary", "")
    m = re.match(r"\[([a-z +]+)\]\s*(.*)", summary, re.S)
    if not m:
        rep.errors.append("summary starts with the bracketed task types, e.g. [reference generation + audio reuse]")
    else:
        types = [t.strip() for t in m.group(1).split("+")]
        bad = [t for t in types if t not in SUMMARY_TYPES]
        if bad:
            rep.errors.append(f"summary: unknown task type(s) {bad}; allowed: {', '.join(SUMMARY_TYPES)}")
        if len(types) != len(set(types)):
            rep.errors.append("summary: a task type is repeated")
        if refs is not None:
            want = set(summary_types(refs))
            if want and set(types) != want:
                rep.warnings.append(f"summary: task types {types} differ from the references' roles {sorted(want)}")
        if "video editing" in types and not m.group(2).startswith(guides.edit_prefix):
            rep.errors.append(f"summary: a video edit begins {guides.edit_prefix!r}")
        if len(summary.split("\n\n")) > 1:
            rep.warnings.append("summary: one short paragraph")

    retention = bodies.get("retention_analysis", "")
    if SPEAKER.search(retention):
        rep.errors.append("retention_analysis: no (Sx) speaker IDs here")
    covered = set()
    for line in [x.strip() for x in retention.splitlines() if x.strip()]:
        lm = RETENTION.match(line)
        if not lm or lm.group(4) not in ("-", "–", "—") or not re.search(r"\s[-–—]\s+\S", line[lm.start(4) - 1:]):
            rep.errors.append(f"retention_analysis: '<Label> (...): marker - ...' expected: {line[:60]}")
            continue
        kind, n, marker = lm.group(1), int(lm.group(2)), lm.group(3)
        if lm.group(4) != "-":
            rep.errors.append(f"retention_analysis: <{kind} {n}>: the marker is followed by ' - ' (a hyphen, as in "
                              f"every guide example), not {lm.group(4)!r}")
        if (kind, n) in covered:
            rep.errors.append(f"retention_analysis: a second line for <{kind} {n}>; one line per label")
        covered.add((kind, n))
        allowed = AUDIO_MARKERS if kind == "Audio" else VISIBLE_MARKERS
        if marker not in allowed:
            rep.errors.append(f"retention_analysis: <{kind} {n}> marker {marker!r} is not one of {', '.join(allowed)}")
    heads = [LABEL.match(line.strip()) for line in defs.splitlines()]
    standalone = {(m.group(1), int(m.group(2))) for m in heads if m}  # labels that open a definition line
    for k, n in sorted(standalone - covered):
        rep.errors.append(f"retention_analysis: no line for <{k} {n}>")

    desc = bodies.get("detailed_description", "")
    before = desc.split("[Shot 1]", 1)[0].strip() if "[Shot 1]" in desc else ""
    if not before:
        rep.errors.append("detailed_description: state the style in one or two sentences before [Shot 1]")
    words = len(re.sub(r"<d>.*?</d>", " ", desc, flags=re.S).split())
    editing = summary.startswith("[") and "video editing" in summary.split("]", 1)[0]
    if not editing and not 350 <= words <= 500:
        rep.warnings.append(f"detailed_description: {words} words outside <d>; the guide's range for generation is "
                            "350-500 (dialogue-dense text may differ)")
    voiced = set(_speaker_ids(desc))
    for sid in sorted(set(_speaker_ids(defs)) - voiced):  # a group binding (S1,S2) binds each of them
        rep.errors.append(f"subject_definitions binds {sid}, but no {sid} speaks in detailed_description")


__all__ = ["GUIDE_REV", "GUIDE_URL", "PromptGuides", "Ref", "Report", "TASKS", "check", "guidance", "instruction_line", "skeleton",
           "summary_types"]
