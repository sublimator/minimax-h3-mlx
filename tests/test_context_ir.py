"""H3's prompt dialect: `h3mlx.context_ir`'s skeletons and checker.

Always: our own filled-in prompts pass, each kind of break fails, and a skeleton fails until it is filled. With the
release fixtures (scripts/fetch_test_fixtures.py): MiniMax's own examples, the four cases of its base guide, the
complete example of its full-reference guide and the three reproducible requests' prompts, pass with no errors."""

import json
import re
import sys
from pathlib import Path

import pytest
from conftest import FIXTURES

from h3mlx import context_ir as ir

DOCS = FIXTURES / "MiniMax-H3-docs"


@pytest.fixture
def local_guides(monkeypatch):
    for kind in ("base", "ref"):
        if not (DOCS / "docs" / f"VIDEO_PROMPT_WRITING_GUIDE_{kind}_en.md").is_file():
            pytest.skip("fetch the two MiniMax prompt-guide fixtures")
    monkeypatch.setenv("H3MLX_GUIDES_DIR", str(DOCS))
    return ir.PromptGuides.load(DOCS)


@pytest.fixture
def i2va(local_guides):
    return local_guides.base_templates["i2va"] + I2VA_BODY


T2VA = """integrated_multimodal_description: [Shot 1] Dawn light silhouettes a fisherman \
mending a net on a wooden jetty at dawn. The camera edges closer as the weathered old \
man with a low, gravelly voice (S1) looks up and says: <d>[English] The tide waits for no one.</d> [Shot 2] At \
00:04.000, the view switches to a close-up of his hands pulling the knot tight while a gull lands on the post behind him.

overall_soundscape: Small waves lap against the pilings as rope creaks through his fingers. A gull calls once and \
lands with a soft flutter.

non_diegetic_music: N/A
"""

I2VA_BODY = """

integrated_multimodal_description: [Shot 1] Live-action, cinematic, the woman shown in <Picture 1> stays at the \
rain-streaked window, keeping her coat, hair and the lamp-lit room. She turns from the glass toward the camera, and \
the young woman with a soft, husky voice (S1) says: <d>[English] You came back.</d>

overall_soundscape: Rain ticks on the window and a radiator hums in the room.

non_diegetic_music: A slow solo piano with sparse low notes, fading at the end.
"""

AUDIO_RETENTION = "<Audio 1>: fully_copy - Keep the mix intact, including the vocal and the band."

REF2VA = f"""subject_definitions:
<Subject 1> is the man in <Picture 1>, with a dark topknot, stubble and a white T-shirt.
<Audio 1> is the sung vocal and band mix of the song's ending, used unchanged for the duration of the clip, sung by <Subject 1> (S1).

summary:
[reference generation + audio reuse] <Subject 1> sings the ending of the song to camera against a grey studio wall, \
and the soundtrack comes entirely from <Audio 1>.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - his face, topknot, stubble and white T-shirt are kept.
{AUDIO_RETENTION}

detailed_description:
The target video is in a realistic, softly lit studio-portrait style with a muted grey palette.
[Shot 1] """ + " ".join(["A static medium close-up holds <Subject 1>, the man with the dark topknot and white \
T-shirt, centred against the plain grey wall."] * 1) + " " + ("He breathes in, lifts his chin and sings along to \
<Audio 1> with full, open vowels, his jaw and lips shaping every word in time with the vocal. " * 14) + """\
<Subject 1> (S1) sings, <d>[English] Little liquor mine, little lick of my shoes.</d> He smiles at the last note.

overall_soundscape: Quiet studio room tone sits under the copied mix from <Audio 1>.

non_diegetic_music: N/A
"""


@pytest.mark.parametrize("task,dur", [("t2va", 8.0), ("i2va", 6.0)])
def test_our_base_prompts_pass(i2va, task, dur):
    text = i2va if task == "i2va" else T2VA
    rep = ir.check(text, task, dur)
    assert rep.ok, rep.errors
    assert not rep.warnings, rep.warnings


def test_our_ref2va_prompt_passes(local_guides):
    refs = [ir.Ref.parse("picture:subject"), ir.Ref.parse("audio:reuse")]
    rep = ir.check(REF2VA, "ref2va", 6.58, refs)
    assert rep.ok, rep.errors


@pytest.mark.parametrize("break_it,needle", [
    (lambda s: s.replace(ir.i2va_line(), ir.i2va_line().replace("0.00", "0.0")), "first line"),
    (lambda s: s.replace("\n\nintegrated", "\nintegrated", 1), "blank line"),
    (lambda s: s.replace("non_diegetic_music:", "music:"), "missing section non_diegetic_music"),
    (lambda s: s.replace("(S1)", "(S2)"), "order of first voice"),
    (lambda s: s.replace("<d>[English] ", "<d>"), "[Language] tag"),
    (lambda s: s + "\n{{left over}}", "placeholders"),
])
def test_breaking_a_base_prompt_fails(i2va, break_it, needle):
    rep = ir.check(break_it(i2va), "i2va", 6.0)
    assert any(needle in e for e in rep.errors), rep.errors


@pytest.mark.parametrize("change,needle", [
    (lambda s: s.replace("[Shot 2] At 00:04.000,", "[Shot 2]"), "needs 'At MM:SS.mmm,'"),
    (lambda s: s.replace("00:04.000", "00:09.000"), "not inside"),
    (lambda s: s.replace("[Shot 2]", "[Shot 3]"), "out of order"),
    (lambda s: s.replace("[Shot 1]", "[Shot 1] At 00:00.500,"), "no timestamp"),
    (lambda s: "Unexpected opening.\n\n" + s, "no instruction line"),
])
def test_shot_rules(local_guides, change, needle):
    rep = ir.check(change(T2VA), "t2va", 8.0)
    assert any(needle in e for e in rep.errors), rep.errors


def test_shot_times_must_increase(local_guides):
    text = T2VA.replace("[Shot 2] At 00:04.000, the view switches to a close-up",
                        "[Shot 2] At 00:04.000, the view switches to a close-up. [Shot 3] At 00:03.000, it cuts back")
    assert any("does not come after" in e for e in ir.check(text, "t2va", 8.0).errors)


@pytest.mark.parametrize("change,needle", [
    (lambda s: s.replace("<Subject 1> is the man", "The man", 1), "not defined"),
    (lambda s: s.replace(": fully_copy -", ": copied -"), "marker"),
    (lambda s: s.replace("(appears in [Shot 1]): fully_preserved", "(S1): fully_preserved"), "no (Sx)"),
    (lambda s: s.replace("[reference generation + audio reuse]", "[reference generation + audio reuse + remix]"),
     "unknown task type"),
    (lambda s: s.replace("[reference generation + audio reuse]", "[video editing]"), "edited version of <Video 1>"),
    (lambda s: s.replace("The target video is in a realistic", "[Shot 0] The target video is in a realistic")
     .replace("[Shot 0] ", ""), None),
    (lambda s: s.replace("detailed_description:\nThe target video is in a realistic, softly lit studio-portrait "
                         "style with a muted grey palette.\n", "detailed_description:\n"), "style"),
    (lambda s: s.replace(AUDIO_RETENTION + "\n", ""), "no line for <Audio 1>"),
    (lambda s: s.replace("<Subject 1> (S1) sings", "<Subject 1> sings"), "binds S1"),
])
def test_breaking_a_ref2va_prompt_fails(local_guides, change, needle):
    rep = ir.check(change(REF2VA), "ref2va", 6.58)
    if needle is None:
        assert rep.ok, rep.errors
    else:
        assert any(needle in e for e in rep.errors), rep.errors


def test_more_labels_than_the_run_passes_is_an_error(local_guides):
    rep = ir.check(REF2VA.replace("<Audio 1>", "<Audio 2>"), "ref2va", 6.58, [ir.Ref.parse("picture:subject")])
    assert any("passes 0 audio" in e for e in rep.errors), rep.errors


def test_verbatim_lines(i2va):
    assert ir.check(i2va, "i2va", 6.0, verbatim=["You came back."]).ok
    rep = ir.check(i2va, "i2va", 6.0, verbatim=["You came home."])
    assert any("verbatim" in e for e in rep.errors)


def test_fl2va_and_l2va_lines_carry_the_duration_and_last_shot(local_guides):
    fl = ir.instruction_line("fl2va", 6.583, 2)
    last = ir.instruction_line("l2va", 5, 3)
    assert "Shot 2" in fl and "6.58" in fl
    assert "[Shot 3]" in last and "5.00" in last
    assert ir.instruction_line("t2va", 5) is None and ir.instruction_line("ref2va", 5) is None


@pytest.mark.parametrize("task,refs", [
    ("t2va", []), ("i2va", []), ("fl2va", []), ("l2va", []),
    ("ref2va", ["picture:subject=a.png", "audio:voice:S1=v.wav"]),
    ("ref2va", ["video:edit-source", "audio:reuse-part", "picture:last-frame"]),
    ("ref2va", ["video:edit-source:reuse-part", "audio:voice:S1", "video:subject:voice:S2"]),
])
def test_a_skeleton_fails_until_filled_and_its_frame_passes_once_filled(local_guides, task, refs):
    parsed = [ir.Ref.parse(r) for r in refs]
    sk = ir.skeleton(task, "a test request", 8.0, parsed)
    rep = ir.check(sk, task, 8.0, parsed)
    assert any("placeholders" in e for e in rep.errors) and any("#!" in e for e in rep.errors)
    body = "\n".join(line for line in sk.splitlines() if not line.startswith("#!")).lstrip("\n")
    filled = re.sub(r"\{\{.*?\}\}", "filled in", body)
    rep = ir.check(filled, task, 8.0, parsed)
    structural = [e for e in rep.errors if not re.search(r"binds S\d", e)]  # a voice's speaker speaks once written
    assert not structural, structural


def test_verbatim_is_a_whole_line_or_its_parts_joined_across_a_cut(i2va):
    """A line given with --lines is a whole <d> line, or its parts joined by <scenetrans> on both sides of a real cut
    (the base guide, 4.4); not a fragment, not two separate lines that happen to read as one, and the markers are not
    part of what is said."""
    assert not ir.check(i2va, "i2va", 6.0, verbatim=["came back"]).ok
    unmarked = i2va.replace("<d>[English] You came back.</d>", "<d>[English] You came</d> she stops, then "
                            "<d>[English] back.</d>")
    assert not ir.check(unmarked, "i2va", 6.0, verbatim=["You came back."]).ok
    across = T2VA.replace("<d>[English] The tide waits for no one.</d> [Shot 2] At 00:04.000, the view switches to a "
                          "close-up of his hands",
                          "<d>[English] The tide waits <scenetrans></d> [Shot 2] At 00:04.000, the view switches to a "
                          "close-up of his hands as his voice continues seamlessly across the cut, <d>[English] "
                          "<scenetrans> for no one.</d> He keeps")
    assert across != T2VA
    rep = ir.check(across, "t2va", 6.0, verbatim=["The tide waits for no one."])
    assert rep.ok, rep.errors
    no_cut = i2va.replace("<d>[English] You came back.</d>", "<d>[English] You came <scenetrans></d> she stops, then "
                          "<d>[English] <scenetrans> back.</d>")
    assert not ir.check(no_cut, "i2va", 6.0, verbatim=["You came back."]).ok


def test_speaker_ids_in_what_is_said_are_not_speakers(i2va):
    said = i2va.replace("You came back.", "Say (S9) out loud.")
    rep = ir.check(said, "i2va", 6.0, verbatim=["Say (S9) out loud."])
    assert rep.ok, rep.errors


def test_asset_labels_count_from_1(local_guides):
    rep = ir.check(REF2VA.replace("<Picture 1>", "<Picture 0>"), "ref2va", 6.0)
    assert any("count from 1" in e for e in rep.errors)


def test_spoken_words_are_not_cuts(i2va):
    said = i2va.replace("You came back.", "Please read [Shot 2] aloud.")
    assert ir.check(said, "i2va", 6.0).ok


def test_a_language_tag_with_nothing_to_say_is_an_error(i2va):
    rep = ir.check(i2va.replace("<d>[English] You came back.</d>", "<d>[English]</d>"), "i2va", 6.0)
    assert any("nothing to say" in e for e in rep.errors)


def test_the_edit_source_must_be_video_1(local_guides):
    refs = [ir.Ref.parse("video:structure"), ir.Ref.parse("video:edit-source")]
    with pytest.raises(ValueError, match="Video 1"):
        ir.skeleton("ref2va", "an edit", 5.0, refs)
    assert any("Video 1" in e for e in ir.check(REF2VA, "ref2va", 6.0, refs=refs).errors)
    ir.skeleton("ref2va", "an edit", 5.0, refs[::-1])  # edit source first: fine


def test_one_retention_line_per_label(local_guides):
    twice = REF2VA.replace(AUDIO_RETENTION, AUDIO_RETENTION + "\n<Audio 1>: weak_reference - only its mood.")
    assert twice != REF2VA
    assert any("one line per label" in e for e in ir.check(twice, "ref2va", 6.0).errors)


def test_summary_types_follow_the_roles():
    parse = lambda *s: [ir.Ref.parse(x) for x in s]  # noqa: E731
    assert ir.summary_types(parse("picture:subject", "audio:voice:S1")) == ["reference generation", "audio reference"]
    assert ir.summary_types(parse("video:edit-source", "audio:reuse")) == ["video editing", "audio reuse"]
    assert ir.summary_types(parse("video:continuation", "picture:last-frame")) == ["video continuation",
                                                                                   "keyframe completion"]


@pytest.mark.parametrize("spec,err", [("image:subject", "kind"), ("picture:hero", "role"), ("audio:voice", "speaker"),
                                      ("video:subject:S1", "sound role"), ("video:subject:voice", "speaker")])
def test_bad_reference_specs_are_refused(spec, err):
    with pytest.raises(ValueError, match=err):
        ir.Ref.parse(spec)


EDIT = """subject_definitions:
{video_definition}
<Audio 1> carries the street sounds recorded with <Video 1>.

summary:
[video editing + audio reuse] {edit_prefix} The walker's red umbrella turns \
bright yellow while <Audio 1> plays on unchanged.

retention_analysis:
<Video 1> (source video editing): partially_preserved - the street, the rain, the walker and the camera move are \
kept; only the umbrella's colour changes.
{AUDIO_RETENTION}

detailed_description:
The target video is in a realistic, rain-soaked street style with cool evening light.
[Shot 1] The shot begins from <Video 1>: a walker in a dark coat crosses a wet street under an umbrella that is now \
bright yellow, its canopy beaded with rain, while the camera tracks beside her at walking pace.

overall_soundscape: The rain and passing traffic from <Audio 1> continue throughout.

non_diegetic_music: N/A
"""

L2VA_BODY = """

integrated_multimodal_description: [Shot 1] Steam curls above a full mug of coffee on a \
kitchen table as a hand lifts it away. [Shot 2] At 00:03.000, the view switches to a wide shot of the kitchen, where \
the same mug from [Shot 1] sits empty beside the sink and settles into the framing and light of <Picture 1>.

overall_soundscape: Ceramic clinks on wood, then a tap runs briefly in the quiet kitchen.

non_diegetic_music: N/A
"""


def test_asset_labels_may_skip_numbers(local_guides):
    """<Picture/Video/Audio N> are numbered by the run's reference list (per kind, in order), so a prompt that leaves a
    reference out skips its number. <Subject N> is the prompt's own numbering and runs 1..K."""
    gapped = REF2VA.replace("<Audio 1>", "<Audio 2>")
    assert ir.check(gapped, "ref2va", 6.58).ok
    refs = [ir.Ref.parse(s) for s in ("picture:subject", "audio:sound", "audio:reuse")]
    assert ir.check(gapped, "ref2va", 6.58, refs).ok
    rep = ir.check(REF2VA.replace("<Subject 1>", "<Subject 2>"), "ref2va", 6.58)
    assert any("<Subject N> labels must run 1..1" in e for e in rep.errors), rep.errors


def test_a_videos_own_sound_is_an_audio_label(local_guides):
    """`video:role:sound-role` passes the video with its sound; the pipeline numbers that track as the next <Audio N>
    in reference order (presentation.build_presentation). A video passed without it has no <Audio N>."""
    edit = ir.Ref.parse("video:edit-source:reuse")
    assert edit.has_audio and edit.sound == "reuse" and not ir.Ref.parse("video:edit-source").has_audio
    text = EDIT.format(video_definition=local_guides.edit_source, edit_prefix=local_guides.edit_prefix,
                       AUDIO_RETENTION=AUDIO_RETENTION)
    rep = ir.check(text, "ref2va", 5.0, [edit])
    assert rep.ok and not rep.warnings, (rep.errors, rep.warnings)
    rep = ir.check(text, "ref2va", 5.0, [ir.Ref.parse("video:edit-source")])
    assert any("passes 0 audio" in e for e in rep.errors), rep.errors
    assert ir.summary_types([edit]) == ["video editing", "audio reuse"]
    sk = ir.skeleton("ref2va", "an edit", 5.0, [ir.Ref.parse("video:edit-source:reuse-part"),
                                                ir.Ref.parse("audio:voice:S1")])
    assert "<Audio 1> is audio supplied by <Video 1>, partly reused" in sk
    assert "<Audio 2> is the voice-timbre reference" in sk
    assert "[video editing + audio reference + audio reuse]" in sk


def test_a_shot_named_mid_sentence_is_not_a_cut(local_guides):
    """A cut is a shot header: [Shot N] opening the text, a line or a sentence, or carrying its cut time. 'The mug from
    [Shot 1]' refers back; it is not a cut, and not the last shot an L2VA line names."""
    rep = ir.check(ir.l2va_line(6.0, 2) + L2VA_BODY, "l2va", 6.0)
    assert rep.ok, rep.errors
    timed = T2VA.replace("</d> [Shot 2] At 00:04.000,", "</d> and then [Shot 2] At 00:09.000,")
    assert timed != T2VA
    assert any("not inside" in e for e in ir.check(timed, "t2va", 8.0).errors)


def test_retention_parentheses_may_hold_a_colon(local_guides):
    timed = REF2VA.replace("<Subject 1> (appears in [Shot 1]):", "<Subject 1> (appears in [Shot 1] from 00:00.000):")
    assert timed != REF2VA
    rep = ir.check(timed, "ref2va", 6.58)
    assert rep.ok, rep.errors


def test_retention_markers_take_a_hyphen(local_guides):
    """Every guide example and MiniMax's own prompt write 'marker - ...' with a hyphen."""
    rep = ir.check(REF2VA.replace("fully_copy -", "fully_copy —"), "ref2va", 6.58)
    assert any("hyphen" in e for e in rep.errors), rep.errors
    assert not any("no line for" in e for e in rep.errors), rep.errors


def test_whitespace_only_speech_is_an_error(i2va):
    rep = ir.check(i2va.replace("<d>[English] You came back.</d>", "<d>[English]   </d>"), "i2va", 6.0)
    assert any("nothing to say" in e for e in rep.errors), rep.errors


def test_cut_times_are_minutes_and_seconds(local_guides):
    assert ir.check(T2VA.replace("00:04.000", "01:05.000"), "t2va", 90.0).ok
    rep = ir.check(T2VA.replace("00:04.000", "00:65.000"), "t2va", 90.0)
    assert any("seconds" in e for e in rep.errors), rep.errors


def test_a_compound_speaker_binding_must_speak(local_guides):
    """The base guide's group ID (S1,S2) may bind an audio definition too; each speaker it binds must speak."""
    duo = REF2VA.replace("sung by <Subject 1> (S1).", "sung by <Subject 1> and an off-screen backing singer (S1,S2).")
    assert duo != REF2VA
    assert any("binds S2" in e for e in ir.check(duo, "ref2va", 6.58).errors)
    both = duo.replace("He smiles at the last note.", "An off-screen backing singer (S2) echoes, <d>[English] My \
shoes.</d> He smiles at the last note.")
    rep = ir.check(both, "ref2va", 6.58)
    assert rep.ok, rep.errors


def test_a_ref2va_skeleton_needs_a_reference(local_guides):
    with pytest.raises(ValueError, match="at least one reference"):
        ir.skeleton("ref2va", "a request", 5.0, [])


def _cli():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import h3_prompt

    return h3_prompt


@pytest.mark.parametrize("args", [["--frames", "0"], ["--frames", "-24"], ["--seconds", "0"], ["--seconds", "-1"],
                                  ["--seconds", "nan"], ["--frames", "24", "--last-shot", "0"]])
def test_the_cli_refuses_a_duration_that_is_not_positive(args, capsys):
    with pytest.raises(SystemExit) as e:
        _cli().main(["skeleton", "t2va", *args, "a request"])
    assert e.value.code == 2 and "positive" in capsys.readouterr().err


def test_the_cli_takes_frames_or_seconds_not_both(capsys):
    with pytest.raises(SystemExit) as e:
        _cli().main(["skeleton", "t2va", "--frames", "120", "--seconds", "7", "a request"])
    assert e.value.code == 2 and "not both" in capsys.readouterr().err


# --- MiniMax's own examples ------------------------------------------------------------------------------------------

needs_docs = pytest.mark.skipif(not DOCS.exists(), reason="run scripts/fetch_test_fixtures.py for MiniMax's guides")


@needs_docs
@pytest.mark.parametrize("case,dur", [("T2VA", 8.0), ("I2VA", 8.0), ("FL2VA", 8.0), ("L2VA", 6.0)])
def test_the_base_guides_cases_pass(local_guides, case, dur):
    text = (DOCS / "docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md").read_text()
    example = re.search(rf"### Case \d: {case}\n.*?```text\n(.*?)```", text, re.S).group(1)
    rep = ir.check(example, case.lower(), dur)
    assert rep.ok, rep.errors


@needs_docs
def test_the_reference_guides_example_passes(local_guides):
    text = (DOCS / "docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md").read_text()
    example = re.search(r"## 7\. Complete Example.*?```text\n(.*?)```", text, re.S).group(1)
    rep = ir.check(example, "ref2va", 7.0)
    assert rep.ok, rep.errors


def _request(name):
    script = (DOCS / f"scripts/readme/reproducible-768p-{name}-request.sh").read_text()
    return json.loads(script.split("<<'JSON'\n", 1)[1].split("\nJSON\n", 1)[0])


@needs_docs
@pytest.mark.parametrize("name,task", [("t2va", "t2va"), ("fl2va", "i2va"), ("ref2va", "ref2va")])
def test_the_reproducible_requests_prompts_pass(local_guides, name, task):
    """Complete Context-IR texts from MiniMax's own service. The FL2VA request has one keyframe at frame 0, so its
    prompt is in I2VA form."""
    body = _request(name)
    rep = ir.check(body["prompt"], task, float(body["target"]["duration_seconds"]))
    assert rep.ok, rep.errors
    assert not rep.warnings, rep.warnings


@needs_docs
def test_the_reproducible_ref2va_prompt_passes_with_its_references(local_guides):
    """Its conditions are a video with sound, then an audio file: <Video 1>, the video's own track as <Audio 1> and the
    file as <Audio 2>, as the prompt numbers them."""
    body = _request("ref2va")
    assert [c["type"] for c in body["conditions"]] == ["video", "audio"]
    refs = [ir.Ref.parse("video:edit-source:reuse-part"), ir.Ref.parse("audio:voice:S1")]
    rep = ir.check(body["prompt"], "ref2va", float(body["target"]["duration_seconds"]), refs)
    assert rep.ok, rep.errors
    assert not rep.warnings, rep.warnings


@pytest.mark.parametrize("cut", [", [Shot 2] the view switches to", "; [Shot 2] At 00:04.000 the view switches to",
                                 " and then [Shot 2] at 00:04.000, the view switches to"])
def test_a_badly_written_cut_is_not_taken_for_a_back_reference(local_guides, cut):
    """A shot not named before cannot be referred back to: wherever it stands it is a cut, held to the header form."""
    bad = T2VA.replace(" [Shot 2] At 00:04.000, the view switches to", cut)
    assert bad != T2VA
    assert not ir.check(bad, "t2va", 6.0).ok


@pytest.mark.parametrize("spec", ["picture:subject:bogus", "video:edit-source:reuse:extra", "audio:voice:S1:extra",
                                  "audio:voice:S0"])
def test_reference_specs_take_no_extra_fields_and_speakers_count_from_1(spec):
    with pytest.raises(ValueError):
        ir.Ref.parse(spec)


@pytest.mark.parametrize("line", ["<Audio 1>: fully_copy -", "<Audio 1>: fully_copy-reused whole."])
def test_a_retention_line_says_what_is_kept_after_a_spaced_hyphen(local_guides, line):
    bad = REF2VA.replace(AUDIO_RETENTION, line)
    assert bad != REF2VA and not ir.check(bad, "ref2va", 6.0).ok


def test_a_label_defined_twice_is_an_error(local_guides):
    twice = REF2VA.replace("subject_definitions:\n", "subject_definitions:\n<Subject 1> is someone else.\n", 1)
    assert any("more than one line" in e for e in ir.check(twice, "ref2va", 6.0).errors)


def test_one_scenetrans_cannot_join_both_halves_or_two_speakers(local_guides):
    """A marker ends the first part and another starts the second, one on each side of the cut; a different speaker
    after the cut is a different line."""
    one = T2VA.replace("<d>[English] The tide waits for no one.</d> [Shot 2] At 00:04.000, the view switches to a "
                       "close-up of his hands",
                       "<d>[English] The tide waits</d> <scenetrans> [Shot 2] At 00:04.000, the view switches to a "
                       "close-up of his hands as his voice continues seamlessly across the cut, <d>[English] for no "
                       "one.</d> He keeps")
    assert one != T2VA and not ir.check(one, "t2va", 6.0, verbatim=["The tide waits for no one."]).ok
    two = T2VA.replace("<d>[English] The tide waits for no one.</d> [Shot 2] At 00:04.000, the view switches to a "
                       "close-up of his hands",
                       "<d>[English] The tide waits <scenetrans></d> [Shot 2] At 00:04.000, the view switches to a "
                       "close-up of his hands as a girl with a bright voice (S2) answers, <d>[English] <scenetrans> "
                       "for no one.</d> He keeps")
    assert two != T2VA and not ir.check(two, "t2va", 6.0, verbatim=["The tide waits for no one."]).ok


def test_quoted_on_screen_text_and_spoken_labels_are_not_structure(i2va):
    sign = i2va.replace("keeping her coat, hair and the lamp-lit room.",
                        'keeping her coat, hair and the lamp-lit room. The clapperboard reads "[Shot 2]".')
    assert sign != i2va and ir.check(sign, "i2va", 6.0).ok, ir.check(sign, "i2va", 6.0).errors
    said = REF2VA.replace("Little liquor mine, little lick of my shoes.", "Look at <Picture 9>.")
    rep = ir.check(said, "ref2va", 6.0, verbatim=["Look at <Picture 9>."])
    assert not any("<Picture 9>" in e for e in rep.errors), rep.errors


def test_quoted_markers_and_multi_line_signs_are_literal(i2va):
    slates = T2VA.replace("<d>[English] The tide waits for no one.</d> [Shot 2] At 00:04.000, the view switches to a "
                          "close-up of his hands",
                          '<d>[English] The tide waits</d> A slate reads "<scenetrans>". [Shot 2] At 00:04.000, the '
                          'view switches to a close-up of his hands, a sticker reads "<scenetrans>", <d>[English] for no '
                          'one.</d> He keeps')
    assert slates != T2VA and not ir.check(slates, "t2va", 6.0, verbatim=["The tide waits for no one."]).ok
    sign = i2va.replace("keeping her coat, hair and the lamp-lit room.",
                        'keeping her coat, hair and the lamp-lit room. The slate reads "TAKE 4\n[Shot 2]".')
    assert sign != i2va and ir.check(sign, "i2va", 6.0).ok, ir.check(sign, "i2va", 6.0).errors


def test_a_quoted_sign_that_reads_like_a_section_header_is_not_one(i2va):
    sign = i2va.replace("keeping her coat, hair and the lamp-lit room.",
                        'keeping her coat, hair and the lamp-lit room. The slate reads "Second take\n'
                        'overall_soundscape: sealed".')
    rep = ir.check(sign, "i2va", 6.0)
    assert sign != i2va and rep.ok, rep.errors


def test_cli_reports_missing_prompt_guides(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("H3MLX_GUIDES_DIR", raising=False)
    command = ["skeleton", "t2va", "a request", "--seconds", "5"]
    with pytest.raises(SystemExit) as error:
        _cli().main(command)
    assert error.value.code == 2 and "H3MLX_GUIDES_DIR" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        _cli().main([*command, "--guides-dir", str(tmp_path)])
    assert error.value.code == 2 and "VIDEO_PROMPT_WRITING_GUIDE_base_en.md" in capsys.readouterr().err


def test_cli_uses_templates_from_the_selected_download(local_guides, tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    for source in (DOCS / "docs").glob("VIDEO_PROMPT_WRITING_GUIDE_*_en.md"):
        text = source.read_text()
        for line in (local_guides.base_templates["i2va"], local_guides.edit_prefix):
            text = text.replace(line, "Local wording. " + line)
        (docs / source.name).write_text(text)
    cli = _cli()
    for task, args, expected in (("i2va", [], local_guides.base_templates["i2va"]),
                                 ("ref2va", ["--ref", "video:edit-source"], local_guides.edit_prefix)):
        assert cli.main(["skeleton", task, "rain", "--seconds", "3", "--guides-dir", str(tmp_path), *args]) == 0
        output = capsys.readouterr().out
        assert "Local wording. " + expected in output
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Local wording. " + local_guides.base_templates["i2va"] + I2VA_BODY)
    assert cli.main(["check", "i2va", str(prompt), "--seconds", "3", "--guides-dir", str(tmp_path)]) == 0
    assert cli.main(["check", "i2va", str(prompt), "--seconds", "3"]) == 1
