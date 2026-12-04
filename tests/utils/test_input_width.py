"""
Resolving a model's input width from the features.

`odim` has always come from the language directory; this is the same
thing for the feature side, and it exists because three recipes
configured a width their own features did not have -- librispeech
asr1/2/3 said 83 while running `steps/make_fbank.sh`, which writes 80.
That is a shape mismatch at the first forward pass, and nothing caught
it because those recipes have never run in CI.

**These tests run the logic rather than reading it.** The previous ones
asserted literal fragments of `run/train.py`, and two of them broke the
moment the code was generalised to accept `n_mels` beside `idim` while
every behaviour they described still held. A text match over an
expression pins its spelling and not its answer, which is a correction
this repository has now made to a shell gate, a probe's argv and here.

Tier 1: the arithmetic needs nothing but the standard library and
pyyaml, so it should not sit behind numpy and kaldiio.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path

import pytest
import yaml

from BenNevis.utils.data import INPUT_WIDTH_KEYS, resolve_input_width


class TestResolveInputWidth:
    """
    An explicit input width is still allowed, and is **checked** against
    the data.

    Pinning a dimension stays possible -- it just cannot be silently
    wrong, which is the whole point.

    **These used to read `run/train.py` as text**, because reaching that
    line needs a process group, a language directory and a model. Two of
    them then failed the moment the code was generalised to accept
    `n_mels` beside `idim`, while every behaviour they described still
    held: they pinned the spelling of an expression rather than its
    answer. The arithmetic is `resolve_input_width` now, so it is run
    instead -- the same correction this repository has made to a shell
    gate and to a probe's argv.
    """

    def test_it_derives_when_the_configuration_says_null(self):
        kwargs = {"idim": None, "elayers": 3}
        assert resolve_input_width(kwargs, lambda: 80) == 80
        assert kwargs["idim"] == 80

    def test_it_honours_an_explicit_value_that_agrees(self):
        kwargs = {"idim": 80}
        assert resolve_input_width(kwargs, lambda: 80) == 80
        assert kwargs["idim"] == 80

    def test_it_raises_on_a_disagreement_rather_than_trusting_either(self):
        kwargs = {"idim": 83}
        with pytest.raises(ValueError) as caught:
            resolve_input_width(kwargs, lambda: 80)
        message = str(caught.value)
        assert "83" in message and "80" in message
        assert "idim" in message, "the message must name the key to change"

    def test_it_only_measures_when_features_are_loaded(self):
        """
        `Wav2Vec2Model` takes the waveform, so there is no feature
        archive to measure and asking for one would fail a perfectly
        good run. Asserted by making the measurement explode: a
        implementation that measured anyway could not pass.
        """

        def explode():
            raise AssertionError("the features were measured")

        kwargs = {"idim": None}
        assert resolve_input_width(kwargs, explode, load_feats=False) is None
        assert kwargs["idim"] is None

    def test_a_model_asking_for_nothing_measures_nothing(self):
        # Wav2Vec2Model declares neither key, so there is no width to
        # fill and nothing should be read.
        def explode():
            raise AssertionError("the features were measured")

        assert resolve_input_width({"freeze": True}, explode) is None

    def test_n_mels_is_the_same_quantity_under_another_name(self):
        """
        `TransformerModel` takes `n_mels`. Keying the check on `idim`
        alone left those configurations carrying an unchecked literal
        80 -- the very defect this function exists to prevent, under a
        second name.
        """
        kwargs = {"n_mels": None, "n_state": 256}
        assert resolve_input_width(kwargs, lambda: 80) == 80
        assert kwargs["n_mels"] == 80

    def test_a_wrong_n_mels_is_refused_too(self):
        kwargs = {"n_mels": 83}
        with pytest.raises(ValueError) as caught:
            resolve_input_width(kwargs, lambda: 80)
        assert "n_mels" in str(caught.value)

    def test_two_aliases_at_once_are_ambiguous(self):
        # A model taking both would make "the input width" undefined,
        # and filling one silently would be the wrong-rather-than-broken
        # shape this project keeps recording.
        with pytest.raises(ValueError) as caught:
            resolve_input_width({"idim": None, "n_mels": None}, lambda: 80)
        assert "ambiguous" in str(caught.value)


class TestEveryModelConfigDeclaresItsWidth:
    """
    The recipes' side of the rule, and it is deliberately *not* "no
    configuration pins a width".

    The first version of this asserted that, and it failed on the
    librispeech transformer configuration -- which pins `n_mels: 80`
    on purpose. CLAUDE.md's own decision is that "an
    explicit number is still honoured and still **checked**, so pinning
    a dimension stays possible and cannot be silently wrong", and a test
    forbidding it would have contradicted the documented design while
    looking like diligence.

    What matters instead is that a configuration naming a width names
    one `resolve_input_width` recognises. An encoder introduced with a
    third spelling would declare neither key, the check would silently
    not apply to it, and the literal in its configuration would go
    unexamined -- which is exactly how asr1/2/3 came to say 83.
    """

    @staticmethod
    def configs():
        root = Path(__file__).resolve().parent.parent.parent
        for path in sorted(root.glob("egs/*/*/conf/model/*.yaml")):
            conf = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            yield path.relative_to(root).as_posix(), conf

    def test_it_found_some(self):
        # The shape of assertion that catches a glob matching nothing,
        # which is how a check comes to pass while examining no files.
        assert list(self.configs()), "no model configurations were found"

    #: Models whose input width is fixed by something other than the
    #: recipe's features, and so legitimately name none.
    #:
    #: `Wav2Vec2Model` takes the **waveform**, so there is no feature
    #: archive at all, and it is the only such model left.
    #:
    #: `WhisperModel` was the other, and its exemption was recorded here
    #: as **a real gap** rather than hidden: it read a feature archive
    #: like any other model while naming no width, so a corpus with
    #: 83-dimensional features would have reached its convolution with
    #: the wrong width and failed there rather than at a check naming the
    #: cause. Deleting Whisper closed that gap without closing it --
    #: there is no longer a model it applies to -- which is worth knowing
    #: because the exemption list is now one entry from being vacuous,
    #: and `test_an_exempt_model_really_does_not_name_one` asserts it
    #: checked something for exactly that reason.
    FIXED_WIDTH_MODELS = {"Wav2Vec2Model"}

    def test_every_feature_model_names_a_width_we_recognise(self):
        offenders = []
        for name, conf in self.configs():
            kwargs = conf.get("kwargs") or {}
            if conf.get("name") in self.FIXED_WIDTH_MODELS:
                continue
            if not any(key in kwargs for key in INPUT_WIDTH_KEYS):
                offenders.append(f"{name} (model {conf.get('name')})")
        assert not offenders, (
            "these configurations name no input width that "
            f"resolve_input_width recognises {INPUT_WIDTH_KEYS}, so it "
            "is neither derived nor checked for them: " + "; ".join(offenders)
        )

    def test_every_exemption_names_a_model_some_recipe_uses(self):
        """
        The exemption list has to be kept honest from the other side too,
        and this is the test the Whisper removal wanted: `WhisperModel`
        sat here for as long as the model existed, and once it was
        deleted the entry would have gone on passing every other test in
        this class while naming nothing. A list of names nobody checks
        against reality is how an exemption outlives the reason for it.
        """
        configured = {conf.get("name") for _, conf in self.configs()}
        stale = sorted(self.FIXED_WIDTH_MODELS - configured)
        assert not stale, (
            "these models are exempt from naming an input width but no "
            "recipe configures them, so the exemption cannot be checked "
            "against anything: " + "; ".join(stale)
        )

    def test_an_exempt_model_really_does_not_name_one(self):
        # The other half, so the exemption cannot quietly grow to cover
        # a model that does take a width: if one of these ever names
        # `idim` or `n_mels`, it belongs under the check rather than on
        # the list.
        checked = 0
        for name, conf in self.configs():
            if conf.get("name") not in self.FIXED_WIDTH_MODELS:
                continue
            checked += 1
            kwargs = conf.get("kwargs") or {}
            assert not any(key in kwargs for key in INPUT_WIDTH_KEYS), (
                f"{name} is exempt from naming an input width but names "
                f"one, so it should be checked instead of exempted"
            )
        assert checked, "no exempt model configuration to check against"
