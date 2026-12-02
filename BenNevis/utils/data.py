"""
Data-loading related utility functions.
Authors:
    Zeyu Zhao (The University of Edinburgh) 2024
"""

from typing import Any, Callable, Dict, List, MutableMapping, Optional, Union


def read_dict(
    path: str,
    value_start: int = 1,
    key_mapping: Optional[Callable] = None,
    mapping: Optional[Callable] = None,
) -> Dict[str, Union[str, Any]]:
    """
    Read a dict file, e.g, wav.scp, text, with the following pattern in each line:
        <key> <value1> <value2> ...
    Return a dictionary mapping from <key> and all the <value>s
    By default, <value>s are concatenated into a string, but can be transformed by mapping (None, by default).
    The mapping function should take a string as input and return the desired type.

    Arguments
    ---------
    path: str
        Path to the file
    value_start: int
        The index of the first value, by default 1.
        You can set it to a larger number to skip some values.
    key_mapping: Optional[Callable]
        A function to transform a key string to the desired type, by default None
    mapping: Optional[Callable]
        A function to transform a string to the desired type, by default None
    """
    temp = dict()
    with open(path) as f:
        for line in f:
            lc = line.strip().split()
            key = lc[0] if key_mapping is None else key_mapping(lc[0])
            assert value_start < len(lc), (
                "Expect at least %d elements per line but got %d"
                % (value_start + 1, len(lc))
                + "Line content: "
                + line
            )
            temp[key] = (
                " ".join(lc[value_start:])
                if mapping is None
                else mapping(" ".join(lc[value_start:]))
            )
    return temp


def read_keys(
    path: str,
) -> List[str]:
    """
    Read a file with the pattern '<key> <value>'
    Return the keys in a list

    Arguments
    ---------
    path: str
        Path to the file

    Returns
    -------
    keys: list
        List of keys
    """
    with open(path) as f:
        keys = []
        for line in f:
            key = line.strip().split()[0]
            keys.append(key)
    return keys


#: The feature archive `Dataset` reads when `load_feats` is set. Named here
#: because `feature_dim` has to agree with it or it would measure a
#: different file from the one training consumes.
FEATURES_SCP = "feats.cmvn.scp"


def feature_dim(data_dir: str, scp: str = FEATURES_SCP) -> int:
    """
    How many coefficients a data directory's features have.

    Exists so that a model's `idim` can be **derived rather than written
    out**. `odim` already is -- `run/train.py` fills it in from the
    language directory, so a topology change cannot desynchronise it --
    while `idim` was a number in each recipe's `conf/model/*.yaml`, and
    three recipes had it wrong: `egs/librispeech/asr{1,2,3}` said 83 while
    running `steps/make_fbank.sh`, which writes 80. That is a shape
    mismatch at the first forward pass, and nothing caught it because
    those recipes have never run in CI.

    Reads one utterance. `kaldiio.load_scp` is lazy, so this is a seek and
    a single matrix rather than a pass over the archive.

    Arguments
    ---------
    data_dir: str
        A Kaldi data directory.
    scp: str
        Which archive to measure, defaulting to the one `Dataset` reads.

    Returns
    -------
    int
        The number of coefficients per frame.

    Raises
    ------
    FileNotFoundError
        If the archive is not there, naming the stage that writes it --
        this is what a run that skipped feature extraction hits, and the
        message is the difference between a five-second fix and reading a
        traceback out of `kaldiio`.
    ValueError
        If the archive is empty, or an utterance is not a matrix. An empty
        archive would otherwise give a model with a zero-wide input layer
        and a run that trains on nothing.
    """
    import os

    import kaldiio

    path = os.path.join(data_dir, scp)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} does not exist, so the feature dimension cannot be "
            f"measured. It is written by the feature stage -- "
            f"steps/make_fbank.sh followed by run/apply_cmvn.sh -- so run "
            f"that stage, or set the model's idim explicitly."
        )
    for uttid, array in kaldiio.load_scp_sequential(path):
        if getattr(array, "ndim", 0) != 2:
            raise ValueError(
                f"{path}: {uttid} has shape "
                f"{getattr(array, 'shape', None)}, which is not a "
                f"(frames, coefficients) matrix"
            )
        return int(array.shape[1])
    raise ValueError(
        f"{path} is empty, so there is no feature dimension to measure. A "
        f"model built from it would have a zero-wide input layer."
    )


#: The argument names an encoder may use for the width of one feature
#: frame. Not every model calls it `idim`: `TransformerModel` and the
#: whisper models take `n_mels` for the same quantity, and keying the
#: check on `idim` alone left those configurations carrying an unchecked
#: literal -- which is the defect `resolve_input_width` exists to
#: prevent, arriving under a second name.
INPUT_WIDTH_KEYS = ("idim", "n_mels")


def resolve_input_width(
    model_kwargs: MutableMapping[str, Any],
    measure: Callable[[], int],
    load_feats: bool = True,
) -> Optional[int]:
    """
    Fill in, or check, a model's input-width argument.

    `odim` has always been derived from the language directory; this is
    the same thing for the feature side. It used to be a number in each
    recipe's `conf/model/*.yaml` and three of them had it wrong --
    librispeech asr1/2/3 said 83 while running `steps/make_fbank.sh`,
    which writes 80 -- a shape mismatch at the first forward pass that
    nothing caught, because those recipes have never run in CI.

    An explicit value is honoured and **checked**, so pinning a
    dimension stays possible and cannot be silently wrong.

    Lifted out of `run/train.py` so that it can be tested by being run.
    The tests for it asserted source strings, because reaching that line
    needs a process group, a language directory and a model -- and they
    broke the moment the code was generalised while the behaviour they
    described still held. A text match over an expression pins the
    spelling and not the answer.

    Arguments
    ---------
    model_kwargs: MutableMapping[str, Any]
        The model's `kwargs` mapping, modified in place when the
        configured value is None.
    measure: Callable[[], int]
        Returns the data's feature width. A callable rather than an
        integer so that nothing is read when nothing is asked -- a
        five-hour corpus costs a seek, and a waveform model has no
        feature archive at all.
    load_feats: bool
        Whether the model reads a feature archive. `Wav2Vec2Model` takes
        the waveform, so there is nothing to measure and asking would
        fail a perfectly good run.

    Returns
    -------
    width: Optional[int]
        The width now in `model_kwargs`, or None where none was asked
        for -- which is not the same as zero and must not be read as a
        width.

    Raises
    ------
    ValueError
        If the model declares more than one of `INPUT_WIDTH_KEYS`, which
        would make "the input width" ambiguous, or if an explicit value
        disagrees with the data.
    """
    present = [key for key in INPUT_WIDTH_KEYS if key in model_kwargs]
    if len(present) > 1:
        raise ValueError(
            f"the model declares more than one input-width argument "
            f"({', '.join(present)}); which one the features should "
            f"fill is ambiguous"
        )
    if not present or not load_feats:
        return None
    key = present[0]
    measured = measure()
    configured = model_kwargs[key]
    if configured is None:
        model_kwargs[key] = measured
        return measured
    if int(configured) != measured:
        raise ValueError(
            f"the model is configured with {key} {configured} but the "
            f"training data holds {measured}-dimensional features; the "
            f"first forward pass would fail on a shape mismatch. Set "
            f"{key} to null to derive it."
        )
    return int(configured)
