# The Python environment every recipe's stages run in. All seven recipes
# share this one file through a symlink, so a change here changes all of
# them.
#
# **A missing venv is not fatal any more, and that is the point.** This
# used to end in an unconditional
#
#     source $venv_path/bin/activate
#
# so `. ./env.sh || exit 1` at the top of every run.sh made the whole
# recipe unrunnable anywhere `tools/venv` had not been built -- a Kaggle
# kernel, a Colab notebook, a container whose packages are already on the
# system path. That is the same defect `path.sh` had with Kaldi, fixed
# the same way and for the same reason: **the stage that cannot proceed
# complains, not the environment refusing to be set up.** If torch is
# importable the recipe runs; if it is not, the first Python stage says so
# with a traceback naming the missing module.
#
# The venv-present behaviour is unchanged, including deactivating a
# different one first, because a recipe run against the wrong environment
# is a wrong run rather than a failed one.
#
# Authors:
#  * Zeyu Zhao (The University of Edinburgh) 2024

venv_path=../../../tools/venv
export PYTHONPATH=../../..:$PYTHONPATH

if [ ! -f $venv_path/bin/activate ]; then
    echo >&2 "env.sh: no virtual environment at $venv_path."
    echo >&2 "env.sh: using the Python already on PATH -- $(command -v python3)."
    echo >&2 "env.sh: build one with tools/create_env.sh if that is not what"
    echo >&2 "env.sh: you wanted."
elif [ -z "$VIRTUAL_ENV" ]; then
    echo "Activating virtual environment $venv_path"
    source $venv_path/bin/activate
elif [ "$VIRTUAL_ENV" != "$(realpath $venv_path)" ]; then
    echo "Deactivating current virtual environment $VIRTUAL_ENV"
    deactivate
    echo "Activating virtual environment $venv_path"
    source $venv_path/bin/activate
else
    echo "Virtual environment $venv_path is already activated"
fi
