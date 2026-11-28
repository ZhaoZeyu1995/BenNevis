#!/usr/bin/env bash
# Sample the host's free memory until killed.
#
# Sampled on the host rather than in the container, because the OOM killer
# decides on the host's free memory and that is the number that explains a
# SIGKILL. The three largest resident processes go beside it, so a growing
# `python3` can be told from a runner that was short of memory to begin
# with.
#
# **This is a file rather than a function in the workflow because two jobs
# need it.** The nightly is split into a training job and a decoding job,
# and both have a memory history worth keeping: training was SIGKILLed in
# epochs 4, 4 and 7 before `trim_malloc`, and stage 10 was SIGKILLed with
# 1,000 of 1,089 utterances decoded. Two inline copies of a sampler is how
# the two come to disagree about what they record.
#
# SAMPLE_INTERVAL is overridable so a test can drive the loop fast enough
# to prove it loops. 30s over a five-hour recipe is 600 samples, which is
# small beside the recipe log.
#
# Authors:
#  * Zeyu Zhao (The University of Edinburgh) 2026

while :; do
    stamp=$(date -u +%H:%M:%S)
    avail=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
    # `NR <= 3` rather than `head -3`: under a `pipefail` shell, `head`
    # closing the pipe early makes `ps` exit on SIGPIPE, the pipeline
    # return 141, and `errexit` kill this loop after a single sample --
    # leaving a one-line log and a green step, which is the failure this
    # sampler exists to avoid.
    top=$(ps -eo rss=,comm= --sort=-rss |
        awk 'NR <= 3 {printf "%s=%dMiB ", $2, $1 / 1024}')
    echo "${stamp} avail=${avail}MiB ${top}"
    sleep "${SAMPLE_INTERVAL:-30}"
done
