#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
run_data() {
    local module="$1"
    shift
    uv run --no-project --python 3.12 --with pyarrow==27.0.0 python -m "vipunct.$module" "$@"
}
fetch() {
    local path="data/raw/$1" url="$2"
    if [[ ! -s "$path" ]]; then
        curl --fail --location --retry 3 --output "$path.part" "$url"
        mv "$path.part" "$path"
    fi
}
mkdir -p data/raw
if [[ ! -f data/vi_punct_diverse_novels/stats.json ]]; then
    if [[ ! -f data/wiki_vi_expanded/stats.json ]]; then
        fetch vi-0.parquet https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.vi/train-00000-of-00004.parquet
        if [[ ! -f data/wiki_vi/stats.json ]]; then
            run_data build_wiki --limit 40000 --seed 42
        fi
        run_data expand_wiki --train-target 100000 --seed 42
    fi
    for split in train dev test; do
        file="vi_vtb-ud-$split.conllu"
        fetch "$file" "https://raw.githubusercontent.com/UniversalDependencies/UD_Vietnamese-VTB/4216d3aed0fa8a11d61284df0776a8a17d7fe6aa/$file"
    done
    fetch vie_sentences_detailed.tsv.bz2 https://downloads.tatoeba.org/exports/per_language/vie/vie_sentences_detailed.tsv.bz2
    if [[ ! -s data/raw/wikisource_novels.jsonl ]]; then
        run_data fetch_novels
    fi
    run_data build_diverse --novels data/raw/wikisource_novels.jsonl --out data/vi_punct_diverse_novels
fi
fetch vi_chat.json https://huggingface.co/datasets/5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca/resolve/3a1bef5b6681fe78eeaa25a97c4da1a2a1145a9e/vi_chatalpaca_cleaned.json
if [[ " $* " != *" --no-weak "* ]]; then
    fetch naturalqa.parquet https://huggingface.co/datasets/lamhieu/naturalqa_dialogue_vi/resolve/6769021587f0be942761c750789b0eed9c91d49a/data/train-00000-of-00001.parquet
fi
run_data build_asr "$@"
