#!/usr/bin/env bash
# Downloads the public data sets and the published code of den-SNE and DR-SNE, and compiles the C sources.
set -e
cd "$(dirname "$0")"
mkdir -p data third_party

get() { [ -s "data/$1" ] || curl -sSL --fail -o "data/$1" "$2"; }

SCVELO=https://raw.githubusercontent.com/theislab/scvelo_notebooks/master/data
get pancreas.h5ad $SCVELO/Pancreas/endocrinogenesis_day15.h5ad
get dentate.h5ad $SCVELO/DentateGyrus/10X43_1.h5ad
get pbmc3k.h5ad https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/example-dataset/pbmc3k.h5ad
get kang.h5ad https://huggingface.co/datasets/Nikita1113/tb-science-scrna-kang-ifnb/resolve/main/counts.h5ad
get levine13.txt https://raw.githubusercontent.com/lmweber/benchmark-data-Levine-13-dim/master/data/Levine_13dim.txt

PMLB=https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets
for d in satimage segmentation optdigits pendigits mfeat_factors letter waveform_40 mnist texture mfeat_karhunen \
         mfeat_zernike shuttle magic page_blocks spambase phoneme sleep ring; do
  get "$d.tsv.gz" "$PMLB/$d/$d.tsv.gz"
done

FASHION=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion
for part in train t10k; do
  get "fashion-$part-x.gz" "$FASHION/$part-images-idx3-ubyte.gz"
  get "fashion-$part-y.gz" "$FASHION/$part-labels-idx1-ubyte.gz"
done

[ -d third_party/densvis ] || git clone -q https://github.com/hhcho/densvis third_party/densvis
git -C third_party/densvis checkout -q d65bb31
(cd third_party/densvis/densne && g++ sptree.cpp densne.cpp densne_main.cpp -o den_sne -O2)
[ -d third_party/drsne ] || git clone -q https://github.com/maksimkazanskii/DR-SNE third_party/drsne
git -C third_party/drsne checkout -q bf3a87b

for core in drsne_core dtsne_core; do
  gcc -O3 -march=native -ffast-math -shared -fPIC -o $core.so $core.c -lm
done
