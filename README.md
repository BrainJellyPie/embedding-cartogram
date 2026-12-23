# Embedding cartogram

Correction of the local scale of an existing two-dimensional map. Local areas on the corrected map follow the local spread of the data, and the layout of the map is retained.

```python
from cartogram import cartogram

corrected = cartogram(data, embedding)  # data: n x d array, embedding: n x 2 array
```

## Experiments

Requirements: Linux on an x86-64 processor, Python 3.13, git, gcc and g++.

```bash
pip install -r requirements.txt
bash download_data.sh   # public data sets, published code of den-SNE and DR-SNE, compilation of the C sources
bash run_all.sh         # all experiments, scores in ./results
```

| Script | Experiment |
|---|---|
| `run_all_benchmark_experiments.py` | 11 mapping methods, their cartograms and five alternative corrections on 24 data sets |
| `run_all_simulation_experiments.py` | simulated clusters with known areas |
| `run_all_scaled_class_experiments.py` | known change of the scale of one class |
| `run_all_variant_experiments.py` | variants of the method |
| `run_all_tuned_method_experiments.py` | density-aware methods with different parameter values |
| `run_all_layout_experiments.py` | displacement between maps |
| `run_all_scaling_experiments.py` | computing time and class areas for up to 70,000 images |
| `run_all_single_cell_experiments.py` | public single-cell maps, cell populations and processing of the counts |

The first lines of each script describe the arguments for a partial run, for example `python run_all_variant_experiments.py ring,phoneme`.
