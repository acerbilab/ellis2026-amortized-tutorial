# Amortized probabilistic ML

How neural processes, simulation-based inference and tabular foundation models are the same thing.
A tutorial at the ELLIS UnConference 2026 in Paris, on 8 December 2026:
https://acerbilab.org/ellis2026-amortized-tutorial/

Luigi Acerbi, Herilalaina Rakotoarison, Katharina Eggensperger and Julia Linhart

## Notebooks

| Part | Notebook | Colab |
|---|---|---|
| 1. Neural processes and prior-data fitted networks | [`pfn_np.ipynb`](notebooks/pfn_np.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/acerbilab/ellis2026-amortized-tutorial/blob/main/notebooks/pfn_np.ipynb) |

The notebooks share `notebooks/gp.py` (the GP prior and simulator) and `notebooks/network.py` (the network
and the training loop). Each notebook trains its network on a CPU in a few minutes.

To run them on your machine:

```
git clone https://github.com/acerbilab/ellis2026-amortized-tutorial.git
cd ellis2026-amortized-tutorial/notebooks
pip install torch matplotlib ipywidgets jupyterlab
jupyter lab
```

## Website

The website is `index.html`, with `styles.css` and `images/`. `part1/` holds the code of its interactive
banner, which runs the trained network of Part 1 in the browser.
