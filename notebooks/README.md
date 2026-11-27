# Guided results tour

Read [the notebook](results_tour.ipynb), or download [the HTML copy](results_tour.html)
and open it in a browser. Both include figures, tables and explanations. The HTML
contains its images, hides code cells and can be read offline; source links work when it is kept
inside the downloaded repository.

The tour follows the physics questions: detection sensitivity, frequency
readout, phase and frequency evolution, sky selection, and missing observations.
A supplementary gallery collects validation, attribution maps and additional
controls. Each figure identifies its source and whether it was regenerated.

## Run the notebook

After the repository's Python environment is installed:

```bash
python -m pip install -r requirements-notebook.txt
python -m ipykernel install --user --name cw-benchmarks --display-name "CW benchmarks"
jupyter lab notebooks/results_tour.ipynb
```

Select the **CW benchmarks** kernel and run the cells in order. The default tour
displays saved figures and derives the small tables through the existing
`extended_results` functions. It uses CPU and temporary files; no weights,
detector data downloads or GPU access are required.

Set `REGENERATE_FIGURES = True` in the setup cell to run all seven saved-result
recipes and display their regenerated paper figures. Results are retained in a
new temporary directory. This redoes the packaged analyses of saved results;
training, injections, bootstrap generation and WEAVE searches are separate work.
Supplementary PDF previews remain archived displays in either mode.

The notebook and HTML are editable presentation outputs, excluded from the root
file-integrity manifest so that saving a notebook does not invalidate the
scientific data checks. Inputs, reference figures, helper code and supplementary
previews are covered by that manifest.

## Refresh the HTML and saved outputs

```bash
python notebooks/build_tour.py --execute --kernel cw-benchmarks
```

The HTML is exported from the notebook; edit the notebook to change its text.
The build uses the specified Jupyter kernel, which must contain the notebook
dependencies. For changed supplementary PDFs, add `--previews` and install the
Poppler `pdftoppm` command. Ordinary readers do not need Poppler. Preview source
hashes and rendering settings are in [assets/previews.json](assets/previews.json).

The build executes trusted repository code. Review edited cells before running
them, as with any downloaded notebook.
