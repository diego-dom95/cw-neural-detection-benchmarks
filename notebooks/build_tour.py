"""Execute the results tour and export a self-contained HTML copy."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def previews():
    destination = HERE / 'assets'
    destination.mkdir(exist_ok=True)
    records = []
    for source in sorted((ROOT / 'studies/extended_results/archive').glob('*.pdf')):
        output = destination / source.stem
        subprocess.run(['pdftoppm', '-f', '1', '-singlefile', '-scale-to', '1400',
                        '-png', str(source), str(output)], check=True)
        image = output.with_suffix('.png')
        records.append({'source': str(source.relative_to(ROOT)),
                        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                        'preview': str(image.relative_to(ROOT)),
                        'preview_sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
                        'page': 1, 'maximum_dimension_pixels': 1400})
    (destination / 'previews.json').write_text(json.dumps({
        'description': 'Raster previews of the first page of saved supplementary PDFs; no analysis rerun.',
        'figures': records}, indent=2) + '\n')


def build(execute, kernel):
    import nbformat
    from nbconvert import HTMLExporter

    path = HERE / 'results_tour.ipynb'
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    if execute:
        from nbclient import NotebookClient

        with tempfile.TemporaryDirectory(prefix='cw-tour-cache-') as cache:
            previous = {name: os.environ.get(name) for name in ('MPLCONFIGDIR', 'IPYTHONDIR')}
            os.environ.update(MPLCONFIGDIR=cache, IPYTHONDIR=cache)
            try:
                NotebookClient(notebook, timeout=600, kernel_name=kernel,
                               resources={'metadata': {'path': str(HERE)}}).execute()
            finally:
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
        for cell in notebook.cells:
            cell.metadata.pop('execution', None)
        nbformat.write(notebook, path)
    exporter = HTMLExporter(template_name='lab')
    exporter.exclude_input = True
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    exporter.require_js_url = ''
    exporter.mathjax_url = ''
    exporter.jquery_url = ''
    body, _ = exporter.from_notebook_node(notebook)
    (HERE / 'results_tour.html').write_text(body)
    print('Wrote notebooks/results_tour.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Run every cell before exporting HTML')
    parser.add_argument('--previews', action='store_true', help='Refresh PDF previews; requires pdftoppm')
    parser.add_argument('--kernel', default='python3', help='Jupyter kernel used for execution')
    arguments = parser.parse_args()
    if arguments.previews:
        previews()
    build(arguments.execute, arguments.kernel)
