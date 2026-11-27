"""Display published figures and reuse saved-result table exports."""

import csv
from html import escape
import importlib.util
from pathlib import Path
import tempfile

from IPython.display import HTML, Image, display


ROOT = Path(__file__).resolve().parents[1]
FIGURES = {
    'budget': ('extended_results', 'budget.png', 1),
    'sensitivity': ('sensitivity', 'sensitivity_primary_compact.png', 2),
    'training': ('extended_results', 'training_uncertainty_compact.png', 3),
    'coherent': ('coherent_reference', 'blind_coherent_comparison.png', 4),
    'phase': ('phase_spin', 'signal_phase_sensitivity.png', 5),
    'carrier': ('extended_results', 'frequency_transfer_combined.png', 6),
    'spindown': ('phase_spin', 'd90_spindown.png', 7),
    'profiles': ('fixed_snr', 'fixed_snr_profiles.png', 8),
    'gaps': ('extended_results', 'frozen_gap_depth_curves.png', 9),
    'adaptation': ('extended_results', 'retention_and_gap_recovery.png', 10),
    'validity': ('gap_encoding', 'gap_encoding_confirmation.png', 11),
    'sky': ('fixed_snr', 'fixed_snr_sky.png', 12),
}


def module(path, name):
    specification = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(loaded)
    return loaded


def verify():
    studies = module(ROOT / 'reproduce.py', 'tour_runner').verify(ROOT)
    print(f'Checked saved inputs and code for {len(studies)} studies.')


def figure(key, caption, results=None, width=850):
    study, filename, number = FIGURES[key]
    source = (ROOT / 'studies' / study / 'expected' if results is None else results / study) / filename
    display(Image(data=source.read_bytes(), format='png', width=width))
    origin = 'Saved reference figure' if results is None else 'Regenerated figure'
    display(HTML(f'<p><strong>Paper Figure {number}.</strong> {escape(caption)}<br>'
                 f'<small>{origin}; recipe: <code>{escape(study)}</code>.</small></p>'))


def supplement(name, caption, width=850):
    source = ROOT / 'notebooks/assets' / f'{name}.png'
    display(Image(data=source.read_bytes(), format='png', width=width))
    target = f'../studies/extended_results/archive/{name}.pdf'
    display(HTML(f'<p>{escape(caption)}<br><small>Saved supplementary figure; '
                 f'<a href="{target}">original PDF</a>. Preview rendering is recorded in '
                 '<a href="assets/previews.json">the preview index</a>.</small></p>'))


def table(rows, columns, caption, decimals=3):
    headings = ''.join(f'<th>{escape(label)}</th>' for _, label in columns)
    body = []
    for row in rows:
        values = []
        for key, _ in columns:
            value = row[key]
            if value == '':
                formatted = '—'
            else:
                try:
                    numeric = float(value)
                    formatted = (f'{numeric:.{decimals}g}' if 0 < abs(numeric) < .001
                                 else f'{numeric:,.{decimals}f}'.rstrip('0').rstrip('.'))
                except (ValueError, TypeError):
                    formatted = str(value)
            values.append(f'<td>{escape(formatted)}</td>')
        body.append('<tr>' + ''.join(values) + '</tr>')
    display(HTML('<div style="overflow-x:auto"><table><caption>' + escape(caption) +
                 '</caption><thead><tr>' + headings + '</tr></thead><tbody>' +
                 ''.join(body) + '</tbody></table></div>'))


def numerical_tables():
    exporter = module(ROOT / 'studies/extended_results/reproduce.py', 'tour_exports')
    filenames = ('table_II_primary', 'table_II_training_repetitions', 'table_III_cost',
                 'supplementary_architectures', 'generation_validation', 'demod_validation')
    with tempfile.TemporaryDirectory(prefix='cw-tour-tables-') as directory:
        output = Path(directory)
        for operation in (exporter.training, exporter.cost, exporter.validation):
            operation(output)
        tables = {}
        for name in filenames:
            with (output / f'{name}.csv').open(newline='') as handle:
                tables[name] = list(csv.DictReader(handle))
    return tables


def reproduce():
    parent = Path(tempfile.mkdtemp(prefix='cw-tour-reproduction-'))
    output = parent / 'results'
    module(ROOT / 'reproduce.py', 'tour_runner').run(ROOT, 'all', output)
    return output


