"""Replot saved training/transfer/gap results and export numerical tables."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import runpy
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.image
import matplotlib.pyplot as plt
import numpy as np


BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parents[1]
INPUTS = BUNDLE / 'inputs'
USED = set()


def read(path):
    USED.add(str(path.relative_to(BUNDLE)))
    return json.loads(path.read_text())


def write_csv(path, rows):
    if not rows:
        raise ValueError('Empty numerical export')
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def function(filename, name, **namespace):
    functions = runpy.run_path(str(BUNDLE / 'code' / filename))
    selected = functions[name]
    selected.__globals__.update(np=np, plt=plt, **namespace)
    return selected


def check_points(report):
    for row in report['metrics']:
        if row['analysis'] == 'independent_calibration':
            if row['count'] <= 0 or row['fraction'] != row['exceedances'] / row['count']:
                raise ValueError('Metric differs from archived counts')


def training(output):
    plt.rcdefaults()
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42})

    def save_budget(figure, name):
        figure.savefig(output / f'{name}.pdf', bbox_inches='tight')
        figure.savefig(output / f'{name}.png', bbox_inches='tight', dpi=220)
        plt.close(figure)

    function('budget.py', 'budget_comparison', read_json=read, RUNS=INPUTS / 'budget',
             COLORS=['#0072B2', '#D55E00'], save=save_budget)()
    report = read(INPUTS / 'training_repetitions.json')
    figure, plotted = function('training.py', 'training_figure',
        FAMILY_NAMES={'ViT-BASE': 'vit', 'ResNet-50 frequency-max': 'resnet', 'Power': 'power'})(report)
    figure.savefig(output / 'training_uncertainty_compact.pdf')
    figure.savefig(output / 'training_uncertainty_compact.png', dpi=220)
    plt.close(figure)
    (output / 'training_curves.json').write_text(json.dumps(plotted, indent=2) + '\n')
    depth_index = [float(depth) for depth in report['depths']].index(11) + 1
    rows = []
    for label, family in report['families'].items():
        rows.append({'method': label, 'test_fap_percent': 100 * family['mean'][0],
                     'pdet_d11_percent': 100 * family['mean'][depth_index],
                     'low95_percent': 100 * family['fixed_checkpoints_nested_95'][depth_index][0],
                     'high95_percent': 100 * family['fixed_checkpoints_nested_95'][depth_index][1],
                     'run_min_percent': 100 * family['seed_min'][depth_index],
                     'run_max_percent': 100 * family['seed_max'][depth_index],
                     'run_sd_pp': 100 * family['seed_sample_sd'][depth_index] if family['n_training_seeds'] > 1 else '',
                     'training_runs': family['n_training_seeds']})
    write_csv(output / 'table_II_training_repetitions.csv', rows)
    with (ROOT / 'studies/sensitivity/inputs/all_models_comparison/metrics.csv').open(newline='') as handle:
        metrics = list(csv.DictReader(handle))
    write_csv(output / 'all_architecture_curves.csv', metrics)
    primary = []
    for label in ('ResNet-50 / global mean', 'ResNet-50 / frequency max',
                  'ViT-BASE adapter / full-band maximum', 'Fixed 10-bin band power',
                  'ResNeXt-50 / global mean', 'ConvNeXt-Tiny / global mean'):
        selected = {row['depth_or_noise']: row for row in metrics if row['model'] == label}
        for row in selected.values():
            if float(row['fraction']) != int(row['detections']) / int(row['count']):
                raise ValueError('Architecture fraction differs from counts')
        depths = sorted(float(key) for key in selected if key != 'noise')
        fractions = [float(selected[str(depth)]['fraction']) for depth in depths]
        crossings = [index for index in range(len(depths) - 1) if fractions[index] >= .9 > fractions[index + 1]]
        if len(crossings) != 1:
            raise ValueError('Require a unique sampled downward 90% crossing')
        index = crossings[0]
        primary.append({'method': label, 'test_fap_percent': 100 * float(selected['noise']['fraction']),
                        **{f'pdet_d{depth}': float(selected[str(float(depth))]['fraction']) for depth in (8, 11, 15)},
                        'd90_lower': depths[index], 'd90_upper': depths[index + 1]})
    write_csv(output / 'table_II_primary.csv', primary[:4])
    write_csv(output / 'supplementary_architectures.csv', primary[4:])


def transfer(output):
    paths = {
        'frequency-transfer/analysis/analysis.json': 20,
        'completed_20260923/analysis/f60_full/analysis.json': 60,
        'completed_20260923/analysis/f100_full/analysis.json': 100,
        'completed_20260923/analysis/f200_full/analysis.json': 200,
        'physics-f500-control/analysis/analysis.json': 500,
        'frequency-transfer/f740/analysis/analysis.json': 740,
    }

    class Inputs:
        def read(self, path):
            report = read(INPUTS / f'transfer/{paths[str(path)]}.json')
            check_points(report)
            return report

    plt.rcdefaults()
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
                         'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    figure, plotted = function('frequency.py', 'frequency_figure', OPERATIONS=Path('.'))(Inputs())
    figure.savefig(output / 'frequency_transfer_combined.pdf', dpi=220, bbox_inches='tight')
    figure.savefig(output / 'frequency_transfer_combined.png', dpi=220, bbox_inches='tight')
    plt.close(figure)
    (output / 'carrier_points.json').write_text(json.dumps(plotted, indent=2) + '\n')


def gaps(output):
    plt.rcdefaults()
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    comparison = read(INPUTS / 'transfer/comparison.json')
    reports = [read(INPUTS / 'transfer/500.json'), read(INPUTS / 'gaps/contiguous.json'),
               read(INPUTS / 'gaps/periodic.json')]
    for report in reports:
        check_points(report)
    depths = np.asarray(comparison['depths'])
    labels = ['Full duty', 'Contiguous gap: 50% live', 'Distributed gaps: 50% live']
    colors = ['#444444', '#0072B2', '#D55E00']
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for model_index, model in enumerate(['ViT-BASE', 'ResNet-50']):
        axis = axes[0, model_index]
        for report, label, color in zip(reports, labels, colors):
            point = np.asarray(report['bootstrap']['point'])[model_index, 1:]
            bounds = np.asarray(report['bootstrap']['model_nested_95'])[model_index, 1:]
            axis.plot(depths, point, 'o-', ms=3, color=color, label=label)
            axis.fill_between(depths, bounds[:, 0], bounds[:, 1], color=color, alpha=.1)
        axis.axhline(.9, color='.5', ls=':')
        axis.set(ylim=(-.02, 1.02), xlabel=r'Sensitivity depth $D$ [Hz$^{-1/2}$]',
                 ylabel='Detection probability', title=model, xlim=(3, 40))
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
        axis = axes[1, model_index]
        for mask, label, color in zip(('contiguous', 'periodic'), labels[1:], colors[1:]):
            result = comparison['differences_from_full500'][f'f500_{mask}_50']
            axis.plot(depths, 100 * np.asarray(result['point'])[model_index, 1:], 'o-', ms=3, color=color, label=label)
            axis.fill_between(depths, 100 * np.asarray(result['low'])[model_index, 1:],
                              100 * np.asarray(result['high'])[model_index, 1:], color=color, alpha=.15)
        axis.axhline(0, color='.5')
        axis.set(xlim=(3, 40), ylabel='Change from full duty\n[percentage points]',
                 xlabel=r'Sensitivity depth $D$ [Hz$^{-1/2}$]')
        axis.grid(alpha=.2)
    figure.suptitle('500-Hz recovery with missing SFTs', fontsize=14)
    figure.text(.5, .015, 'Same strain depth; 4.667-day span; masked cases retain 2.333 live days per detector.\nSeparate nominal 1% calibrations; pointwise 95% intervals. Loss includes reduced physical exposure.',
                ha='center', va='bottom', fontsize=9)
    figure.tight_layout(rect=(0, .11, 1, .93))
    for suffix in ('pdf', 'png'):
        figure.savefig(output / f'frozen_gap_depth_curves.{suffix}', dpi=190)
    plt.close(figure)


def retention(output):
    plt.rcdefaults()
    reference = read(INPUTS / 'retention/references-full.json')
    reference_points = np.array(reference['point'])
    depths = reference['depths']
    full = [read(INPUTS / f'retention/retention-r{repeat}.json') for repeat in range(3)]
    gaps_data = [read(INPUTS / f'retention/gaps-r{repeat}.json') for repeat in range(3)]
    if any(summary['depths'] != depths for summary in full + gaps_data):
        raise ValueError('Retention depth grids differ')
    colors = ['#666666', '#cf8733', '#007c91', '#8b5aa3']
    labels = ['Complete-data continuation', 'Gap augmentation', 'Gap augmentation + token masking', 'Original ViT']
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.1), sharex=True, sharey=True, constrained_layout=True)
    for repeat in range(3):
        for mask_index, summaries in enumerate([full, gaps_data]):
            axis = axes[mask_index, repeat]
            for arm_index in range(3):
                axis.plot(depths, summaries[repeat]['point'][arm_index][1:], '.-',
                          color=colors[arm_index], label=labels[arm_index])
            if mask_index == 0:
                axis.plot(depths, reference_points[repeat, 1:], '--', color=colors[3], label=labels[3])
            axis.axhline(.9, color='gray', linestyle=':', linewidth=.8)
            axis.set(xlim=(3, 20), ylim=(0, 1.02), title=f'Initialization {repeat + 1}')
            axis.grid(alpha=.2)
            if repeat == 0:
                axis.set_ylabel(('Complete data' if mask_index == 0 else '50% block gaps') + '\nDetection probability')
            if mask_index == 1:
                axis.set_xlabel(r'Sensitivity depth [Hz$^{-1/2}$]')
    axes[0, 0].legend(fontsize=7)
    figure.suptitle('Recovery at a separately calibrated nominal 1% false-alarm probability')
    for extension in ('pdf', 'png'):
        figure.savefig(output / f'retention_and_gap_recovery.{extension}', dpi=180)
    plt.close(figure)
    combined = read(INPUTS / 'retention/combined.json')
    rows = []
    for row in combined['rows']:
        flat = {key: value for key, value in row.items() if not isinstance(value, dict)}
        for reference_name in ('versus_original', 'versus_complete'):
            flat[reference_name + '_difference_pp'] = row[reference_name]['difference_pp']
            flat[reference_name + '_low95_pp'], flat[reference_name + '_high95_pp'] = row[reference_name]['interval_pp']
        rows.append(flat)
    write_csv(output / 'retention_contrasts.csv', rows)


def cost(output):
    with (INPUTS / 'cost/timings.csv').open(newline='') as handle:
        timings = list(csv.DictReader(handle))
    rows = []
    configurations = [('Ten-bin power', None, None, 'band_power'),
                      ('ResNet-50, global mean', 'resnet_mean', 47540609, None),
                      ('ResNet-50, frequency max', 'resnet_max', 47540609, 'resnet50_frequency_max'),
                      ('ViT-BASE', 'vit', 5550721, 'vit_base'),
                      ('Supplied-parameter 2F', None, None, 'supplied_parameter_2F'),
                      ('Blind WEAVE', None, None, 'official_WEAVE_archived')]
    for label, key, parameters, method in configurations:
        status = read(INPUTS / f'cost/{key}.json') if key else None
        if status and (status['status'] != 'complete' or status['examples_seen'] != 1000000):
            raise ValueError('Incomplete training cost record')
        selected = [row for row in timings if row['method'] == method and row['batch_size'] == '1'
                    and row['condition'] in ('noise', 'fixed_noise')]
        if method and len(selected) != 1:
            raise ValueError('Timing row is missing or ambiguous')
        rows.append({'method': label, 'parameters': parameters or '',
                     'selected_examples': status['best_step'] * 32 if status else '',
                     'training_gpu_hours': status['gpu_hours'] if status else '',
                     'inference_seconds': float(selected[0]['amortized_seconds_per_search']) if selected else '',
                     'timing_scope': 'Full bank including SFT I/O' if key is None and method == 'official_WEAVE_archived' else 'Warmed GPU-resident batch one' if method else 'Not measured'})
    write_csv(output / 'table_III_cost.csv', rows)


def validation(output):
    report = read(INPUTS / 'validation/demod.json')
    if not report['passed'] or report['arguments']['response_backend'] != 'lal':
        raise ValueError('Require the passing LAL-response comparison')
    calculated = []
    for case in report['cases']:
        reference = np.asarray(case['lal_demod_generic'])
        candidate = np.asarray(case['pytorch_demod'])
        np.testing.assert_array_equal(candidate, case['pytorch_allsky'])
        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise ValueError('Nonfinite validation score')
        errors = candidate - reference
        if np.any(np.abs(errors) > report['arguments']['atol'] + report['arguments']['rtol'] * np.abs(reference)):
            raise ValueError('Saved parity scores exceed their recorded tolerance')
        calculated.extend(zip(reference.tolist(), candidate.tolist(),
                              (errors / np.maximum(1, np.abs(reference))).tolist()))
    with (INPUTS / 'validation/demod_points.csv').open(newline='') as handle:
        recorded = list(csv.DictReader(handle))
    if len(recorded) != len(calculated) or len(calculated) != 120:
        raise ValueError('Expected 120 identical-SFT template comparisons')
    np.testing.assert_array_equal(calculated, [[float(row[key]) for key in
        ('lal_two_f', 'pytorch_two_f', 'scaled_residual')] for row in recorded])
    rows = []
    for device in ('cpu', 'gpu'):
        generation = read(INPUTS / f'validation/generation_{device}.json')
        metrics = [metric for case in generation['cases'] for metric in case['metrics']]
        if not generation['passed'] or not metrics or not all(metric['passed'] for metric in metrics):
            raise ValueError('Generation validation contains failed cases')
        rows.append({'device': device, 'cases': len(generation['cases']), 'detector_network_comparisons': len(metrics),
                     'maximum_unfitted_relative_l2': max(metric['relative_l2_without_fit'] for metric in metrics),
                     'minimum_normalized_match': min(metric['match'] for metric in metrics)})
    write_csv(output / 'generation_validation.csv', rows)
    write_csv(output / 'demod_validation.csv', recorded)


def reproduce(output):
    if not __debug__:
        raise RuntimeError('Run without Python optimization')
    output = output.resolve()
    if output.exists() or output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
        raise ValueError('Choose a new output directory outside the repository')
    specification = importlib.util.spec_from_file_location('companion', ROOT / 'reproduce.py')
    runner = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(runner)
    runner.verify(ROOT)
    output.mkdir(parents=True)
    for operation in (training, transfer, gaps, retention, cost, validation):
        operation(output)
    checked = []
    for expected in sorted((BUNDLE / 'expected').glob('*.png')):
        np.testing.assert_array_equal(matplotlib.image.imread(expected),
                                      matplotlib.image.imread(output / expected.name), err_msg=expected.name)
        checked.append(expected.name)
    runner.verify(ROOT)
    report = {'status': 'summary_plot_reproduced', 'png_pixels_identical': checked,
              'scope': 'Five figures replotted and numerical tables derived from saved summaries. Archived intervals are reused; no bootstrap, inference, simulation, LALSuite validation or timing rerun.',
              'versions': {'python': sys.version, 'numpy': np.__version__, 'matplotlib': matplotlib.__version__},
              'bundle_manifest_sha256': runner.digest(ROOT / 'MANIFEST.json'),
              'json_inputs_used': sorted(USED),
              'outputs_sha256': {path.name: runner.digest(path) for path in output.iterdir() if path.is_file()}}
    (output / 'REPRODUCTION.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    reproduce(parser.parse_args().output)
