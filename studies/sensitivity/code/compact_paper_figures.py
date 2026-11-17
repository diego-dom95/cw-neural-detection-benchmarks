"""Compact manuscript displays from verified saved curves and attribution maps."""

import hashlib
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import make_figures
from focused_narrative_figures import PRIMARY


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPER = HERE.parent / 'overleaf_sync'
REVIEW = HERE.parent / 'overleaf_sync_review/compact_figures'
FAMILY_NAMES = {'ViT-BASE': 'vit', 'ResNet-50 frequency-max': 'resnet', 'Power': 'power'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_figure(result):
    depths = np.asarray(result['depths'], dtype=float)
    points = np.asarray(result['point'])
    figure, axes = plt.subplots(1, 2, figsize=(7.05, 2.55), sharex=True, sharey=True)
    recorded = {}
    for (label, family), color in zip(result['families'].items(), ['#0072B2', '#D55E00', '#009E73']):
        indices = [index for index, entry in enumerate(result['entries'])
                   if entry['family'] == FAMILY_NAMES[label]]
        assert len(indices) == (1 if label == 'Power' else family['n_training_seeds'])
        mean = np.asarray(family['mean'])[1:]
        individual = points[indices, 1:]
        np.testing.assert_allclose(mean, individual.mean(axis=0), rtol=0, atol=1e-15)
        bounds = np.asarray([family['seed_min'], family['seed_max']]).T[1:]
        interval = np.asarray(family['fixed_checkpoints_nested_95'])[1:]
        np.testing.assert_array_equal(bounds[:, 0], individual.min(axis=0))
        np.testing.assert_array_equal(bounds[:, 1], individual.max(axis=0))
        if len(indices) > 1:
            for values in individual:
                axes[0].plot(depths, values, color=color, alpha=.45, linewidth=.65)
            axes[0].fill_between(depths, bounds[:, 0], bounds[:, 1], color=color, alpha=.14, linewidth=0)
        for axis in axes:
            axis.plot(depths, mean, '.-', color=color, label=label, linewidth=1.2, markersize=3)
        axes[1].fill_between(depths, interval[:, 0], interval[:, 1], color=color, alpha=.16, linewidth=0)
        recorded[label] = dict(mean=mean.tolist(), individual=individual.tolist(),
                               range=bounds.tolist(), sampling_interval=interval.tolist())
    for axis in axes:
        axis.set(xlim=(7, 15), ylim=(.42, 1.015), xticks=[7, 9, 11, 13, 15],
                 xlabel=r'Sensitivity depth $D$ [Hz$^{-1/2}$]')
        axis.axhline(.9, color='.45', linestyle=':', linewidth=.7)
        axis.grid(alpha=.18)
    axes[0].set(ylabel=r'Detection probability $p_{\rm det}$',
                title='(a) Variation across three training runs')
    axes[1].set_title('(b) Calibration and test uncertainty (95%)')
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=7)
    figure.subplots_adjust(left=.085, right=.99, top=.89, bottom=.29, wspace=.10)
    return figure, dict(depths=depths.tolist(), families=recorded, displayed_depth_range=[7, 15])


def crop_mask(arrays, lower_track, upper_track, padding):
    frequency = arrays['frequency_hz'].numpy()
    spacing = float(frequency[1] - frequency[0])
    return (frequency >= lower_track - padding * spacing) & (frequency <= upper_track + padding * spacing)


def crop_report(cases):
    lower = min(float(case['arrays']['track_hz'].min()) for case in cases.values())
    upper = max(float(case['arrays']['track_hz'].max()) for case in cases.values())
    report = {}
    for depth, case in cases.items():
        maps = case['maps']['trained'].numpy()
        absolute = np.abs(maps)
        report[depth] = {}
        for padding in [4, 8]:
            selected = crop_mask(case['arrays'], lower, upper, padding)
            outside = absolute[:, :, ~selected].sum(axis=(1, 2)) / absolute.sum(axis=(1, 2))
            report[depth][str(padding)] = dict(bins=int(selected.sum()), outside_fraction=outside.tolist())
    return (lower, upper), report


def attribution_figure(case, bounds):
    arrays = case['arrays']
    frequency = arrays['frequency_hz'].numpy()
    hours = arrays['time_hours'].numpy()
    track = arrays['track_hz'].numpy()
    selected = crop_mask(arrays, *bounds, padding=8)
    amplitude = arrays['power'].sqrt().numpy()
    attribution = case['maps']['trained'].numpy()
    spacing = float(frequency[1] - frequency[0])
    time_step = float(hours[1] - hours[0])
    extent = (hours[0] - time_step / 2, hours[-1] + time_step / 2,
              (frequency[selected][0] - spacing / 2 - 500) * 1000,
              (frequency[selected][-1] + spacing / 2 - 500) * 1000)
    amplitude_limit = float(amplitude.max())
    attribution_limit = max(float(np.abs(attribution).max()), 1e-12)
    figure, axes = plt.subplots(2, 2, figsize=(3.4, 2.85), sharex=True, sharey=True)
    artists = []
    for detector, row in enumerate(axes):
        for column, axis in enumerate(row):
            values = amplitude if column == 0 else attribution
            artist = axis.imshow(values[detector][:, selected].T, origin='lower',
                                 aspect='auto', extent=extent, interpolation='nearest', rasterized=True,
                                 cmap='viridis' if column == 0 else 'RdBu_r',
                                 vmin=0 if column == 0 else -attribution_limit,
                                 vmax=amplitude_limit if column == 0 else attribution_limit)
            if column == 1:
                axis.plot(hours, (track[detector] - 500) * 1000, 'k--', linewidth=.45)
            axis.set(xlim=extent[:2], ylim=extent[2:], xticks=[0, 48, 96], yticks=[46, 50, 54])
            axis.tick_params(labelsize=7, pad=2)
            if detector == 1:
                axis.set_xlabel('Time [h]', fontsize=7, labelpad=2)
                artists.append(artist)
            if column == 0:
                axis.set_ylabel(f'{("H1", "L1")[detector]}: frequency\n−500 Hz [mHz]', fontsize=7, labelpad=3)
    axes[0, 0].set_title('SFT amplitude', fontsize=8, pad=4)
    axes[0, 1].set_title('Signed attribution', fontsize=8, pad=4)
    figure.subplots_adjust(left=.19, right=.99, top=.92, bottom=.34, hspace=.14, wspace=.10)
    for column, artist in enumerate(artists):
        position = axes[1, column].get_position()
        color_axis = figure.add_axes([position.x0, .115, position.width, .032])
        colorbar = figure.colorbar(artist, cax=color_axis, orientation='horizontal')
        colorbar.ax.tick_params(labelsize=6.5, pad=1)
        colorbar.set_label(r'$|z|$' if column == 0 else 'Score contribution', fontsize=7, labelpad=2)
    values = dict(frequency_limits_mhz=list(extent[2:]), padding_bins=8,
                  plotted_frequency_bins=int(selected.sum()), amplitude_limit=amplitude_limit,
                  attribution_limit=attribution_limit,
                  scales='Full-array maxima, shared across detectors separately at each depth; unchanged from old figures.')
    return figure, values


def save(figure, name):
    figure.savefig(REVIEW / f'{name}.pdf')
    figure.savefig(REVIEW / f'{name}.png', dpi=220)
    plt.close(figure)
    shutil.copy2(REVIEW / f'{name}.pdf', PAPER / 'figures' / f'{name}.pdf')


def main():
    torch.set_num_threads(2)
    REVIEW.mkdir(exist_ok=True)
    expected = json.loads((HERE / 'editorial_figure_provenance.json').read_text())['source_sha256']
    for name, fingerprint in expected.items():
        assert digest(ROOT / name) == fingerprint, name
    source = ROOT / 'DL_detectors/reports/phase7_three_seed_v1/summary.json'
    result = json.loads(source.read_text())
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42})
    figure, training = training_figure(result)
    save(figure, 'training_uncertainty_compact')
    cases = {str(depth): torch.load(HERE / f'attribution_final/seed971301_d{depth}/maps.pt',
                                   map_location='cpu', weights_only=True) for depth in [5, 9]}
    bounds, crops = crop_report(cases)
    attribution = {}
    for depth, label in [('5', 'loud'), ('9', 'weak')]:
        figure, attribution[depth] = attribution_figure(cases[depth], bounds)
        save(figure, f'attribution_{label}_compact')
    def compact_save(figure, name):
        figure.set_size_inches(7.05, 2.35)
        figure.tight_layout(pad=.35)
        save(figure, name)
    make_figures.SOURCES.clear()
    with patch.object(make_figures, 'HERE', REVIEW), patch.object(make_figures, 'save', compact_save):
        make_figures.architecture_comparison(PRIMARY, 'sensitivity_primary_compact', 'primary_rows_check.tex')
    assert (REVIEW / 'primary_rows_check.tex').read_bytes() == (PAPER / 'primary_results_table.tex').read_bytes()
    original_sources = json.loads((HERE / 'figure_provenance.json').read_text())
    for name, fingerprint in make_figures.SOURCES.items():
        assert original_sources[name] == fingerprint, name
    expected.update(make_figures.SOURCES)
    for name, fingerprint in expected.items():
        assert digest(ROOT / name) == fingerprint, name
    names = ['training_uncertainty_compact', 'attribution_loud_compact',
             'attribution_weak_compact', 'sensitivity_primary_compact']
    receipt = dict(source_sha256=expected, training=training, crop_comparison=crops,
                   attribution=attribution, chosen_padding_bins=8,
                   crop_decision='Keep wider context; four-bin padding removes additional absolute attribution.',
                   output_sha256={name + '.pdf': digest(PAPER / 'figures' / f'{name}.pdf') for name in names})
    (REVIEW / 'figure_provenance.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(dict(crops=crops, attribution=attribution), indent=2))


if __name__ == '__main__':
    main()
