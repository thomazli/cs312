"""Snapshot the published A6 measurements as a subpart-indexed CSV and PDF."""
import csv
from pathlib import Path
import numpy as np
from .study_overview import OUT, REF, data, build
from .analysis import chunk_bootstrap
from pypdf import PdfReader, PdfWriter


def export():
    overview = build()
    entries = []
    fields = ['subpart', 'source', 'group', 'id', 'depth', 'parameters', 'epochs',
              'lr', 'wd', 'batch', 'seed', 'members', 'validation_nll', 'training_flops']

    def collect(part, source, group, rows):
        for row in rows:
            entries.append({**row, 'subpart': part, 'source': source, 'group': group})

    for part, source in [('1(a)', 'parameter_scaling'), ('2(a)(i)', 'lr_wd_runs'),
                         ('2(a)(ii)', 'wd_tuning'), ('3(b)', 'batch_scaling')]:
        collect(part, source, 'reference', data(source)['runs'])
    for group, rows in data('schedules')['runs'].items():
        collect('3(a)', 'schedules', group, rows)
    curves = data('ensemble_curves')['groups']['e32_p0']['ensemble_validation_nll']
    with np.load(REF / 'ensemble_chunks.npz') as archive:
        chunks = archive['e32_p0']
        np.testing.assert_allclose(curves, chunks.mean(axis=1), atol=1e-6)
        paired = chunk_bootstrap(chunks)
    collect('2(b)(ii)', 'ensemble_curves', 'subset mean',
            [{'members': k, 'validation_nll': loss} for k, loss in enumerate(curves, 1)])
    with (OUT / 'reference_results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(entries)
    # Only include pages reporting observed outcomes. The overview preserves the full plan.
    writer = PdfWriter()
    pages = PdfReader(overview).pages
    for index in (1, 2, 3, 4):
        writer.add_page(pages[index])
    with (OUT / 'reference_results.pdf').open('wb') as handle:
        writer.write(handle)
    print(len(entries), 'reference records. K=1 minus K=5 paired 95% interval:',
          np.quantile(paired[0] - paired[-1], [.025,.975]))


if __name__ == '__main__':
    export()
