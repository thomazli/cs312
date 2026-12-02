"""Check experiment coverage and recorded budgets before calling A4 complete."""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'results'


def audit(root=ROOT):
    from .report_assignment import load
    rows, best, probes = load()
    jobs = json.loads((root / 'jobs.json').read_text())
    pending, issues = [], []
    counts = Counter()
    for job in jobs:
        folder = {'training': 'training', 'probe': 'probes', 'public': 'public'}[job['kind']]
        path = root / folder / (job['name'] + '.json')
        if not path.exists():
            pending.append(job['name'])
            continue
        counts[job['kind']] += 1
        data = json.loads(path.read_text())
        if job['kind'] == 'training':
            if data['status'] == 'error':
                issues.append(job['name'] + ': unresolved technical failure')
            elif data['status'] == 'complete':
                last = data['history'][-1] if data['history'] else {}
                if last.get('completed_steps') != 9375 or 'val_loss' not in last:
                    issues.append(job['name'] + ': missing full-budget validation')
                cfg = data['config']
                if cfg.get('batch_size') != 64:
                    issues.append(job['name'] + ': effective batch size differs from 64')
    if sum(r['source'] == 'public' for r in rows) != 105:
        issues.append('Public manifest does not contain 105 outcomes')
    expected = [p + '-' + v for p in ('d8', 'rnn') for v in
                ('half', 'ema01', 'ema09', 'uniform', 'attention', 'block2', 'block4', 'adaptivehalf')]
    expected += ['gru', 'gru-no-reset', 'gru-fixed-update', 'gru-input-update',
                 'gru-input-reset', 'gru-no-carry', 'gru-linear-candidate',
                 'gru-minimal', 'gru-normalized-minimal']
    for variant in expected:
        planned = [j for j in jobs if j['kind'] == 'training' and j['spec']['variant'] == variant]
        if len({j['spec']['lr'] for j in planned}) < 3:
            issues.append(variant + ': fewer than three planned learning rates')
    missing_probes = sorted(set(best) - set(probes))
    for variant, probe in probes.items():
        stages = probe.get('stages', {})
        if set(stages) != {'init', 'early', 'final'}:
            issues.append(variant + ': incomplete checkpoint stages')
            continue
        for stage, data in stages.items():
            for objective in ('full', 'last'):
                if not data.get(objective, {}).get('depth'):
                    issues.append(f'{variant}/{stage}/{objective}: missing depth diagnostics')
                for gradient in data.get(objective, {}).get('hidden_gradient_rms', []):
                    # A stored 1,024-token row yields 1,023 next-token inputs.
                    if len(gradient) != 1023:
                        issues.append(f'{variant}/{stage}/{objective}: incomplete temporal diagnostics')
        context = stages['final'].get('context', {})
        if any(len(context.get(f'{k}_{first}', [])) != 256
               for k in (16, 64, 256, 512) for first in (0, 1)):
            issues.append(variant + ': incomplete paired context test')
    tests = json.loads((root / 'tests.json').read_text())
    if not tests.get('passed') or tests.get('tests') != 18:
        issues.append('The 18-test preflight did not pass')
    log = (root / 'assignment4_report.log').read_text() if (root / 'assignment4_report.log').exists() else ''
    match = re.search(r'Output written on assignment4_report.pdf \((\d+) pages', log)
    pages = int(match.group(1)) if match else None
    if pages is None or pages > 20:
        issues.append('PDF absent or exceeds the 20-page limit')
    if 'Overfull \\vbox' in log:
        issues.append('PDF has vertically overflowing content')
    return dict(complete=not (pending or issues or missing_probes),
                collected=dict(counts), planned_calls=len(jobs), pending=pending,
                missing_selected_probes=missing_probes, issues=issues, pdf_pages=pages,
                passed_tests=tests.get('tests'),
                archived_attempts=len(list((root / 'attempts').glob('*.json'))))


def write_audit():
    result = audit()
    path = ROOT / 'completion.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(path)
    return result


if __name__ == '__main__':
    print(json.dumps(write_audit(), indent=2))
