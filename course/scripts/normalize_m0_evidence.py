"""Adapt archived successful B smoke rows to C's M0 record contract, without inference.

One record represents one actual batch: batch=1 rows split per request, batch=2
keeps both requests. The source JSONL remains authoritative and is never edited.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def normalize(source, output, command, working_directory):
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = []
    for line, text in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        if not text.strip():
            continue
        row = json.loads(text)
        if row['phase'] != 'M0' or row['purpose'] != 'smoke' or row['all_ok'] is not True or row['warnings']:
            raise ValueError(f'Line {line}: only successful archived M0 rows are supported; retain failures separately')
        batch = row['batch']
        if batch not in (1, 2) or row['cache'] not in ('on', 'off'):
            raise ValueError(f'Line {line}: invalid batch/cache')
        results = row['results']
        if not results or len({r['request_id'] for r in results}) != len(results):
            raise ValueError(f'Line {line}: empty or duplicate request IDs')
        if any(r['status'] != 'ok' for r in results):
            raise ValueError(f'Line {line}: non-successful request')
        if len(results) % batch:
            raise ValueError(f'Line {line}: incomplete batch')
        meta, config = row['meta'], row['model_config']
        for offset in range(0, len(results), batch):
            group = results[offset:offset + batch]
            ids = [r['request_id'] for r in group]
            if not any(check['request_ids'] == ids for check in row['batch_checks']):
                raise ValueError(f'Line {line}: batch mapping absent in source')
            rows.append({
                'run_id': f'{source.stem}-line{line}-batch{offset // batch + 1}',
                'data_kind': 'real', 'phase': 'M0', 'purpose': 'smoke',
                'machine_id': row['machine_id'], 'core_commit': row['core_commit'],
                'implemented_by': row['implemented_by'], 'executed_by': row['executed_by'],
                'model': {'id': meta['model_id'], 'revision': meta['model_revision'],
                          'tokenizer_revision': meta['tokenizer_revision']},
                'backend': {'name': 'Transformers+PyTorch',
                            'version': json.dumps(meta['versions'], sort_keys=True)},
                'config': {'precision': row['precision'], 'cache_enabled': row['cache'] == 'on',
                           'batch_size': batch, 'max_new_tokens': row['generation_config']['max_new_tokens'],
                           'do_sample': config['do_sample']},
                'workload': {'source_id': config['prompts_path'], 'request_ids': ids},
                'command': command, 'working_directory': working_directory,
                'result': {'status': 'success',
                           'input_tokens': sum(r['prompt_tokens'] for r in group),
                           'output_tokens': sum(r['generated_tokens'] for r in group),
                           'token_scope': 'sum_of_requests_in_actual_batch',
                           'requests': group,
                           'log_path': Path(os.path.relpath(source.resolve(), output.parent.resolve())).as_posix()},
                'provenance': {'source_sha256': digest, 'source_line': line,
                               'operation': 'schema_adapter_no_model_rerun',
                               'run_id_note': 'derived batch identifier, not a new model run',
                               'timing_note': 'source elapsed_ms is diagnostic only, not E00'},
            })
    if not rows:
        raise ValueError('No records')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--original-command', required=True)
    parser.add_argument('--original-working-directory', required=True)
    args = parser.parse_args()
    records = normalize(args.source, args.out, args.original_command, args.original_working_directory)
    print(f'{len(records)} actual-batch records; no model rerun')
