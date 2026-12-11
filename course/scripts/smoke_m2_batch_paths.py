"""One small batch integration check and cache mechanism probe; not a benchmark."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    import psutil
    import torch
    from course.src.batching import measure_prompt_lengths
    from course.src.inference import Request, run_inference
    from course.src.model_loader import load_model
    from course.src.measurement.m2 import execute, check_loader
    from course.src.measurement.runner import measure, token_diagnostics

    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=root, text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--','course/src','course/scripts'],
                                       cwd=root, text=True).strip(), 'Commit runtime changes first'
    cfg = json.loads((root/'course/configs/m2-e04.performance.draft.json').read_bytes())
    torch.set_num_threads(cfg['torch_threads'])
    torch.manual_seed(cfg['seed'])
    model, tokenizer, metadata = load_model(cfg)
    check_loader(cfg, metadata)
    source = root/'course/benchmarks/wikitext2_performance.jsonl'
    prompts = [json.loads(line) for line in source.read_text(encoding='utf-8-sig').splitlines()]
    lengths = measure_prompt_lengths(tokenizer, [p['prompt'] for p in prompts])
    short = prompts[min(range(len(prompts)), key=lambda i:lengths[i])]
    long = prompts[max(range(len(prompts)), key=lambda i:lengths[i])]
    chosen = [dict(request_id='batch-smoke-arithmetic',prompt='计算 17 加 25，并只输出结果。'),short,long]
    expected = dict(zip([p['request_id'] for p in chosen],
                        measure_prompt_lengths(tokenizer,[p['prompt'] for p in chosen])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x',encoding='utf-8',newline='\n') as stream:
        def write(**row):
            stream.write(json.dumps(dict(code_commit=commit, formal_benchmark=False,
                purpose='batch_integration_validation_only', **row),ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush()
        write(kind='start',metadata=metadata,prompts=chosen,prompt_tokens=expected,
              source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        try:
            outputs = {}
            comparisons = []
            for label,size,order in [('reference',1,'original'),('E04',2,'original'),('E05',2,'length')]:
                local_cfg = cfg | dict(batch_size=size,order=order,max_new_tokens=16,
                                       warmup_runs=0,repeat_runs=1,use_chat_template=True)
                rows = []
                def emit(**row):
                    rows.append(row)
                    write(kind='variant_record',variant=label,record=row)
                def timed(call):
                    return measure(call,torch,psutil.Process(),torch.device(cfg['device']),.01)
                assert execute(local_cfg,chosen,model,tokenizer,run_inference,Request,timed,emit,token_diagnostics)==0
                reqs = {r['request_id']:r for r in rows if r['kind']=='request'}
                assert reqs.keys()==expected.keys()
                for rid,r in reqs.items():
                    assert r['status']=='ok' and r['prompt_tokens']==expected[rid]
                    assert len(r['b_token_diagnostics']['token_events'])==r['generated_tokens']
                batch_rows = [r for r in rows if r['kind']=='batch']
                assert [r['size'] for r in batch_rows]==([1,1,1] if size==1 else [2,1])
                plan = next(r['batch_plan'] for r in rows if r['kind']=='plan')
                wanted = list(expected) if order=='original' else sorted(expected,key=lambda rid:-expected[rid])
                assert [rid for group in plan for rid in group]==wanted
                outputs[label] = reqs
                if label != 'reference':
                    for rid,row in reqs.items():
                        ref=outputs['reference'][rid]
                        comparisons.append(dict(variant=label,request_id=rid,
                            equal=all(row[k]==ref[k] for k in ('text','generated_tokens','finish_reason'))))
            assert outputs['E04']['batch-smoke-arithmetic']['finish_reason']=='eos'
            write(kind='output_comparisons',comparisons=comparisons,
                  all_equal=all(x['equal'] for x in comparisons))
            probes = {}
            for enabled in (True,False):
                calls=[]
                def observe(module,positional,kwargs):
                    ids=kwargs.get('input_ids',positional[0] if positional else None)
                    cache=kwargs.get('cache',kwargs.get('past_key_values'))
                    calls.append(dict(input_width=int(ids.shape[-1]),use_cache=kwargs.get('use_cache'),
                                      has_cache=cache is not None,
                                      cache_length=int(cache.get_seq_length()) if cache is not None else 0))
                handle=model.register_forward_pre_hook(observe,with_kwargs=True)
                try:
                    payload=run_inference(model,tokenizer,[Request(short['request_id'],short['prompt'])],
                         cfg | dict(max_new_tokens=4,capture_events=False),cache_enabled=enabled,batch_size=1)
                    assert not payload['warnings'] and payload['results'][0].status=='ok'
                finally:
                    handle.remove()
                widths=[r['input_width'] for r in calls]
                assert len(widths)>=2
                if enabled:
                    assert all(n==1 for n in widths[1:]) and calls[-1]['has_cache']
                else:
                    assert widths==list(range(widths[0],widths[0]+len(widths)))
                    assert not any(r['has_cache'] for r in calls)
                probes[str(enabled)]=calls
            write(kind='cache_mechanism',passed=True,forward_calls=probes)
            write(kind='complete',passed=True,all_outputs_equal=all(x['equal'] for x in comparisons))
        except Exception as exc:
            write(kind='complete',passed=False,error=f'{type(exc).__name__}: {exc}')
            raise


if __name__=='__main__':
    main()
