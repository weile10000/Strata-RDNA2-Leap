"""R5.16 post-deployment smoke verification against a running Strata HTTP server."""
import argparse, json, re, sys, time, urllib.request
from pathlib import Path

def post(url, body=None, stream=False):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode('utf-8') if body is not None else None,
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.perf_counter()
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=120) as res:
        if not stream:
            return json.load(res), time.perf_counter() - t0
        first, chunks, reason = None, [], None
        for line in res:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            obj = json.loads(data)
            for ch in obj.get('choices', []):
                piece = ch.get('delta', {}).get('content')
                if piece:
                    if first is None:
                        first = time.perf_counter() - t0
                    chunks.append(piece)
                reason = ch.get('finish_reason') or reason
        return dict(content=''.join(chunks), finish_reason=reason, ttft_ms=(first or 0) * 1000.0), time.perf_counter() - t0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--log', type=Path, default=None)
    args = ap.parse_args()
    base = f'http://{args.host}:{args.port}/v1'

    models, _ = post(f'{base}/models')
    model_id = models['data'][0]['id']
    print(f'[OK] /v1/models -> {model_id}')

    # 1. Exact greedy arithmetic check
    r1, w1 = post(f'{base}/chat/completions', dict(
        model=model_id,
        messages=[dict(role='user', content='Compute 37 * 14 + 29. Reply with only the integer.')],
        max_tokens=32, temperature=0, reasoning_effort='none',
    ))
    ans1 = r1['choices'][0]['message']['content'].strip()
    assert '547' in ans1, f'unexpected arith answer: {ans1!r}'
    print(f'[OK] arith -> {ans1!r} ({w1:.2f}s)')

    # 2. Streaming TTFT check
    r2, w2 = post(f'{base}/chat/completions', dict(
        model=model_id,
        messages=[dict(role='user', content='List the integers 1 to 5 separated by spaces.')],
        max_tokens=32, temperature=0, reasoning_effort='none', stream=True,
    ), stream=True)
    assert r2['content'].strip() and r2['ttft_ms'] > 0, f'bad stream: {r2}'
    print(f"[OK] stream -> TTFT {r2['ttft_ms']:.1f} ms, wall {w2:.2f}s")

    # 3. Tool-calling check
    tools = [dict(type='function', function=dict(
        name='square', description='Return n*n for an integer.',
        parameters=dict(type='object', properties=dict(n=dict(type='integer')), required=['n']),
    ))]
    r3, w3 = post(f'{base}/chat/completions', dict(
        model=model_id,
        messages=[dict(role='user', content='Use the square tool to compute 37 squared.')],
        max_tokens=64, temperature=0, reasoning_effort='none', tools=tools,
    ))
    tcs = r3['choices'][0]['message'].get('tool_calls') or []
    assert len(tcs) == 1 and tcs[0]['function']['name'] == 'square' and json.loads(tcs[0]['function']['arguments']) == {'n': 37}, f'bad tool call: {tcs}'
    print(f'[OK] tool_call -> square({{"n": 37}}) ({w3:.2f}s)')

    # 4. Optional engine log health scan
    if args.log and args.log.exists():
        text = args.log.read_text(errors='replace')
        bad = re.search(r'\b[1-9]\d* bad\b|watchdog triggered|non-finite|\bNaN\b|out of memory|hipError|prog2 error', text, re.I)
        assert not bad, f'error marker in log: {bad.group(0)}'
        print(f'[OK] log scan clean ({args.log.name})')

    print('SMOKE_CHECK_PASS')

if __name__ == '__main__':
    main()
