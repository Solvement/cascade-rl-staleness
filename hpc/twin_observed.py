"""Read-only supplement to twin_check. Report observable differences without text or token IDs."""
import hashlib
import json
from pathlib import Path


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(root, arm):
    first = 9 if arm == 'Resume-8' else 1
    pair = [root/'Full-1', root/arm]
    left, right = [rows(p/'metrics.jsonl') for p in pair]
    la, ra = [rows(p/'reward_samples.jsonl') for p in pair]
    if (len(left), len(right), len(la), len(ra)) != (16, 16, 1024, 1024):
        raise ValueError('Incomplete arms')
    result = []
    for step in range(first, 17):
        a, b = left[step-1], right[step-1]
        if a.keys() != b.keys() or a['step'] != step or b['step'] != step:
            raise ValueError('Different metric schemas or misaligned steps')
        perf = ('memory', 'seconds', 'per_second')
        diff = sorted(k for k in a if not any(tag in k for tag in perf) and a[k] != b[k])
        q, r = [rows(p/f'requests-{step}.jsonl') for p in pair]
        if len(q) != len(r) or len(q) != 64:
            raise ValueError('Incomplete requests')
        first_token = None
        changed, reward, replay, prompt, seeds, flags = 0, 0, 0, 0, 0, 0
        for j, (u, v) in enumerate(zip(q, r)):
            i = (step-1)*64+j
            x, y = la[i], ra[i]
            if any(row['exposure_id'] != i for row in (x, y, u, v)):
                raise ValueError('Exposure ID mismatch')
            if x['group_id'] != y['group_id'] or x['group_id'] != i//8:
                raise ValueError('Group ID mismatch')
            prompt += (u['prompt_sha256'] != v['prompt_sha256']
                       or x['prompt'] != y['prompt'] or x['target'] != y['target'])
            seeds += u['request_seed'] != v['request_seed']
            flags += u['truncated'] != v['truncated']
            reward += x['reward'] != y['reward']
            replay += x['completion'] == y['completion'] and x['reward'] != y['reward']
            s, t = u['token_ids'], v['token_ids']
            if s != t:
                changed += 1
                if first_token is None:
                    j0 = next((n for n, (l, h) in enumerate(zip(s, t)) if l != h), min(len(s), len(t)))
                    first_token = [i, j0]
        result.append(dict(step=step, metrics=diff, tokens=changed, reward=reward, flags=flags,
                           same_text_different_reward=replay, prompt=prompt, seeds=seeds, first=first_token))
    return result


if __name__ == '__main__':
    import sys
    base = Path(sys.argv[1])
    result = {a: compare(base, a) for a in ('Full-2', 'Resume-8')}
    result['sha256'] = {str(p.relative_to(base)): digest(p) for p in sorted(base.glob('*/*'))
                        if p.is_file() and p.suffix in ('.json', '.jsonl', '.sha256')}
    result['comparison_sha256'] = digest(base/'comparison.json')
    print(json.dumps(result, sort_keys=True))
