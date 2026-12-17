"""Two supervised word + character controls. Run after train/replay.py build."""
from pathlib import Path
import argparse
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def classify(train, test):
    fit, held = sorted(train), sorted(test)
    encoder = FeatureUnion([
        (name, TfidfVectorizer(analyzer=name, ngram_range=n, norm='l2'))
        for name, n in [('word', (1, 2)), ('char_wb', (3, 5))]
    ])
    x = normalize(encoder.fit_transform([train[k]['text'] for k in fit]))
    y = np.array([train[k]['y'] for k in fit])
    z = normalize(encoder.transform([test[k]['text'] for k in held]))
    model = LogisticRegression(solver='lbfgs', C=1, class_weight='balanced',
                               max_iter=1000, tol=1e-7, random_state=0).fit(x, y)
    assert np.all(model.n_iter_ < model.max_iter)
    scores = np.round(model.decision_function(z), 12)
    ties = (scores == scores.max(1, keepdims=True)).sum(1) > 1
    return dict(zip(held, np.where(ties, -1, scores.argmax(1))))


def run(data):
    train, test, truth = [json.loads((data / (n + '.json')).read_bytes())
                          for n in ['train', 'confirm', 'confirm_truth']]
    assert len(train) == 768 and test.keys() == truth.keys() and len(test) == 1600
    assert not train.keys() & test.keys()
    def subset(d, task):
        return {k: v for k, v in d.items() if v['task'] == task}
    with threadpool_limits(limits=1):
        mixed = classify(train, test)
        separate = {k: p for task in 'ab'
                    for k, p in classify(subset(train, task), subset(test, task)).items()}
    result = {}
    for condition, pred in [('pooled', mixed), ('separate', separate)]:
        result[condition] = {}
        for task in 'ab':
            cases = subset(truth, task)
            hits = int(sum(pred[k] == r['y'] for k, r in cases.items()))
            result[condition][task] = dict(hits=hits, n=len(cases), accuracy=hits/len(cases))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path.home()/'acquired-routing-work'/'data')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    results = run(args.data)
    if args.verify:
        assert results == json.loads(Path(__file__).with_name('lexical.json').read_bytes())
    print(json.dumps(results, indent=2))
