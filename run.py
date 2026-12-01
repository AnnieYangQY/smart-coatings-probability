"""Train on an NPZ archive and predict on a second archive, or run development CV."""
import argparse
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from model import CoatingClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True, help='NPZ with X and y')
    parser.add_argument('--test', help='NPZ with X and id, for prediction')
    parser.add_argument('--output', default='predictions.csv')
    parser.add_argument('--cv', action='store_true', help='reproduce development split and five-fold evaluation')
    args = parser.parse_args()
    with np.load(args.train, allow_pickle=False) as archive:
        X, y = archive['X'], archive['y'].astype(int)
    if args.cv:
        dev, _ = next(StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=4602).split(X, y))
        dev = np.sort(dev)
        Xd, yd = X[dev], y[dev]
        oof = np.empty(len(dev))
        for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=4602).split(Xd, yd), 1):
            oof[va] = CoatingClassifier().fit(Xd[tr], yd[tr]).predict_proba(Xd[va])
            print(f'fold {fold}: log loss {log_loss(yd[va], oof[va]):.4f}', flush=True)
        print(f'OOF log loss: {log_loss(yd, oof):.4f}; AUC: {roc_auc_score(yd, oof):.4f}')
    elif args.test:
        with np.load(args.test, allow_pickle=False) as archive:
            Xt, ids = archive['X'], archive['id']
        probs = CoatingClassifier().fit(X, y).predict_proba(Xt)
        import csv
        with open(args.output, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'target'])
            writer.writerows(zip(ids, probs))
        print(f'Wrote {len(probs)} predictions to {args.output}')
    else:
        parser.error('Choose --cv or provide --test')


if __name__ == '__main__':
    main()
