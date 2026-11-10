"""Read a saved formula pool and evaluate it on a labeled Qlib interval."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.rl import build_parser
from alphagen.data.expression import Feature, FeatureType, Ref
from alphagen.utils.correlation import batch_spearmanr
from alphagen_qlib.calculator import QLibStockDataCalculator
from alphagen_qlib.stock_data import StockData, initialize_qlib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool', type=Path)
    parser.add_argument('--qlib-dir', required=True)
    parser.add_argument('--instruments', default='csi300')
    parser.add_argument('--start', default='2019-01-01')
    parser.add_argument('--end', default='2019-12-31')
    parser.add_argument('--leading-days', type=int, default=20)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    pool = json.loads(args.pool.read_text())
    expressions = [build_parser().parse(expr) for expr in pool['exprs']]
    weights = pool['weights']
    if not expressions or len(expressions) != len(weights) or not all(map(math.isfinite, weights)):
        raise ValueError('Expected a nonempty pool with one finite weight per formula')
    initialize_qlib(args.qlib_dir)
    data = StockData(args.instruments, args.start, args.end, device=torch.device(args.device),
                     label_horizon=args.leading_days)
    close = Feature(FeatureType.CLOSE)
    calculator = QLibStockDataCalculator(data, Ref(close, -args.leading_days) / close - 1)
    with torch.no_grad():
        prediction = calculator.make_ensemble_alpha(expressions, weights)
        ic = calculator.calc_pool_IC_ret(expressions, weights)
        rank_ic = batch_spearmanr(prediction, calculator.target).mean().item()
    if not all(map(math.isfinite, (ic, rank_ic))):
        raise ValueError('Non-finite validation metrics')
    metrics = {'ic': ic, 'rank_ic': rank_ic, 'sessions': data.n_days, 'factors': len(expressions)}
    args.output.write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
