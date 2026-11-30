"""Export this repository's frozen PLAN10 pool using native expressions."""
import json
from alphax_benchmark.plan10_export import main


def load_pool(path):
    raw = json.loads(path.read_text())
    from scripts.rl import build_parser
    parser = build_parser()
    return raw['exprs'], [parser.parse(s) for s in raw['exprs']]


if __name__ == '__main__':
    main(load_pool)
