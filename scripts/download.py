"""Step 1: download SEC EDGAR data listed in config.yaml.   python scripts/download.py [--dry-run]"""
from _common import base_parser, cfg_from

from finvest.ingest.edgar import download

if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    download(cfg_from(a), dry_run=a.dry_run)
