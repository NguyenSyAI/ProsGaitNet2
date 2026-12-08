"""Download the ProsGaitNet datasets from Google Drive and verify them.

The data are not stored in this repository. Set the Google Drive links in `data/dataset_download.md`
(or pass them on the command line), then run:

    python scripts/download_data.py                       # prepared_100hz only (enough to train/evaluate)
    python scripts/download_data.py --raw                 # also the raw CSV datasets
    python scripts/download_data.py --prepared-url <link> --raw-source-url <link> --raw-target-url <link>

Requires `gdown` (pip install gdown). If Drive blocks automated download, download the files manually
into data/ and re-run with --verify-only.
"""
import argparse
import re
import zipfile
from pathlib import Path

import _common  # noqa: F401
from src.utils.config import resolve_path

LINKS_FILE = resolve_path('data/dataset_download.md')
DEFAULT_NAMES = {
    'prepared': 'prepared_100hz.zip',
    'raw_source': 'soft_label_healthy_dataset.zip',
    'raw_target': 'prosthesis_dataset.zip',
}


def links_from_markdown():
    """Read `| key | <url> |` rows from data/dataset_download.md."""
    links = {}
    if LINKS_FILE.is_file():
        for key, url in re.findall(r'\|\s*`?(prepared|raw_source|raw_target)`?\s*\|[^|]*\|\s*<?(https://[^\s|>]+)',
                                   LINKS_FILE.read_text(encoding='utf-8')):
            links[key] = url
    return links


def download(url, destination):
    try:
        import gdown
    except ImportError as error:
        raise SystemExit('Install gdown first: pip install gdown') from error
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading {url} -> {destination}', flush=True)
    result = gdown.download(url, str(destination), quiet=False, fuzzy=True)
    if result is None:
        raise SystemExit(f'Download failed: {url}\nDownload it manually to {destination} and re-run with --verify-only.')


def extract(archive, folder):
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.strip('/')]
        # Archives either contain a top-level folder with the archive's name, or the files directly.
        nested = all(n.split('/')[0] == folder.name for n in names)
        z.extractall(folder.parent if nested else folder)
    print(f'Extracted {archive.name} -> {folder}', flush=True)


def verify(prepared):
    from src.datasets import load_study_data
    from src.utils.constants import PUBLISHED_DATA_FINGERPRINTS

    data = load_study_data(prepared)
    ok = data['data_fingerprints'] == PUBLISHED_DATA_FINGERPRINTS
    print('prepared_100hz fingerprints match the paper:', ok, flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prepared-url')
    ap.add_argument('--raw-source-url')
    ap.add_argument('--raw-target-url')
    ap.add_argument('--raw', action='store_true', help='also download the raw CSV datasets')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--verify-only', action='store_true')
    args = ap.parse_args()

    data_dir = resolve_path(args.data_dir)
    links = links_from_markdown()
    links.update({k: v for k, v in dict(prepared=args.prepared_url, raw_source=args.raw_source_url,
                                        raw_target=args.raw_target_url).items() if v})
    wanted = ['prepared'] + (['raw_source', 'raw_target'] if args.raw else [])
    if not args.verify_only:
        for key in wanted:
            if key not in links or 'PASTE' in links[key]:
                raise SystemExit(f'No Google Drive link for {key}. Add it to data/dataset_download.md or pass --{key.replace("_", "-")}-url.')
            archive = data_dir / ('raw' if key.startswith('raw') else '') / DEFAULT_NAMES[key]
            if not archive.is_file():
                download(links[key], archive)
            folder = archive.with_suffix('')
            if not folder.exists():
                extract(archive, folder)
    prepared = data_dir / 'prepared_100hz'
    if not prepared.exists() and (data_dir / 'prepared_100hz.zip').is_file():
        prepared = data_dir / 'prepared_100hz.zip'
    if not verify(prepared):
        raise SystemExit('Fingerprint mismatch: the prepared data differ from the published version.')


if __name__ == '__main__':
    main()
