"""Verify downloaded V2XBench parts and reassemble the original archives."""

import argparse
import hashlib
import json
from pathlib import Path


def restore(manifest, out_dir):
    spec = json.loads(manifest.read_text())
    root = (manifest.parent.parent if manifest.parent.name == 'parts' else manifest.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for shard in spec['shards']:
        name = shard['name']
        if Path(name).name != name or not name.endswith('.tar.zst'):
            raise ValueError(f'Unexpected archive name: {name}')
        out = out_dir / name
        if out.exists():
            raise FileExistsError(out)
        temporary = out.with_suffix('.partial')
        output_hash = hashlib.sha256()
        written = 0
        try:
            with temporary.open('wb') as dst:
                for item in sorted(shard['parts'], key=lambda p: p['offset']):
                    source = (root / item['path']).resolve()
                    if not source.is_relative_to(root) or item['offset'] != written:
                        raise ValueError(f'Invalid part path or byte offset for {name}')
                    part_hash = hashlib.sha256()
                    size = 0
                    with source.open('rb') as src:
                        for block in iter(lambda: src.read(8 << 20), b''):
                            size += len(block)
                            part_hash.update(block)
                            output_hash.update(block)
                            dst.write(block)
                    if size != item['bytes'] or part_hash.hexdigest() != item['sha256']:
                        raise ValueError(f'Part integrity check failed: {source}')
                    written += size
            if written != shard['bytes'] or output_hash.hexdigest() != shard['sha256']:
                raise ValueError(f'Archive integrity check failed: {name}')
            temporary.replace(out)
        finally:
            temporary.unlink(missing_ok=True)
        print(f'{out}: verified {written} bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    restore(args.manifest, args.out_dir)


if __name__ == '__main__':
    main()
