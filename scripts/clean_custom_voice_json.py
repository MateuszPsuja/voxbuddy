#!/usr/bin/env python3
"""
Cleanup script: remove sidecar JSON files from asset/custom_voices.

Usage:
  python scripts/clean_custom_voice_json.py --dry-run
  python scripts/clean_custom_voice_json.py --delete
"""
import argparse
import os
import shutil

from config.app_paths import get_app_base_dir


def find_json_files(custom_dir):
    out = []
    if not os.path.isdir(custom_dir):
        return out
    for fn in os.listdir(custom_dir):
        if fn.lower().endswith('.json'):
            out.append(os.path.join(custom_dir, fn))
    return sorted(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Show which files would be deleted')
    parser.add_argument('--delete', action='store_true', help='Permanently delete found JSON files')
    args = parser.parse_args()

    base = get_app_base_dir()
    custom_dir = os.path.join(base, 'asset', 'custom_voices')

    files = find_json_files(custom_dir)
    if not files:
        print('No sidecar JSON files found in', custom_dir)
        return

    print(f'Found {len(files)} JSON file(s) in {custom_dir}:')
    for f in files:
        print(' -', f)

    if args.dry_run:
        print('\nDry run requested; no files were modified.')
        return

    if args.delete:
        for f in files:
            try:
                os.remove(f)
                print('Deleted', f)
            except Exception as e:
                print('Failed to delete', f, e)
        print('Deletion complete.')
        return

    print('\nNo action taken. Use --dry-run to preview or --delete to remove files.')


if __name__ == '__main__':
    main()
