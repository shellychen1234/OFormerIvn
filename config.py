"""Shared path configuration.

The annotation files in 0-split_files/ store absolute paths rooted at
/data/cxy (the original training server). They are remapped onto a data
root that defaults to the current directory (./). Set the OFORMER_DATA_ROOT
environment variable, or pass --data_url to train_L1.py, to override it.
"""
import os

DEFAULT_DATA_ROOT = './'
DATA_ROOT = os.environ.get('OFORMER_DATA_ROOT', DEFAULT_DATA_ROOT)


def resolve_data_path(path, data_root=None):
    """Resolve a path read from an annotation file against data_root.

    Paths starting with the legacy prefix (/data/cxy/...) are mapped onto
    data_root by replacing that prefix. Other absolute paths are returned
    unchanged. Relative paths are joined under data_root.
    """
    root = (data_root or DATA_ROOT).rstrip('/\\')
    if not root:
        return path
    p = path.replace('\\', '/')
    legacy = '/data/cxy/'
    idx = p.find(legacy)
    if idx != -1 and (idx == 0 or (idx == 2 and p[1] == ':')):
        rel = p[idx + len(legacy):]
        return os.path.join(root, *[part for part in rel.split('/') if part])
    if os.path.isabs(path) or (len(path) > 1 and path[1] == ':'):
        return path
    return os.path.join(root, *[part for part in p.split('/') if part])
