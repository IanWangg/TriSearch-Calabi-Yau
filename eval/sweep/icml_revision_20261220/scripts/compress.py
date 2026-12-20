"""Compress the entire state dictionary together to reuse repeated face data."""
from pathlib import Path
import argparse, io, tarfile, zipfile


def compress(directory, target):
    with zipfile.ZipFile(directory/'certificates.zip') as z, tarfile.open(target,'w:xz',preset=6) as tar:
        for f in z.namelist():
            buf=z.read(f)
            info=tarfile.TarInfo(f)
            info.size=len(buf)
            tar.addfile(info,io.BytesIO(buf))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('target',type=Path)
    a=parser.parse_args()
    compress(a.directory,a.target)
