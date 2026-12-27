"""AR 11158 hourly Bz, nominal TAI. Fetch only ZIP members and cache verified ranges."""
from datetime import timedelta
import os
import argparse
import time
import zipfile
import zlib

from fetch_noaa11158 import DATA, REFERENCE, STEM, RangeFile, ARCHIVE_SIZE


class Cached(RangeFile):
    @staticmethod
    def request_range(bounds):
        a, b = bounds
        path = DATA / 'ranges' / f'{a}-{b}'
        if not path.exists() or path.stat().st_size != b-a:
            raw = RangeFile.request_range(bounds)
            part = path.with_suffix(f'.{os.getpid()}.partial')
            part.write_bytes(raw)
            part.replace(path)
        return path.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hours', type=int, default=48)
    parser.add_argument('--minimum', type=int, default=0)
    args = parser.parse_args()
    dest = DATA / 'magnetic'
    dest.mkdir(exist_ok=True, parents=True)
    (DATA / 'ranges').mkdir(exist_ok=True)
    pending = [f'{REFERENCE-timedelta(hours=i):%Y%m%d_%H%M%S}_TAI_Bz.fits'
               for i in range(args.hours, args.minimum-1, -1)]
    for attempt in range(4):
        try:
            with Cached() as source, zipfile.ZipFile(source) as archive:
                for name in pending.copy():
                    try:
                        entry = archive.getinfo(f'{STEM}/{name}')
                    except KeyError:
                        print('Absent in archive', name)
                        pending.remove(name)
                        continue
                    path = dest / name
                    if not path.exists() or zlib.crc32(path.read_bytes()) != entry.CRC:
                        end = min(entry.header_offset + 542 + len(entry.filename.encode())
                                  + entry.compress_size, ARCHIVE_SIZE)
                        print('Request', name, entry.compress_size)
                        try:
                            source.prefetch(entry.header_offset, end)
                            raw = archive.read(entry)
                        except (OSError, zipfile.BadZipFile) as exc:
                            print('Deferred', name, exc)
                            continue
                        tmp = path.with_suffix(f'.{os.getpid()}.partial')
                        tmp.write_bytes(raw)
                        tmp.replace(path)
                    pending.remove(name)
                    print('CRC OK', name, 'pending', len(pending))
            if not pending:
                return
        except OSError as exc:
            print('Retry', exc)
        time.sleep(8)
    raise OSError(pending)


if __name__ == '__main__':
    main()
