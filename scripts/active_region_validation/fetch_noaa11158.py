"""Fetch two preflare SDO/HMI vertical magnetograms without the full archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import io
from pathlib import Path
import zipfile

import requests


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "active_region_11158"
REFERENCE = datetime(2011, 2, 15, 1, 12)
COMPARISON = datetime(2011, 2, 15, 0, 12)
STEM = "ELECTRICIT_vector_magnetogram_cutout_AR11158"
ARCHIVE_URL = f"https://zenodo.org/api/records/1034404/files/{STEM}.zip/content"
ARCHIVE_SIZE = 9556340533


class RangeFile(io.RawIOBase):
    """A seekable view of the archive, with short resumable HTTP range requests."""

    def __init__(self):
        super().__init__()
        self.offset = 0
        self.cached_start, self.cached = 0, b""
        self.pool = ThreadPoolExecutor(max_workers=5)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        start = (0, self.offset, ARCHIVE_SIZE)[whence]
        if start + offset < 0:
            raise ValueError("Negative archive offset")
        self.offset = start + offset
        return self.offset

    @staticmethod
    def request_range(bounds):
        start, end = bounds
        expected = f"bytes {start}-{end - 1}/{ARCHIVE_SIZE}"
        for attempt in range(3):
            try:
                with requests.get(ARCHIVE_URL, headers={"Range": f"bytes={start}-{end - 1}"},
                                  timeout=(15, 35), stream=True) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError(f"Incorrect archive byte range for {expected}")
                    data = response.content
                    if len(data) != end - start:
                        raise OSError(f"Incomplete archive byte range for {expected}")
                    return data
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise

    def prefetch(self, start, end):
        chunk = 196608
        bounds = [(offset, min(offset + chunk, end)) for offset in range(start, end, chunk)]
        self.cached_start, self.cached = start, b"".join(self.pool.map(self.request_range, bounds))

    def read(self, size=-1):
        end = ARCHIVE_SIZE if size < 0 else min(self.offset + size, ARCHIVE_SIZE)
        if end <= self.offset:
            return b""
        if not (self.cached_start <= self.offset and end <= self.cached_start + len(self.cached)):
            self.prefetch(self.offset, end)
        data = self.cached[self.offset - self.cached_start:end - self.cached_start]
        self.offset = end
        return data

    def close(self):
        self.pool.shutdown()
        super().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", nargs="*", type=datetime.fromisoformat,
                        default=(COMPARISON, REFERENCE), help="Optional ISO-format TAI epochs")
    args = parser.parse_args()
    destination = DATA / "magnetic"
    destination.mkdir(parents=True, exist_ok=True)

    with RangeFile() as source, zipfile.ZipFile(source) as archive:
        for time in args.epochs:
            filename = f"{time:%Y%m%d_%H%M%S}_TAI_Bz.fits"
            entry = archive.getinfo(f"{STEM}/{filename}")
            path = destination / filename
            if not path.is_file() or path.stat().st_size != entry.file_size:
                # Read the header and compressed payload together. ZipFile tests
                # the member CRC before the download is installed in the data directory.
                end = entry.header_offset + 30 + len(entry.filename.encode()) + entry.compress_size + 512
                source.prefetch(entry.header_offset, min(end, ARCHIVE_SIZE))
                temporary = path.with_suffix(".fits.part")
                temporary.write_bytes(archive.read(entry))
                temporary.replace(path)
            print(path, flush=True)


if __name__ == "__main__":
    main()
