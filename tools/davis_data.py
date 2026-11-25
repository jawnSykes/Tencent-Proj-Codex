"""Fetch selected DAVIS archive members using HTTP byte ranges, not the full dataset."""
import io
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

ARCHIVE = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-Full-Resolution.zip"


class RangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            self.length = int(response.headers["Content-Length"])
        self.position = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (self.position if whence == 1 else self.length) + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        if count < 0:
            count = self.length - self.position
        count = min(count, self.length - self.position)
        if count <= 0:
            return b""
        result = self.range(self.position, self.position + count - 1)
        self.position += len(result)
        return result

    def range(self, start, end):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=90) as response:
            if response.status != 206:
                raise ValueError("Dataset server must support HTTP ranges; refusing a multi-gigabyte download.")
            data = response.read(end - start + 2)
        if len(data) != end - start + 1:
            raise ValueError("Incomplete dataset byte range.")
        return data


class DavisArchive:
    def __init__(self, url=ARCHIVE):
        self.reader = RangeReader(url)
        self.zip = zipfile.ZipFile(self.reader)
        self.members = self.zip.infolist()

    def fetch(self, names, directory):
        entries = sorted([self.zip.getinfo(name) for name in names], key=lambda entry: entry.header_offset)
        # Consecutive frames are contiguous in the official archive. Merge nearby entries.
        groups = []
        for entry in entries:
            end = entry.header_offset + 30 + len(entry.filename.encode()) + len(entry.extra) + entry.compress_size + 1024
            if groups and entry.header_offset - groups[-1][1] < 65536:
                groups[-1][1] = max(groups[-1][1], end)
                groups[-1][2].append(entry)
            else:
                groups.append([entry.header_offset, end, [entry]])
        for start, end, entries in groups:
            block = self.reader.range(start, min(end, self.reader.length - 1))
            for entry in entries:
                at = entry.header_offset - start
                header = struct.unpack_from("<4s5H3I2H", block, at)
                if header[0] != b"PK\x03\x04":
                    raise ValueError("Invalid ZIP member header.")
                data_at = at + 30 + header[-2] + header[-1]
                compressed = block[data_at:data_at + entry.compress_size]
                data = zlib.decompress(compressed, -15) if entry.compress_type == zipfile.ZIP_DEFLATED else compressed
                if zlib.crc32(data) != entry.CRC:
                    raise ValueError(f"Dataset CRC check failed: {entry.filename}")
                relative = Path(entry.filename)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe archive member path.")
                target = Path(directory) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)


if __name__ == "__main__":
    archive = DavisArchive()
    for entry in archive.members:
        if not entry.is_dir() and (entry.filename.count("/") < 3 or any(word in entry.filename.lower() for word in ["licen", "readme", "copying"])):
            print(entry.filename)
    sequences = sorted({entry.filename.split("/")[-2] for entry in archive.members if "/JPEGImages/" in entry.filename and entry.filename.endswith("00000.jpg")})
    print("Sequences:", ", ".join(sequences))
