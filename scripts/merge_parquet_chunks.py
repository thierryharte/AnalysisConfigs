"""
Merge the many small per-chunk parquet files written by
`dump_columns_as_arrays_per_chunk` into a few large files per
<dataset>/<category>/<variation> directory.

The directory layout is kept, so the merged output can be read by
utils_configs/plot/get_columns_from_files.py:get_columns_from_parquet
without any change (it just globs *.parquet in each variation dir).

Inputs are always read through the /pnfs mount. On the batch nodes /pnfs is
mounted read-only, so if the output is not writable the merged files are
written through the xrootd door instead (needs a valid grid proxy).

Usage:
    # write merged copy next to the input (<input>_merged), originals untouched
    python merge_parquet_chunks.py /pnfs/psi.ch/cms/trivcat/store/user/<user>/HH4b/<run>

    # merge in place: originals are deleted after the merged file is verified
    python merge_parquet_chunks.py /pnfs/.../<run> --in-place

    # on slurm
    sbatch -p standard --account=t3 --time=02:00:00 --mem 10gb --cpus-per-task=8 \\
        --wrap="python merge_parquet_chunks.py /pnfs/.../<run>"
"""

import argparse
import logging
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(format='%(asctime)s,%(msecs)03d %(name)s %(levelname)s %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

MERGED_PREFIX = "merged_"
TMP_SUFFIX = ".tmp"
# Written into the output dir once its merged files are complete. Lists the
# merged original files, one per line. Does not match *.parquet, so readers ignore it
DONE_MARKER = ".merge_done"

DEFAULT_DOOR = "root://t3dcachedb03.psi.ch:1094"
N_RETRIES = 5


def find_leaf_dirs(rootdir):
    """Return all directories under rootdir containing at least one .parquet file."""
    leaf_dirs = []
    for dirpath, _, filenames in os.walk(rootdir):
        if any(f.endswith(".parquet") for f in filenames):
            leaf_dirs.append(dirpath)
    return sorted(leaf_dirs)


def with_retries(func, *args):
    # dCache sporadically answers with EIO under many concurrent requests
    for attempt in range(N_RETRIES):
        try:
            return func(*args)
        except OSError as e:
            if attempt == N_RETRIES - 1:
                raise
            logger.warning(f"{getattr(func, '__name__', func)}{args}: {e}, retry {attempt + 1}/{N_RETRIES - 1}")
            time.sleep(2 ** attempt)


def read_file(path):
    return with_retries(pq.read_table, path)


def is_writable(path):
    # The output dir may not exist yet, so check the closest existing parent
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return os.access(path, os.W_OK)


class PosixStorage:
    """Writes through the filesystem mount (works on the UI)."""

    def makedirs(self, path):
        os.makedirs(path, exist_ok=True)

    def remove(self, path):
        os.remove(path)

    def rename(self, src, dst):
        os.rename(src, dst)

    def remove_many(self, paths):
        for path in paths:
            if os.path.exists(path):
                os.remove(path)

    def upload(self, local, remote):
        shutil.copyfile(local, remote)


class XRootDStorage:
    """Writes through an xrootd door, for nodes where /pnfs is mounted read-only.

    Uses the xrdfs/xrdcp command line tools rather than the XRootD python
    bindings, so it works with any python environment."""

    def __init__(self, door):
        self.door = door

    def _run(self, *cmd):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode:
            raise OSError(f"{' '.join(cmd[:2])} {' '.join(cmd[3:])[:300]}: "
                          f"{(res.stderr or res.stdout).strip()}")

    def makedirs(self, path):
        if not os.path.isdir(path):
            self._run("xrdfs", self.door, "mkdir", "-p", path)

    def remove(self, path):
        self._run("xrdfs", self.door, "rm", path)

    def remove_many(self, paths):
        # xrdfs rm takes several paths, saves one connection per file. Skip
        # files already gone, e.g. when retrying after a partial failure
        paths = [p for p in paths if os.path.exists(p)]
        for i in range(0, len(paths), 200):
            self._run("xrdfs", self.door, "rm", *paths[i:i + 200])

    def rename(self, src, dst):
        # Unlike the NFS mount, xrootd refuses to rename onto an existing file
        self._run("xrdfs", self.door, "mv", src, dst)

    def upload(self, local, remote):
        # --posc: the remote file is removed again if the transfer fails
        self._run("xrdcp", "--posc", "--silent", local, f"{self.door}/{remote}")


def remove_stale_outputs(out_dir, storage):
    # dCache files cannot be overwritten, so leftovers of a previous failed
    # run have to be deleted before writing again
    for f in os.listdir(out_dir):
        if f.startswith(MERGED_PREFIX) or f == DONE_MARKER:
            storage.remove(os.path.join(out_dir, f))


def remove_files(files, storage, n_threads):
    batches = [files[i::n_threads] for i in range(n_threads)]
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(pool.map(lambda b: with_retries(storage.remove_many, b), batches))


def merge_dir(in_dir, out_dir, max_rows_per_file, n_threads, in_place, compression, door, transform=None, tmp_dir=None,
              drop_columns=()):
    """Merge the parquet files of in_dir into out_dir.

    `transform(table, in_dir) -> table` (optional, picklable): applied to the merged table before writing, e.g. to add columns
    or drop rows (used by add_txbb_cdf_columns.py). With it, files already called merged_* are read too (the input may have been
    merged in place), and the row check compares with the transformed table. Not combinable with in_place.
    `tmp_dir`: where the merged files are written before the upload (default: the system temp dir).
    `drop_columns`: column names removed from every input file before merging (missing ones are ignored).
    """
    if transform is not None and in_place:
        raise ValueError("transform cannot be combined with in_place")
    storage = XRootDStorage(door) if door else PosixStorage()

    marker = os.path.join(out_dir, DONE_MARKER)
    if os.path.exists(marker):
        if in_place:
            # A previous run finished merging but may have crashed while deleting
            with open(marker) as fh:
                leftovers = [f for f in fh.read().split() if os.path.exists(f)]
            remove_files(leftovers, storage, n_threads)
            if leftovers:
                return in_dir, len(leftovers), 0, "already merged, removed leftover originals"
        return in_dir, 0, 0, "already merged"

    files = sorted(
        os.path.join(in_dir, f) for f in os.listdir(in_dir)
        if f.endswith(".parquet") and (transform is not None or not f.startswith(MERGED_PREFIX))
    )
    if not files:
        return in_dir, 0, 0, "no input files"

    # Reading is latency bound on /pnfs, so read many files concurrently
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        tables = list(pool.map(read_file, files))

    n_rows_in = sum(t.num_rows for t in tables)
    if drop_columns:
        tables = [t.drop_columns([c for c in drop_columns if c in t.column_names]) for t in tables]
    # A column missing from some chunks is filled with nulls by the permissive
    # concat, which fails if other chunks declare it non-nullable
    tables = [t.cast(pa.schema([f.with_nullable(True) for f in t.schema], metadata=t.schema.metadata))
              for t in tables]
    # permissive promotion handles e.g. null-typed columns from empty chunks
    table = pa.concat_tables(tables, promote_options="permissive")
    del tables
    if transform is not None:
        table = transform(table, in_dir)
    n_rows_expected = table.num_rows

    storage.makedirs(out_dir)
    remove_stale_outputs(out_dir, storage)
    written = []
    with tempfile.TemporaryDirectory(dir=tmp_dir) as local_dir:
        n_parts = max(1, -(-table.num_rows // max_rows_per_file))
        n_rows_out = 0
        for i in range(n_parts):
            part = table.slice(i * max_rows_per_file, max_rows_per_file)
            name = f"{MERGED_PREFIX}{i:04d}.parquet"
            # Write locally first, the parquet writer needs a normal filesystem
            local = os.path.join(local_dir, name)
            pq.write_table(part, local, compression=compression, row_group_size=1_000_000)
            n_rows_out += pq.read_metadata(local).num_rows
            # Upload to a name not matching *.parquet first, so a crash never
            # leaves a half-written file that readers would pick up
            final = os.path.join(out_dir, name)
            tmp = final + TMP_SUFFIX
            storage.upload(local, tmp)
            written.append((tmp, final))
            remote_size = with_retries(os.path.getsize, tmp)
            if remote_size != os.path.getsize(local):
                raise RuntimeError(f"{tmp}: size mismatch after upload, "
                                   f"local {os.path.getsize(local)}, remote {remote_size}")
            os.remove(local)

        if n_rows_out != n_rows_expected:
            for tmp, _ in written:
                storage.remove(tmp)
            raise RuntimeError(f"{in_dir}: row mismatch, expected {n_rows_expected} (read {n_rows_in}), wrote {n_rows_out}")

        for tmp, final in written:
            storage.rename(tmp, final)
        # Without the marker a rerun redoes this dir from the originals, so the
        # originals must only be deleted after it exists
        local_marker = os.path.join(local_dir, DONE_MARKER)
        with open(local_marker, "w") as fh:
            fh.write("\n".join(files if in_place else []) + "\n")
        storage.upload(local_marker, marker)

    if in_place:
        remove_files(files, storage, n_threads)

    kept = f", {n_rows_expected} rows kept" if transform is not None else ""
    return in_dir, len(files), n_rows_in, f"-> {len(written)} file(s){kept}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_dir", help="Root dir given as `save_chunk` (POSIX path, e.g. /pnfs/...)")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Output root dir (default: <input_dir>_merged). Ignored with --in-place")
    parser.add_argument("--in-place", action="store_true",
                        help="Write merged files into the input dirs and delete the originals")
    parser.add_argument("--max-rows-per-file", type=int, default=5_000_000)
    parser.add_argument("-j", "--workers", type=int, default=4, help="Directories processed in parallel")
    parser.add_argument("-t", "--threads", type=int, default=8,
                        help="Concurrent file reads per directory (too many gives I/O errors on dCache)")
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--drop-columns", nargs="+", default=[], metavar="COL",
                        help="Columns to remove from the merged output, e.g. HiggsSubLeading_btagBBTXbb_CDF_rescaled_WPs")
    parser.add_argument("--door", default=None,
                        help=f"Write through this xrootd door, e.g. {DEFAULT_DOOR}. "
                             "Default: only if the output is not writable through the mount")
    args = parser.parse_args()

    # Inputs are read through the mount, so turn root://<door>//pnfs/... into /pnfs/...
    if args.input_dir.startswith("root://"):
        args.input_dir = "/" + args.input_dir.split("//", 2)[2].lstrip("/")
    input_dir = os.path.abspath(args.input_dir.rstrip("/"))
    output_dir = input_dir if args.in_place else os.path.abspath(args.output_dir or input_dir + "_merged")

    door = args.door
    if door is None and not is_writable(output_dir):
        door = DEFAULT_DOOR
        logger.info(f"{output_dir} is not writable through the mount (read-only on batch nodes)")
    if door:
        for tool in ("xrdcp", "xrdfs"):
            if shutil.which(tool) is None:
                parser.error(f"{tool} not found, needed to write through the xrootd door")
        logger.info(f"Writing through xrootd door {door}")

    leaf_dirs = find_leaf_dirs(input_dir)
    logger.info(f"Found {len(leaf_dirs)} directories with parquet files in {input_dir}")
    logger.info(f"Writing merged files to {output_dir}")

    n_failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                merge_dir,
                d,
                os.path.join(output_dir, os.path.relpath(d, input_dir)),
                args.max_rows_per_file,
                args.threads,
                args.in_place,
                args.compression,
                door,
                drop_columns=args.drop_columns,
            ): d
            for d in leaf_dirs
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                d, n_files, n_rows, msg = future.result()
                logger.info(f"[{i}/{len(leaf_dirs)}] {os.path.relpath(d, input_dir)}: "
                            f"{n_files} files, {n_rows} rows {msg}")
            except Exception as e:
                n_failed += 1
                logger.error(f"[{i}/{len(leaf_dirs)}] {futures[future]} failed: {e}")

    if n_failed:
        logger.error(f"{n_failed} directories failed, rerun to retry them")
    else:
        logger.info("Done")


if __name__ == "__main__":
    main()
