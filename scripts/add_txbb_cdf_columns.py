"""Add the quantile-mapped (CDF) TXbb working-point columns to the parquet chunks of a run, offline, and merge the chunks.

Replaces the second PocketCoffea pass of the CDF chain (rerunning only to get `btagBBTXbb_CDF_rescaled_WPs`): the CDF index only depends on
the nominal subleading TXbb, which is saved, so it can be computed from the parquet files of the initial run.

    1. Cuts: the quantile map of find_txbb_cdf_wp_cuts.py, on the DATA of the regions C and A read from the parquet files
       (or given with --cuts). Written to <cuts-output>/txbb_cdf_wp_cuts.json (+ plot) and to the output root dir.
    2. Columns, with the same rules (float32) as VBFHH4bProcessor.define_cdf_rescaled_wps / define_rescaled_wp:
       - HiggsSubLeading_btagBBTXbb_CDF_rescaled_WPs: nominal WP index if TXbb > 0.65 (C, D, E), else (TXbb >= 0.05) + number of cuts exceeded
       - HiggsSubLeading_btagBBTXbb_rescaled_wp: the above, capped at --txbb-cdf-max-wp (OVERWRITES the linear index of the initial run)
       - HiggsLeading_btagBBTXbb_5wp: nominal WP index of the leading Higgs (0..5)
    3. Cut `cut_sub_above_lead` (hh4b_boosted_lead_ge_sub): in the categories with `boosted_control` in the name (A, B, F) keep the
       events with HiggsLeading_btagBBTXbb_5wp >= HiggsSubLeading_btagBBTXbb_rescaled_wp. Off with --no-lead-ge-sub.
    4. The chunks of every <dataset>/<category>/<variation> dir are merged as in merge_parquet_chunks.py and written to the output
       (default <input>_cdfadded), through the mount or the xrootd door. The input is only read.

The initial run MUST be made with `cut_sub_above_lead: False` (it would remove the events of A, B, F with the LINEAR index) and without
`txbb_cdf_wp_cuts` (the cuts are derived on all of A, as in find_txbb_cdf_wp_cuts.py). `txbb_cdf_max_wp` does not matter, the index is
recomputed. Columns saved by the initial run that depend on the rescaled index (none of the DNN scores, there are no models) are not touched.
The runs applying the models need the same cuts inline (`txbb_cdf_wp_cuts`, printed at the end), `cut_sub_above_lead: True` and the same
`txbb_cdf_max_wp`.

Usage:
    python scripts/add_txbb_cdf_columns.py /pnfs/psi.ch/cms/trivcat/store/user/<user>/HH4b/<run>
    python scripts/add_txbb_cdf_columns.py /pnfs/.../<run> --cuts <cuts_dir>/txbb_cdf_wp_cuts.json   # reuse existing cuts
    python scripts/add_txbb_cdf_columns.py /pnfs/.../<run> --derive-only                             # only the cuts

    # on slurm
    sbatch -p standard --account=t3 --time=04:00:00 --mem 20gb --cpus-per-task=8 \\
        --wrap="python scripts/add_txbb_cdf_columns.py /pnfs/.../<run>"
"""

import argparse
import functools
import glob
import json
import logging
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import find_txbb_cdf_wp_cuts as cdf  # noqa: E402
import merge_parquet_chunks as mpc  # noqa: E402

logger = logging.getLogger(__name__)
logging.getLogger("matplotlib").setLevel(logging.WARNING)

SUB_TXBB = "HiggsSubLeading_btagBBTXbb"
LEAD_TXBB = "HiggsLeading_btagBBTXbb"
SUB_CDF = "HiggsSubLeading_btagBBTXbb_CDF_rescaled_WPs"
SUB_RESCALED = "HiggsSubLeading_btagBBTXbb_rescaled_wp"
LEAD_5WP = "HiggsLeading_btagBBTXbb_5wp"
# 50GeV setting: baseline TXbb cut and threshold between A, B (low TXbb) and C, D (high TXbb), see VBFHH4bProcessor._txbb_region_edges
B_LOW, B_THRESH = 0.05, 0.65
CONTROL_TAG = "boosted_control"


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_dir", help="Root dir given as `save_chunk` (POSIX path or root://<door>//pnfs/...). Only read")
    parser.add_argument("-o", "--output-dir", default=None, help="Output root dir (default: <input_dir>_cdfadded)")
    parser.add_argument("--cuts", default=None, help="JSON of find_txbb_cdf_wp_cuts.py (key cuts_A): use these cuts instead of deriving them")
    parser.add_argument("--cuts-output", default=None,
                        help="Local dir for the derived cuts (JSON, plot). Default: /scratch/$USER/txbb_cdf_wp_cuts/<run name>")
    parser.add_argument("--derive-only", action="store_true", help="Only derive the cuts, do not write any parquet")
    parser.add_argument("--txbb-cdf-max-wp", type=int, default=3,
                        help="Cap of the subleading index (config option txbb_cdf_max_wp), 0 = no merging. Default 3")
    parser.add_argument("--no-lead-ge-sub", action="store_true", help="Do not apply the cut_sub_above_lead cut in the control regions")
    parser.add_argument("--data-pattern", default="DATA", help="Substring selecting the data datasets for the cuts")
    parser.add_argument("--region-c", default="boosted_signal_sideband_region_C")
    parser.add_argument("--region-a", default="boosted_control_sideband_region_A")
    parser.add_argument("--variation", default="nominal", help="Variation dir used to derive the cuts")
    parser.add_argument("--weight-column", default="weight")
    parser.add_argument("--tmp-dir", default=None, help="Local dir for the files before the upload (default /scratch/$USER if it exists)")
    parser.add_argument("--max-rows-per-file", type=int, default=5_000_000)
    parser.add_argument("-j", "--workers", type=int, default=4, help="Directories processed in parallel")
    parser.add_argument("-t", "--threads", type=int, default=8, help="Concurrent file reads per directory")
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--door", default=None,
                        help=f"Write through this xrootd door, e.g. {mpc.DEFAULT_DOOR}. Default: only if the output is not writable through the mount")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.input_dir.startswith("root://"):
        args.input_dir = "/" + args.input_dir.split("//", 2)[2].lstrip("/")
    args.input_dir = os.path.abspath(args.input_dir.rstrip("/"))
    args.output_dir = os.path.abspath(args.output_dir or args.input_dir + "_cdfadded")
    if args.output_dir == args.input_dir:
        parser.error("the output dir must differ from the input dir")
    run_name = os.path.basename(args.input_dir)
    user = os.environ.get("USER", "user")
    if args.cuts_output is None:
        args.cuts_output = os.path.join("/scratch", user, "txbb_cdf_wp_cuts", run_name)
    if args.tmp_dir is None and os.path.isdir(os.path.join("/scratch", user)):
        args.tmp_dir = os.path.join("/scratch", user)
    if args.txbb_cdf_max_wp and not 2 <= args.txbb_cdf_max_wp <= 5:
        parser.error("--txbb-cdf-max-wp must be 0 or 2..5")
    return args


# ======================= Cuts =======================
def read_region(input_dir, data_pattern, region, variation, columns, n_threads):
    files = sorted(glob.glob(os.path.join(input_dir, f"*{data_pattern}*", region, variation, "*.parquet")))
    if not files:
        raise ValueError(f"No parquet files in {input_dir}/*{data_pattern}*/{region}/{variation}")
    logger.info(f"{region}: reading {len(files)} files")
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        tables = list(pool.map(lambda f: mpc.with_retries(functools.partial(pq.read_table, columns=columns), f), files))
    table = pa.concat_tables(tables, promote_options="permissive")
    return {c: table.column(c).to_numpy().astype(np.float64) for c in columns}


def derive_cuts(args):
    """Same quantile map as find_txbb_cdf_wp_cuts.main (subleading Higgs), on the parquet files instead of the coffea outputs."""
    columns = [SUB_TXBB, args.weight_column]
    n_threads = 4 * args.threads
    c = read_region(args.input_dir, args.data_pattern, args.region_c, args.variation, columns, n_threads)
    a = read_region(args.input_dir, args.data_pattern, args.region_a, args.variation, columns, n_threads)
    txbb_c, w_c = cdf.clean(c[SUB_TXBB], c[args.weight_column])
    txbb_a, w_a = cdf.clean(a[SUB_TXBB], a[args.weight_column])
    logger.info(f"Region C: {len(txbb_c)} events, sum w = {w_c.sum():.1f}, TXbb in [{txbb_c.min():.4f}, {txbb_c.max():.4f}]")
    logger.info(f"Region A: {len(txbb_a)} events, sum w = {w_a.sum():.1f}, TXbb in [{txbb_a.min():.4f}, {txbb_a.max():.4f}]")
    if txbb_c.min() < cdf.WPS[0] - 1e-6:
        raise ValueError(f"Region C has TXbb values below {cdf.WPS[0]} (min {txbb_c.min():.4f}): is this the 50GeV setting?")
    if txbb_a.max() > cdf.WPS[0] + 1e-6:
        raise ValueError(f"Region A has TXbb values above {cdf.WPS[0]} (max {txbb_a.max():.4f}): is this the 50GeV setting?")

    percentiles, cuts_a = cdf.quantile_map(txbb_c, w_c, txbb_a, w_a, cdf.UPPER_WPS)
    if np.any(np.diff(cuts_a) < 0):
        raise ValueError(f"The cuts in A are not monotonic: {cuts_a}")
    n_top = int((txbb_a > cuts_a[-1]).sum())
    if n_top < cdf.MIN_EVENTS_TOP_WP:
        logger.warning(f"Only {n_top} raw events in region A above the highest cut {cuts_a[-1]:.4f}: the top WP is statistically limited")
    cdf.print_table(percentiles, cuts_a, *cdf.closure_table(txbb_c, w_c, txbb_a, w_a, cuts_a), txbb_a)

    os.makedirs(args.cuts_output, exist_ok=True)
    result = {
        "higgs": "subleading",
        "region_setting": "50GeV",
        "wps_C": cdf.UPPER_WPS,
        "percentiles": [float(p) for p in percentiles],
        "cuts_A": [float(x) for x in cuts_a],
        "region_C": args.region_c,
        "region_A": args.region_a,
        "n_events_C": int(len(txbb_c)),
        "n_events_A": int(len(txbb_a)),
        "sum_w_C": float(w_c.sum()),
        "sum_w_A": float(w_a.sum()),
        "input_dir": args.input_dir,
    }
    out_json = os.path.join(args.cuts_output, "txbb_cdf_wp_cuts.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Cuts written to {out_json}")
    if not args.no_plot:
        cdf.make_plot(txbb_c, w_c, txbb_a, w_a, percentiles, cuts_a, os.path.join(args.cuts_output, "txbb_cdf_wp_cuts.png"))
    return result


# ======================= Columns =======================
def _float32_column(table, name, in_dir):
    if name not in table.column_names:
        raise ValueError(f"{in_dir}: column {name} not found")
    col = table.column(name)
    if col.null_count:
        raise ValueError(f"{in_dir}: column {name} has {col.null_count} null entries")
    values = col.to_numpy().astype(np.float32)
    if np.any(~np.isfinite(values) | (values < cdf.PAD_VALUE + 1)):
        raise ValueError(f"{in_dir}: column {name} has padded or non-finite entries")
    return values


def _set_column(table, name, values):
    """Replace the column (keeping its type, double as saved by PocketCoffea) or append it as double."""
    if name in table.column_names:
        i = table.column_names.index(name)
        return table.set_column(i, table.schema.field(i), pa.array(values, type=table.schema.field(i).type))
    return table.append_column(pa.field(name, pa.float64()), pa.array(values, type=pa.float64()))


def nominal_wp_index(txbb32):
    """Number of the 5 WPs exceeded (generate_btag_workingpoints with old_wp_def=False), float32 like the workflow."""
    return sum((txbb32 > np.float32(wp)).astype(np.int32) for wp in cdf.WPS)


def add_cdf_columns(table, in_dir, cuts_a, max_wp, lead_ge_sub):
    """Columns of define_cdf_rescaled_wps / define_rescaled_wp, and the cut hh4b_boosted_lead_ge_sub in the control categories."""
    category = os.path.basename(os.path.dirname(in_dir))
    if table.num_rows == 0:
        return table
    sub = _float32_column(table, SUB_TXBB, in_dir)
    lead = _float32_column(table, LEAD_TXBB, in_dir)

    low = (sub >= np.float32(B_LOW)).astype(np.int32)
    for c in cuts_a:
        low += (sub > np.float32(c)).astype(np.int32)
    sub_cdf = np.where(sub > np.float32(B_THRESH), nominal_wp_index(sub), low)
    sub_rescaled = np.minimum(sub_cdf, max_wp) if max_wp else sub_cdf
    lead_5wp = nominal_wp_index(lead)

    table = _set_column(table, SUB_CDF, sub_cdf.astype(np.float64))
    table = _set_column(table, SUB_RESCALED, sub_rescaled.astype(np.float64))
    table = _set_column(table, LEAD_5WP, lead_5wp.astype(np.float64))
    if lead_ge_sub and CONTROL_TAG in category:
        table = table.filter(pa.array(lead_5wp >= sub_rescaled))
    return table


def main():
    args = get_args()
    if args.cuts:
        with open(args.cuts) as f:
            result = json.load(f)
        logger.info(f"Cuts read from {args.cuts}")
    else:
        result = derive_cuts(args)
    cuts_a = [float(c) for c in result["cuts_A"]]
    if len(cuts_a) != len(cdf.UPPER_WPS) or any(b < a for a, b in zip(cuts_a, cuts_a[1:])):
        raise ValueError(f"Expected {len(cdf.UPPER_WPS)} increasing cuts, got {cuts_a}")

    snippet = {k: result[k] for k in ("region_setting", "wps_C", "percentiles", "cuts_A") if k in result}
    logger.info("Config option for the runs applying the models (with \"cut_sub_above_lead\": True, "
                f"\"txbb_cdf_max_wp\": {args.txbb_cdf_max_wp}):\n\"txbb_cdf_wp_cuts\": {json.dumps(snippet, indent=4)},")
    if args.derive_only:
        return

    door = args.door
    if door is None and not mpc.is_writable(args.output_dir):
        door = mpc.DEFAULT_DOOR
        logger.info(f"{args.output_dir} is not writable through the mount (read-only on batch nodes)")
    if door:
        for tool in ("xrdcp", "xrdfs"):
            if shutil.which(tool) is None:
                raise RuntimeError(f"{tool} not found, needed to write through the xrootd door")
        logger.info(f"Writing through xrootd door {door}")
    storage = mpc.XRootDStorage(door) if door else mpc.PosixStorage()

    # keep the cuts next to the parquet files (not *.parquet, so the readers ignore it)
    storage.makedirs(args.output_dir)
    remote_json = os.path.join(args.output_dir, "txbb_cdf_wp_cuts.json")
    if os.path.exists(remote_json):
        storage.remove(remote_json)
    with tempfile.TemporaryDirectory(dir=args.tmp_dir) as local_dir:
        local_json = os.path.join(local_dir, "txbb_cdf_wp_cuts.json")
        with open(local_json, "w") as f:
            json.dump(result | {"txbb_cdf_max_wp": args.txbb_cdf_max_wp, "cut_sub_above_lead": not args.no_lead_ge_sub}, f, indent=2)
        storage.upload(local_json, remote_json)

    transform = functools.partial(add_cdf_columns, cuts_a=cuts_a, max_wp=args.txbb_cdf_max_wp, lead_ge_sub=not args.no_lead_ge_sub)
    leaf_dirs = mpc.find_leaf_dirs(args.input_dir)
    logger.info(f"Found {len(leaf_dirs)} directories with parquet files in {args.input_dir}")
    logger.info(f"Writing merged files with the CDF columns to {args.output_dir}")

    n_failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                mpc.merge_dir,
                d,
                os.path.join(args.output_dir, os.path.relpath(d, args.input_dir)),
                args.max_rows_per_file,
                args.threads,
                False,
                args.compression,
                door,
                transform,
                args.tmp_dir,
            ): d
            for d in leaf_dirs
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                d, n_files, n_rows, msg = future.result()
                logger.info(f"[{i}/{len(leaf_dirs)}] {os.path.relpath(d, args.input_dir)}: {n_files} files, {n_rows} rows {msg}")
            except Exception as e:
                n_failed += 1
                logger.error(f"[{i}/{len(leaf_dirs)}] {futures[future]} failed: {e}")

    if n_failed:
        logger.error(f"{n_failed} directories failed, rerun to retry them (finished directories are skipped)")
        sys.exit(1)
    logger.info("Done")


if __name__ == "__main__":
    main()
