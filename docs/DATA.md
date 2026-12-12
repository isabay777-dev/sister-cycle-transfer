# Rebuilding the recorded-lineage analysis

The public-facing package contains only aggregate scores. Source records remain under the applicable upstream terms. Review [rights and attribution](RIGHTS.md) first. Use the local working tree convention below if your access permits reanalysis.

## Files to obtain

The machine-readable [source index](sources.tsv) identifies every required file, destination path, original URL, byte range, transformation and expected SHA-256. No network request is made by the software. An input tree can be built manually from full archives or exact byte ranges. Place files beneath a private directory, preserving each relative path in the first column.

* **file** — use the unchanged individual source file. Keep its original bytes, including worksheet formatting.
* **range** — take the exact inclusive interval in bytes, with offset zero at the beginning of the source archive. The length is end minus start plus one. Keep the interval unchanged. LFCT XML entries are compressed ZIP member data. The parser decompresses each member after checking its checksum. ZIP central-directory tails provide a separate check on times and field coverage.
* **deflate_raw** — the interval contains an MDCK ZIP member. Decompress the exact range as raw DEFLATE using `zlib.decompress(payload, -15)` before saving. The corresponding uncompressed file extracted from the full ZIP is equivalent. Use the exact mapped path in the index. Member names and compressed hashes are listed in [the MDCK manifest](../preparation/v2/bulk/mdck_manifest.tsv).

Files retrieved over HTTP in the original study have local SHA-256 fingerprints only. They do not authenticate the original publisher. If an HTTPS mirror supplies byte-identical files, it can serve as an alternative local source. Inspect the access terms and source integrity first.

## How to reproduce

On a filesystem that supports symbolic links, run the following from the repository root. Replace INPUT and DERIVED with local directory names. The destination DERIVED must be new.

```sh
mkdir -p runs
python3 -B prepare.py --sources ../INPUT --out runs/DERIVED
python3 -B reproduce.py empirical --inputs runs/DERIVED
```

The prepare.py command verifies each source, creates symbolic links to the files read by the parsers under runs/DERIVED and invokes the original local parsers. It requires source files to remain available. The source tree, derived folder, and empirical run directory are private. A successful rebuild verifies the eleven [derived hashes](inputs.sha256). If those eleven derived files are already locally available, only the empirical command is needed. Filesystem order, pandas versions and line endings may affect exact file digests.

The empirical command fits on the TET21N development series and applies the frozen rules. All 76 windows, including clustering sensitivities, are checked against 1,444 method rows, followed by a separate reconstruction of later targets. Repeated windows and overlapping sensitivity subsets cannot be added as distinct observations. See the [inventory](../reference/archive.tsv) and [eligibility screen](../reference/screen.tsv).

## Design decisions

* Split by series for development. Reuse the complete three-series fit for all transfer panels. The original three series had prior inspection. Durations, relative ages and the status of visible exits are evaluated at each cutoff.
* Two later divisions within 40 hours determine the mammalian comparison. Each eligible window requires at least 30 later pairs in ten founder groups. Measurements from the same founder share a resampling weight. Additional runs resample whole fields or movies where possible. Do not interpret field counts as biological replicates.
* In TransientTrack, the annotated time zero is frame 49. Separate the two unlabelled blocks. The explicitly labelled control has only six fields. In LFCT the timing audit uses consecutive file indices and corroborating archive times.
* MDCK tracker calls enter only an artifact analysis at 36 hours. The stricter branch-quality subset overlaps the original calls. The conditional survival fallback for extreme maternal durations is documented [here](protocol/notes.md).
* The separate *C. elegans* analysis uses nominal 75-second increments and a 60-minute cap. Align the time axis to the earlier ABa or ABp split. Divide minutes by 1.5 to map the cap to 40 modelling units. The source lacks hardware timestamps. Verification remains retrospective.
