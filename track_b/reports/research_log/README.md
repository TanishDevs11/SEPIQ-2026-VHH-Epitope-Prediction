# Track B research logs

Every Track B research log lives in this directory, named
`research_log_DD_MM_YY.md` — the same date convention Track A uses in `docs/`.

## Why not `docs/`

Track A's logs are in `docs/research_log_*.md`. Track B deliberately does not
join them, because `sepiq_b.hygiene.check_track_a_untouched` treats *any* path
outside `track_b/`, the root `README.md` and `.gitignore` as a Track A
modification, and refuses it. That guard exists so Track B work cannot silently
alter Track A's reproducibility surface, and writing a log into `docs/` trips it
for a real reason: the path is Track A's.

The first Track B log (`research_log_09_12_26.md`) was written to `docs/` and
did trip the guard. It was moved here rather than adding an exception, so:

- the guard keeps its original, unweakened meaning — Track B writes nothing
  outside `track_b/`;
- the two tracks keep separate, independently auditable histories;
- `git log -- track_b/` is a complete Track B history, logs included.

## Rules for a log in here

- Aggregate statistics only. No sequence, no per-clone value, no row-level
  output — the dataset licence forbids redistribution, and this remote is
  public (see `track_b/README.md`).
- Every number in a log is either copied from a file under `track_b/reports/`
  or accompanied by the command that produced it. Hand-typed numbers are how a
  log goes quietly wrong.
- State the seed and the commit for any measurement that depended on either.
