# Re-fetch of the HF dataset card, Phase 0D session (2026-07-25)

**Purpose:** Phase 0D instructs "do not rely on last session's memory" of the
dataset card — re-fetch it this session and cache the result here, so the
Phase 0D assay-decoding work in `docs/assay_dictionary.md` cites a
this-session source, not a recollection.

**Method and a genuine limitation, stated plainly:** no `HF_TOKEN` is set in
this session's shell (checked: unset), and the gated file endpoint
(`.../resolve/main/README.md`) returns `401 Unauthorized` without one, as
expected for a gated repo. Two unauthenticated, un-gated endpoints were
fetched instead via `WebFetch` (which renders the page/JSON through a
summarizing model, so this is **not a byte-identical copy** of the raw
markdown — treat the quotes below as corroboration, not the primary source
for exact wording; the byte-exact source remains the locally cached
`data/raw/README.md` from the 2026-07-24 authenticated download, hash-pinned
in `data/reference/raw_manifest.yaml`).

## 1. Dataset metadata API (`https://huggingface.co/api/datasets/sepiq-2026/SEPIQ-2026-training-data`)

Unauthenticated, returns public repo metadata even for a gated dataset:

```json
{
  "id": "sepiq-2026/SEPIQ-2026-training-data",
  "sha": "9ab83abe5117affc345b659d5204acc65aedff14",
  "lastModified": "2026-06-15T16:13:35.000Z",
  "private": false,
  "gated": "manual",
  "createdAt": "2026-06-02T14:04:29.000Z",
  "usedStorage": 623956424,
  "siblings": [".gitattributes", "AVIDa-hHER2.csv", "LICENSE", "README.md"]
}
```

**Result: `sha` matches `data/reference/raw_manifest.yaml`'s
`repo_commit_sha` (`9ab83abe...`) exactly.** The dataset has not been
updated since the 2026-07-24 download — no re-download needed, and the
locally cached `data/raw/README.md` is confirmed current as of this session,
not stale.

## 2. Rendered dataset card page (`https://huggingface.co/datasets/sepiq-2026/SEPIQ-2026-training-data`)

Unauthenticated fetch of the public page (HF renders the dataset card
preview for gated repos even without approved access). Summarized content
returned, corroborating (not superseding) `data/raw/README.md`:

- IE-score: chi-square test on pre/post-panning abundance change per clone,
  natural log of the p-value; `-inf` clamped to `-500`; diluted-clone values
  sign-flipped positive.
- **Sign convention, stated on the page: "Lower scores indicate higher
  binding likelihood; higher scores suggest lower binding probability."**
  Matches `data/raw/README.md` verbatim line ("A lower IE-score indicates a
  higher likelihood of binding... higher IE-score indicates a lower
  likelihood").
- Sublibrary naming: `Marin` prefix (alpaca source), `B`/`C` suffix (mother
  library / immunostimulation cycle order), plus phase (1st/2nd) and
  temperature (4°C/37°C) segments — matches `data/raw/README.md`.
- Three competition antibodies named identically to `data/raw/README.md`:
  Trastuzumab (4D5-8, Absolute Antibody), Pertuzumab (Selleck Chemicals),
  anti-HER2 rabbit monoclonal (D8F12, Cell Signaling).
- Aggregated `background_IE_score`/`target_IE_score` logic (min-if-any-negative,
  else max) — matches.
- **No commit SHA shown on the rendered page itself** (expected; the API
  call above is the authoritative source for that).

## Conclusion

This session's unauthenticated re-fetch corroborates every claim in
`docs/data_inventory.md` §3 and confirms via the commit-sha match that no
new dataset version was silently published between sessions. The
byte-exact source of truth for direct quotes in `docs/assay_dictionary.md`
remains the pinned local file `data/raw/README.md` (hash-verified,
unchanged), since it was fetched under authentication and is guaranteed
verbatim, unlike the WebFetch-summarized page content here.
