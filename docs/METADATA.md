# Metadata and provenance

The public candidate is a derived export of the archived research inputs.
Private absolute workspace prefixes in three JSON files have been replaced by
`workspace:/`. The remainder of each path identifies its original relative
location. These labels support provenance; they are not local dependencies.

The change propagates to dependent receipts and study manifests. In total,
21 JSON files have derived contents. `PUBLIC_EXPORT.json` records the original
and exported SHA-256 values for every changed file. Private originals remain
untouched. The exported receipts identify this derived collection and must not
be described as byte-identical copies of the original receipts.

Saved score tensors, numerical arrays, tables, figures and frozen scientific
exporters are unchanged by this metadata operation. Every reproduction recipe
still performs its scientific and integrity checks. `MANIFEST.json` covers the
exported files, including their updated sizes and checksums.

The bounded text scan in `release_audit.json` checks private host paths and common
credential markers. Licensing, redistribution permissions and final human review
remain separate requirements.
