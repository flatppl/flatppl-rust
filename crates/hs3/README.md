# flatppl-hs3 — HS3 → FlatPPL importer

Import HS3 (HEP Statistics Serialization Standard) JSON models into
[`flatppl-core`](../core), following the HS³/RooFit profile in flatppl-design §12. Import only.

* `read_hs3(json)` — native HS3 documents (`distributions`, `functions`, `domains`,
  `parameter_points`, `likelihoods`).
* `read(json)` — dispatch on the `channels` key: a pyhf document goes to
  [`flatppl-pyhf`](../pyhf)'s `read_pyhf`, everything else to `read_hs3`.
* `document_has_analyses(json)` — whether the document carries a non-empty
  `analyses` block, which is not imported.

pyhf models and workspaces are read by [`flatppl-pyhf`](../pyhf). The native HS3
`histfactory_dist` uses its HistFactory channel lowering.

Covers most of the HS3 distribution catalogue, the `functions` block, and the native
`histfactory_dist` (normfactor / shapesys / normsys / histosys / lumi / staterror /
shapefactor). Out-of-scope constructs fail loud rather than mis-convert, and every
emitted module is re-parsed to validate it.

Drives the `flatppl convert --from hs3` verb in [`flatppl-cli`](../cli).

[`ORACLES.md`](ORACLES.md) holds one independently-derived checkpoint per HS3 kind — what to reach
for when an end-to-end score moves and you need to know which construct moved.
