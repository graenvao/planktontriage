# Astra adversarial review — 2026-12-19

Conversation: https://chatgpt.com/c/6b258a58-5d9c-83ee-9d32-e79693dc1d68
Verdict: FIX FIRST. No confirmed contamination/test threshold tuning/fabricated metric.

P0: joint sample bootstrap (known/unfamiliar resampled independently despite shared samples); embedding cache fingerprint; cross-split image identity/duplicate audit; AUPRC tie handling; per-unfamiliar-class results + overall accepted accuracy; remove app fallback scorer/threshold; clean-clone preparation/requirements; README/UI claim corrections.
High: only 2 withheld test classes, val AUROC 0.791 vs test 0.939, scorer margin 0.011 on n=101, risk-coverage accepted-known accuracy hides accepted unfamiliar errors.
Honest headline: 0.987 macro-F1 across 8 selected SMHI IFCB134 classes on held-out acquisition samples; review rule flagged 130/145 images from 2 withheld test classes while referring 13.0% known images. Unknown AUROC 0.939 test pair vs 0.791 validation pair; curated benchmark only.

Patch status 2026-12-19: P0 fixes implemented locally (joint bootstrap,
tie-grouped AUPRC, cache fingerprints/run IDs, SMHI identity audit,
per-unfamiliar-class results, risk-coverage overall+frozen rows,
fail-closed app, clean-clone prepare script, README/UI corrections).
Corrected SMHI CIs: macro-F1 0.977-0.995, AUROC 0.914-0.964,
false-accept 4.8-16.0%. AUPRC unchanged (SYKE 0.714, SMHI 0.738).
SYKE per-class verified: Dinophysis 0/217, Thalassiosira 108/250.
28 tests passed. Not published.
