# Dependency audit exceptions

The release checks audit every locked runtime dependency. An advisory is ignored only when it is
listed here by id, SuperLocalMemory does not use the affected feature, and no usable fix exists.
Every other advisory fails the check.

| Advisory | Package | What it affects | Why SuperLocalMemory is not affected | Remove when |
|---|---|---|---|---|
| [GHSA-fhjh-xqqj-cjf5](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5) | `lightgbm` 4.6.0 (all releases up to 4.7.0) | SHAP prediction (`pred_contrib`) on a crafted text model file | It never asks for SHAP prediction, and loads only ranking models it trained and saved in its own store | LightGBM publishes a fix |
| [GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6) | `transformers` 5.10.4 (fixed in 5.25.0) | The `transformers serve` web server | It never starts that server; models run in local worker processes | The embedding model is verified on 5.25.0 or later (5.17 removed a function its code calls) |

Reviewed on 22 December 2026.
