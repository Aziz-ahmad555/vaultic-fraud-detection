# Frozen configs for the Sprint 5 final runs (EXP-106-tf, EXP-113; D260, D264)

Frozen 2026-12-01T23:42:15 at git commit `23e8d0f9e0d6c5a9e4506c20ae0430f53b05e6e6`, before any --final run. Final runs are made once per baseline and never repeated after seeing results (a forced re-run is logged in research/decisions.md as FINAL-RERUN).

| file | sha256 |
|---|---|
| `experiments/configs/EXP-106-tf-final.yaml` | `ebc5fbff521da07d004523b7b5a1b99dedbac385925830a0596837f97a36b9c3` |
| `experiments/configs/EXP-113-final.yaml` | `d6211c25b015b88459e6c4f83b1e0e4be206bb0163b92468a2a35dc079076c1e` |
| `experiments/configs/EXP-106-tf-A-tuned.yaml` | `5b51166b0bf6c284b0dd9a16c0c9b6de372a76db6c514762760b361d40b3cc42` |
| `experiments/configs/EXP-106-tf-B-tuned.yaml` | `a6cac94ca0b2e6464f69e2977eb96d9046116bdb5f7c2b56bc00a95969db653c` |
| `experiments/configs/EXP-106-tf-C-tuned.yaml` | `cd700ac79ad7901122ef7a6e23bc5a5a2e56f88abcad711f4ba99a2feeec13b9` |
| `experiments/configs/EXP-106-tf-T5-tuned.yaml` | `188d0716cb96dfc26bc292e635f96a2e494f835a1d955f31ae2d0314fae0931d` |
| `experiments/configs/EXP-009.yaml` | `fe949b9cb9fc2074c8d649e7bfdab9d3c13c8042ebb9b40107ef6b538515e29a` |
| `experiments/configs/splits.yaml` | `96666efd2da333cffab20c1f4ce8a567481d8fb5da5724a2e9757bd40e5c6955` |
| `experiments/configs/v_columns.yaml` | `34909dc424a2db19cf8684368213847dc2edeff159deed7e07e7ba8c62c04e7b` |
| `research/preregistration_sprint5.md` | `1fe2a1ac11a05baf8771bfac120116020533e8a72d639ed2ee1b6e9c50e2166c` |

## Data files (D112)

Environment at freeze: VAULTIC_DATA_DIR = `E:/old work/fyp 11/fraud-detection/data`; VAULTIC_RAW_DIR = `unset`.

| file | bytes | sha256 |
|---|---|---|
| `E:/old work/fyp 11/fraud-detection/data/interim/tabformer/subsample.parquet` | 62963784 | `753f82eaed464a292618ce912e3dd614057fe5d674f4ba40fc22602ca85e29e3` |
| `E:/old work/fyp 11/fraud-detection/data/interim/tabformer/subsample.json` | 1372 | `7cb490832c6111f4579a53670e844bbc04620ac9ff60dcd30309d4a8117656d2` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-A-card.parquet` | 34809471 | `9e4ae4719703162dc5550f2744a0462e54dc1416c77a2b4fd945a2fbcf70fa85` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-A-card_merchant.parquet` | 48350364 | `9e355d164b4921f6e857c1aaf3e6fc7a77cceec654098a4e06a3070e2c9b03ea` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-A.parquet` | 58318191 | `c9fd9ce2a3dc3a7e65c30b792b6c19a912e7a3a017bc412222371c555f17ebde` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-B-card.parquet` | 44263859 | `d3707179bf1c9150ddeb8ee8babc4801626db2b9f6c6a70a1aaa695ab6f41970` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-B-card_merchant.parquet` | 60898743 | `d7d5665b15305400cd037662b9d36c486e218959534b150046e1c5b6e522fe11` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-B-L0.parquet` | 76956102 | `1cd6d4889cf1b13a0977fba388d0e28951f346bdf3f0c1540d9a1b211b53919b` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-B-L60.parquet` | 73085987 | `0cd2bc30e548c92cd5753f0c76e24b1f12efd31809dedf5bca94200acf1639ad` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-B-L7.parquet` | 73292087 | `41504de59ec953408e4878ea10dbfba090221ebffdfd64dd6b7f279cc83e5107` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-B.parquet` | 73208299 | `6f964cbe61cb27c1d54f3b93b3a4bdb4029f939107dee67a099dbb308b368994` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-C-card.parquet` | 47825790 | `78ccca65963dd8ee4d3baf0166cbbda92df387ba2c333709f4ab627ce07ccdbd` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-C-card_merchant.parquet` | 67803767 | `86a086e13d3cf43046866d4114658a26d1abf84d956da4a7c0fbbb82226652bc` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-C-L0.parquet` | 90188887 | `ca30e6e78a74d7c97f6fc65da31761c5d1c988cff2154dcd97cb0692b47cbec6` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-C-L60.parquet` | 86311680 | `3e74965c7d65c582e5dfc61810889e20f1a94951c9f08bac211b2bf31dcce89f` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-C-L7.parquet` | 86523200 | `6a82ef80207aec44a51d94a876c0f9db2da8c569ca1577bbbc3f6dc7b39b45bb` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/graph-C.parquet` | 86434584 | `f7eaac68df677ceabed30857f9d75ff42c070b3fd40efe031483e7bfca93c723` |
| `E:/old work/fyp 11/fraud-detection/data/features/tabformer/t5.parquet` | 103724062 | `5cfff2f0ebc52752c3599f5ed8691b420ad1c03e5b9f4177afbd0e0026040066` |
| `E:/old work/fyp 11/fraud-detection/data/interim/merged.parquet` | 84177147 | `0be2b559a3840e7df589ac0a8ac7cad1c0b1f28331a5eac0fa94c59c79035fee` |
| `E:/old work/fyp 11/fraud-detection/data/interim/uids.parquet` | 9805651 | `ebba50931df3b801ae96d4894eb04745aac3ee39027849ec2acbee7ee80d3b0e` |
| `E:/old work/fyp 11/fraud-detection/data/features/base_features_uid.parquet` | 17117352 | `7eb2ff73088704c5302db18812682bd5662bc50d2a39c0783f029de409fcfad5` |
| `E:/old work/fyp 11/fraud-detection/experiments/runs/EXP-009/20261008-211052-888539/predictions.parquet` | 9217943 | `9512f4918d07a1d7b2ed11a3736929e067c83c6489458265ce647761346ee224` |
| `E:/old work/fyp 11/fraud-detection/experiments/runs/EXP-009/20261008-211052-888539/metrics.json` | 5813 | `31afab8c8486d369acf56e108de054eff34402d6a71cdab394327fe5ecad3741` |
| `E:/old work/fyp 11/fraud-detection/data/interim/view_table_d95.parquet` | 33521161 | `99c73606053607080d75196ea25df8c081a5ad08ccdaf7ad1f95cdab54240f6f` |
| `E:/old work/fyp 11/fraud-detection/data/interim/demo_final_bundle.parquet` | 23191705 | `1480e4c9aeadd641d5b8ad4caf323369341a5a3ddd1adb8bbf49c31c50e08356` |
| `E:/old work/fyp 11/fraud-detection/data/interim/demo_final_bundle.parquet.TEST_DATA.json` | 274 | `98da49747a79c92a40140659996d3057a39118270c41f9e02e893fd42ababd70` |

## Library versions per environment (D114)

| library | version |
|---|---|
| library `.venv:python` | `3.11.9` |
| library `.venv:numpy` | `1.26.4` |
| library `.venv:pandas` | `2.2.3` |
| library `.venv:scikit-learn` | `1.3.2` |
| library `.venv:scipy` | `1.17.1` |
| library `.venv:xgboost` | `2.0.3` |
| library `.venv:pyarrow` | `25.0.1` |
| library `.venv:optuna` | `5.0.0` |
| library `.venv:lightgbm` | `4.7.0` |
| library `.venv:pyyaml` | `6.0.3` |
| library `.venv:matplotlib` | `3.11.2` |
| library `.venv:torch` | `not installed` |
| library `.venv:torch_geometric` | `not installed` |
| library `.venv:psutil` | `7.2.2` |
