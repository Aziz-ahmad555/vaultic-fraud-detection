# Frozen configs for the Sprint 4 final runs (E6, E7, EXP-130; D249, D258)

Frozen 2026-11-30T22:36:04 at git commit `011c83d88bfada77d19210d4fa6bfd9d3f79e209`, before any --final run. Final runs are made once per baseline and never repeated after seeing results (a forced re-run is logged in research/decisions.md as FINAL-RERUN).

| file | sha256 |
|---|---|
| `experiments/configs/EXP-106-final.yaml` | `8a44d28de546dccbad3269e2161685226215ef44abd9845353d0617bddd9b7cb` |
| `experiments/configs/EXP-107-final.yaml` | `69744400dcc9a4f83e85a1ca10b43d93100fc530c7d34c97ce77179a6fb8f2dc` |
| `experiments/configs/EXP-130-final.yaml` | `66b195b135cc91dac1bf297649a51cc8ae4ea03d7adebf7751afa0e0965d0932` |
| `experiments/configs/EXP-106-A-tuned.yaml` | `4ccd5b3246ff05a8449a5017a968e3c98f67763defb069ba003f4e68bf70d99e` |
| `experiments/configs/EXP-106-B-tuned.yaml` | `18d45717866cf3a6f03b72687e041292263c234b46dd6929a2b7540be2f3ab6a` |
| `experiments/configs/EXP-106-C-tuned.yaml` | `b95c762b74979e620427d882c041b90cce8ac1de7875fb419069564f9786e4d4` |
| `experiments/configs/EXP-107-xgb-tuned.yaml` | `e5a46b50a7853b21166c76b9ea1eae607ec1dc0390b1beb7eb42cfe24dbb8737` |
| `experiments/configs/EXP-009.yaml` | `fe949b9cb9fc2074c8d649e7bfdab9d3c13c8042ebb9b40107ef6b538515e29a` |
| `experiments/configs/splits.yaml` | `96666efd2da333cffab20c1f4ce8a567481d8fb5da5724a2e9757bd40e5c6955` |
| `experiments/configs/v_columns.yaml` | `34909dc424a2db19cf8684368213847dc2edeff159deed7e07e7ba8c62c04e7b` |
| `research/preregistration_sprint4.md` | `68d8fccf1ae664508b7c72728b4df280304c20fb0e5fc5ea13b2132569a5aaaa` |
| `research/tables/rings/rings_dev.json` | `3d62387a36e7d651c198e819acb29f0875733c5c12cc243528382557ab4e4350` |
| `research/tuning_E7-gnn.json` | `15a6b61e12e164b30f980621768a41ea10470693e327a5acaa07a781a12a7a23` |

## Data files (D112)

Environment at freeze: VAULTIC_DATA_DIR = `E:/old work/fyp 11/fraud-detection/data`; VAULTIC_RAW_DIR = `unset`.

| file | bytes | sha256 |
|---|---|---|
| `E:/old work/fyp 11/fraud-detection/data/interim/merged.parquet` | 84177147 | `0be2b559a3840e7df589ac0a8ac7cad1c0b1f28331a5eac0fa94c59c79035fee` |
| `E:/old work/fyp 11/fraud-detection/data/interim/uids.parquet` | 9805651 | `ebba50931df3b801ae96d4894eb04745aac3ee39027849ec2acbee7ee80d3b0e` |
| `E:/old work/fyp 11/fraud-detection/data/features/anomaly_uid.parquet` | 9638403 | `d453c67317eb1fa5e5d53f56c096397cd49b98c79055f9208188d03ba6ea8c71` |
| `E:/old work/fyp 11/fraud-detection/data/features/base_features_uid.parquet` | 17117352 | `7eb2ff73088704c5302db18812682bd5662bc50d2a39c0783f029de409fcfad5` |
| `E:/old work/fyp 11/fraud-detection/data/features/base_features_uid2.parquet` | 14928891 | `5058eaea910d6253b3276c2b5cf07d1105b7724b0059b3d8fe47df043f3aa0b0` |
| `E:/old work/fyp 11/fraud-detection/data/features/behavioral_uid.parquet` | 25681372 | `ddd3e870714db35ed88e2ee735164aca0d8da0d6faef6720c6fe8405420f2082` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-A-card_device_uid.parquet` | 9727574 | `b9030994c61517052123e005d957fc5fb64f9e8f71f9b78c29eae3e65a8849c9` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-A-device_uid.parquet` | 6224270 | `91245cfb63928afafe3cee1ceaba6e9d39108f94ec8b37f8ef6f53d090b47db6` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-A_uid.parquet` | 14131613 | `215e1054cce2b358b39e3f33d775a354cea9d930a581f9cabb4d21bdec9d12f5` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-B-card_device_uid.parquet` | 10165319 | `8364376c2a99275444f1d223004cdfbac46b18bf70c525ddf30031b1c901f114` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-B-device_uid.parquet` | 6212467 | `7d8c16d7dcd55e1ed5af489d073a3e6c69d2fef5ed4b20ddfcb9c4ebf7678278` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-B-L0_uid.parquet` | 23847290 | `90206cc9ccff81362d1a4236d9ef838d83d9fed80f7c60c13e1cc0b978ad26f2` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-B-L60_uid.parquet` | 16034884 | `4e2285c813fc709f7706cc5c0a0955b184bceaa0c3f21281cd1877256bdbc2cd` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-B-L7_uid.parquet` | 19500883 | `81432bdb4a71bf8467284bede945e4ede9d0524e2e102bdb2bc23330b0fc2c5b` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-B_uid.parquet` | 17585967 | `bac10b5c229fab65609428ff23d38ca15416f846ac4c6e027c3309dfd497e99a` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-C-card_device_uid.parquet` | 12466811 | `206b20e635317a958164947bcae756b2ea7fc4abbfc5eb68673e1fae353c01fc` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-C-device_uid.parquet` | 6745332 | `4c1d1dfc65000227417d33b13ae1decd39f80a1436234822bec336cef6cb2976` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-C-L0_uid.parquet` | 32237234 | `ce1c211d4761f370b165437ed57011414bb0711372d091a0483e48319bfb5fef` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-C-L60_uid.parquet` | 24317683 | `0b2ebea4dc64218c071027c4392c3cc794a034962a9c33567fb29d77721fdd6c` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph-C-L7_uid.parquet` | 27875583 | `7e331493baaa159f7d716e9e65f7412649348bc30552e21496ea67ef1e82f200` |
| `E:/old work/fyp 11/fraud-detection/data/features/graph_uid.parquet` | 25914794 | `c58d7c1d85050fd8a7c5857b84a386ef10c6899f4bd9ff8513285ff34311f0f2` |
| `E:/old work/fyp 11/fraud-detection/data/features/sequence_uid.parquet` | 41240190 | `2109ecc344edb5534951f855baa8d0c5492e06dabc5bb8ab83e475bc1e53626a` |
| `E:/old work/fyp 11/fraud-detection/experiments/runs/EXP-009/20261008-211052-888539/predictions.parquet` | 9217943 | `9512f4918d07a1d7b2ed11a3736929e067c83c6489458265ce647761346ee224` |
| `E:/old work/fyp 11/fraud-detection/experiments/runs/EXP-009/20261008-211052-888539/metrics.json` | 5813 | `31afab8c8486d369acf56e108de054eff34402d6a71cdab394327fe5ecad3741` |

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
| library `.venv-torch:python` | `3.11.9` |
| library `.venv-torch:numpy` | `1.26.4` |
| library `.venv-torch:pandas` | `2.2.3` |
| library `.venv-torch:scikit-learn` | `1.3.2` |
| library `.venv-torch:scipy` | `1.17.1` |
| library `.venv-torch:xgboost` | `not installed` |
| library `.venv-torch:pyarrow` | `25.0.1` |
| library `.venv-torch:optuna` | `5.0.0` |
| library `.venv-torch:lightgbm` | `not installed` |
| library `.venv-torch:pyyaml` | `6.0.3` |
| library `.venv-torch:matplotlib` | `not installed` |
| library `.venv-torch:torch` | `2.14.1+cpu` |
| library `.venv-torch:torch_geometric` | `2.8.1` |
| library `.venv-torch:psutil` | `7.2.2` |
