# Models and tests

Run from this folder; results go to `out/`.

| Script | Data it needs | Time on 2 cores |
|---|---|---|
| `ask_policy.py`, `ask_context.py` | `data/dv/defaults_donations.tab` from Harvard Dataverse doi:10.7910/DVN/DHKQ7B (file 3224831, CC0) | 2 min |
| `wait_model.py` | `data/petfinder-mini/petfinder-mini.csv` from https://storage.googleapis.com/download.tensorflow.org/data/petfinder-mini.zip | 1 min |
| `steering_sim.mjs` | none, it imports the site's own rules | 5 min |
| `prep_images.py` then `train_pawcut.py` | `data/oxford/images` and `annotations` from the Oxford-IIIT Pet page; COCO is fetched by the script | 20 min + 50 min |
| `eval_pawcut.py` | the cache made by `prep_images.py` and `out/pawcut.pt` | 10 min |
| `export_pawcut.py out/pawcut.pt` | the trained model; writes `app/public/pawcut.paw` | seconds |
| `patch_paw.py dog_readout.json` | the trained model and the read-out from the notebook; writes `app/public/pawcut.paw` | seconds |
| `make_evidence.py angpaw_results.json wait_model.json` | the notebook output files; updates the numbers and the model on the site | seconds |
| `economics.py` | none | seconds |

Training settings used: `EP=5 SZ=224 BS=32 python3 train_pawcut.py`.

The trained weights are kept outside this archive (Drive file `PetFinder해커톤_모델가중치_이성권_261222.pt`). Save them as `out/pawcut.pt`.
