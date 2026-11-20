# D15: SignCLIP retrained on our ASL-Citizen archives

Specified in the analysis plan (D15) before any run.

- **Code.** `third_party/signclip-fairseq`: J22Melody/fairseq, commit a819944, a separate clone, not tracked here.
- **Paths.** Set `hypret_npz_root` and `hypret_cache_meta` in `patch/projects/*.yaml` to your ASL-Citizen landmark folder and `cache/asl_meta.json` before copying them into the clone.
- **Changes to it.** A copy of every change is in `patch/`:
  - `mmpt/processors/dsprocessor_hypret.py`: new meta processor that reads our archives;
  - `mmpt/processors/__init__.py`: one import line;
  - `projects/retri/hypret/*.yaml`: the recipe `signclip_asl/asl_citizen_scratch.yaml` with the registered changes.
  - Diff any of these against `projects/retri/signclip_asl/`.
- **Environment.** a separate conda environment:
  - torch 2.6.0, transformers 4.25.1, fairseq 0.12.2 (PyPI);
  - mmpt from the clone, by working directory.
  - The fork's own fairseq does not build here (system GCC 8, torch needs 9 or later). Training runs with PyPI
    fairseq 0.12.2. The fork's README says the fairseq package needs no changes.
- **Pipeline.** `scripts/run_signclip.sh`, which calls `embed_signclip.py` and `score_signclip.py`.
- **Outputs.** `runs/SignCLIP_noface_s{seed}/`.
