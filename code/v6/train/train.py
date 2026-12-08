"""v6 launcher (self-contained: only this folder). Models: v60, v61, v62, v63 (trainer.py). It picks the
picture-change profile from the model (v63: v5's settings; the others: v6's) before anything is imported.

    Kaggle:       V6_INPUT=/kaggle/input torchrun --nproc_per_node 2 train.py --model v60 --deadline <unix time>
                  (a new session: the same command + --resume)
    quick check:  py -3.13 train.py --model v62 --steps 40 --limit 12 --val-every 20 --name smoke_v62
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE in sys.path:
    sys.path.remove(HERE)
sys.path.insert(0, HERE)

AUG_PROFILE = {"v63": "v5"}          # the operator, 2026-12-05: v6.3 = the control with v5's picture changes; others "v6"

if __name__ == "__main__":
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else ""
    os.environ.setdefault("V6_AUG_PROFILE", AUG_PROFILE.get(model, "v6"))   # before augment / settings are imported
    print(f"picture changes: profile {os.environ['V6_AUG_PROFILE']}", flush=True)
    import trainer
    assert os.path.dirname(os.path.abspath(trainer.__file__)) == HERE, trainer.__file__
    trainer.main()
