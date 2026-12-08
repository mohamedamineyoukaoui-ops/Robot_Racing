"""v5 launcher (self-contained: only this folder). Models: v5 (no split, cures, safety B), v51 (split), v52 (v5 +
safety A), v53 (v5.1 + safety A).

    Kaggle:       torchrun --nproc_per_node 2 train.py --model v5 --source raw --raw-folder /tmp/v5raw
    quick check:  py -3.13 train.py --model v52 --epochs 1 --limit 20 --name smoke_v52
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE in sys.path:
    sys.path.remove(HERE)
sys.path.insert(0, HERE)

if __name__ == "__main__":
    import trainer
    assert os.path.dirname(os.path.abspath(trainer.__file__)) == HERE, trainer.__file__
    trainer.main()
