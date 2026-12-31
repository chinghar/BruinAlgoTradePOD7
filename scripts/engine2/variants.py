"""US design: the three memory lengths at the normal cost. The kept one is run again with the stress case by run.py."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import run
if __name__ == "__main__":
    for h in (1, 3, 10):
        run.design(h, (("", (1.5, .005)),))
