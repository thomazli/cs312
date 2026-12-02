"""Run trainer and connectivity checks in the repository's pinned Linux image."""
from pathlib import Path

import modal
from modal_utils import build_image, MODAL_ENVIRONMENT

app = modal.App("a3-p1-checks")


@app.function(image=build_image(), cpu=2, timeout=600)
def checks():
    import io
    import unittest
    import torch
    torch.set_num_threads(1)
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover("tests", pattern="test_a3_trainer.py")
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    return dict(passed=result.wasSuccessful(), tests=result.testsRun, log=stream.getvalue(),
                torch_version=torch.__version__)


if __name__ == "__main__":
    import json
    with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT):
        result = checks.remote()
    folder = Path(__file__).resolve().parent / "results" / "p1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tests.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["log"])
    raise SystemExit(0 if result["passed"] else 1)
