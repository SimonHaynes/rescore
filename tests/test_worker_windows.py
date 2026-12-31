import importlib.util

from rescore.transcriber import labelled


def test_a_run_of_disbelieved_notes_is_not_sane():
    spec = importlib.util.spec_from_file_location("worker", labelled.WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    assert worker.sane([]) and worker.sane([0.9, 0.2, 0.8])
    assert not worker.sane([0.9] + [0.02] * 200)
