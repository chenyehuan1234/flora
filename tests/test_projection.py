from engine.jobs import Task, execute
from engine.results import Embedding


def test_projection_matches_real_labels(workspace):
    from engine.config import RunConfig
    from engine.datasets.pipeline import Samples

    r = Embedding.model_validate(execute(Task(kind="embedding", projection="pca")))
    assert len(r.points) == r.total == 1797 and r.method == "pca"
    d = Samples(RunConfig(), "all")
    for x, y, c, i in r.points[::50]:
        assert 0 <= x <= 1 and 0 <= y <= 1 and c == d.raw(i)[1]
    assert r == Embedding.model_validate(execute(Task(kind="embedding", projection="pca")))
