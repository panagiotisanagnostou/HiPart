from __future__ import unicode_literals
from distutils import dir_util
from HiPart import __utility_functions as uf
from HiPart import interactive_visualization as int_viz
from HiPart import visualizations as viz
from HiPart.clustering import DePDDP
from HiPart.clustering import IPDDP
from HiPart.clustering import KMPDDP
from HiPart.clustering import PDDP
from HiPart.clustering import BisectingKmeans
from HiPart.clustering import MDH
from scipy.spatial import distance_matrix
from types import SimpleNamespace

import json
import numpy as np
import os
import pickle
import pytest


@pytest.fixture
def datadir(tmpdir, request):
    """
    Fixture responsible for searching a folder with the same name of test
    module and, if available, moving all contents to a temporary directory so
    tests can use them freely.
    """
    filename = request.module.__file__
    test_dir, _ = os.path.splitext(filename)

    if os.path.isdir(test_dir):
        dir_util.copy_tree(test_dir, str(tmpdir))

    return tmpdir


@pytest.mark.parametrize("algorithm, parameters", [
    (DePDDP, {}),
    (IPDDP, {}),
    (KMPDDP, {}),
    (PDDP, {}),
    (BisectingKmeans, {}),
    (MDH, {"random_state": 0}),
])
def test_return_type(datadir, algorithm, parameters):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    new_obj = algorithm(
        max_clusters_number=3,
        **parameters,
    ).fit(data_import["data"])
    assert isinstance(new_obj, algorithm)


def test_depddp_parameter_errors():
    success_score = 0

    algorithm = DePDDP()
    success_score += 1 if isinstance(algorithm.bandwidth_scale, float) else 0
    success_score += 1 if isinstance(algorithm.percentile, float) else 0

    try:
        DePDDP(bandwidth_scale=-5)
    except Exception:
        success_score += 1
    try:
        DePDDP(percentile=.8)
    except Exception:
        success_score += 1

    assert success_score == 4


def test_ipddp_parameter_errors(datadir):
    success_score = 0

    algorithm = IPDDP()
    success_score += 1 if isinstance(algorithm.percentile, float) else 0

    try:
        IPDDP(percentile=.8)
    except Exception:
        success_score += 1

    assert success_score == 2


def test_kmpddp_parameter_errors(datadir):
    success = 0

    algorithm = KMPDDP(random_state=123)
    success += 1 if isinstance(algorithm.random_state, int) else 0

    try:
        KMPDDP(random_state=.8)
    except Exception:
        success += 1

    assert success == 2


def test_pddp_parameter_errors(datadir):
    success_score = 0

    algorithm = PDDP()
    success_score += 1 if isinstance(algorithm.decomposition_method, str) else 0
    success_score += 1 if isinstance(algorithm.max_clusters_number, int) else 0
    success_score += 1 if isinstance(algorithm.min_sample_split, int) else 0
    success_score += 1 if isinstance(algorithm.visualization_utility, bool) else 0
    success_score += 1 if isinstance(algorithm.distance_matrix, bool) else 0

    try:
        PDDP(decomposition_method="abc")
    except Exception:
        success_score += 1
    try:
        PDDP(max_clusters_number=-5)
    except Exception:
        success_score += 1
    try:
        PDDP(min_sample_split=-5)
    except Exception:
        success_score += 1
    try:
        PDDP(visualization_utility=5)
    except Exception:
        success_score += 1
    try:
        tmp = PDDP(
            decomposition_method="tsne",
        )
        tmp.visualization_utility = True
    except Exception:
        success_score += 1
    try:
        PDDP(distance_matrix=5)
    except Exception:
        success_score += 1
    try:
        obj = PDDP()
        obj.output_matrix = np.array([1, 2, 3])
    except Exception:
        success_score += 1
    try:
        obj = PDDP()
        obj.labels_ = np.array([1, 2, 3])
    except Exception:
        success_score += 1

    assert success_score == 13


def test_bisecting_kmeans_parameter_errors():
    success_score = 0

    algorithm = BisectingKmeans(random_state=5)
    success_score += 1 if isinstance(algorithm.random_state, int) else 0

    try:
        BisectingKmeans(random_state=.8)
    except Exception:
        success_score += 1

    assert success_score == 2


def test_mdh_parameter_errors():
    success_score = 0

    algorithm = MDH(random_state=5)
    success_score += 1 if isinstance(algorithm.max_iterations, int) else 0
    success_score += 1 if isinstance(algorithm.k, float) else 0
    success_score += 1 if isinstance(algorithm.percentile, float) else 0
    success_score += 1 if isinstance(algorithm.random_state, int) else 0

    try:
        MDH(max_iterations=-5)
    except Exception:
        success_score += 1
    try:
        MDH(k=-.8)
    except Exception:
        success_score += 1
    try:
        MDH(percentile=.8)
    except Exception:
        success_score += 1
    try:
        MDH(random_state=.8)
    except Exception:
        success_score += 1

    assert success_score == 8


@pytest.mark.parametrize("algorithm, parameters", [
    (DePDDP, {}),
    (IPDDP, {}),
    (KMPDDP, {}),
    (PDDP, {}),
    (BisectingKmeans, {}),
    (MDH, {"random_state": 0}),
])
def test_labels_return_type_and_form(datadir, algorithm, parameters):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    results = algorithm(
        max_clusters_number=3,
        **parameters,
    ).fit_predict(data_import["data"])
    assert isinstance(results, np.ndarray) and results.ndim == 1


def test_mdh_projections(datadir):
    np.random.seed(0)
    data = np.random.normal(size=(100, 2), loc=0, scale=0.001)

    results = MDH(
        max_clusters_number=3,
        random_state=0,
    ).fit_predict(data)
    assert isinstance(results, np.ndarray) and results.ndim == 1


@pytest.mark.parametrize("algorithm", [DePDDP, IPDDP, KMPDDP, PDDP])
def test_distance_matrix_executions(datadir, algorithm):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    dist_matrix = distance_matrix(data_import["data"], data_import["data"])

    success_score = 0

    try:
        algorithm(
            decomposition_method="mds",
            max_clusters_number=3,
            distance_matrix=False,
        ).fit(dist_matrix)
    except Exception:
        success_score += 1
    try:
        algorithm(
            decomposition_method="pca",
            max_clusters_number=3,
            distance_matrix=True,
        ).fit(dist_matrix)
    except Exception:
        success_score -= 1
    try:
        tmp = algorithm(
            decomposition_method="pca",
            max_clusters_number=3,
            distance_matrix=True,
        )
        tmp.decomposition_method = "pca"
        tmp.fit(dist_matrix)
    except Exception:
        success_score += 1
    try:
        algorithm(
            decomposition_method="mds",
            max_clusters_number=3,
            distance_matrix=True,
        ).fit(data_import["data"])
    except Exception:
        success_score += 1

    assert success_score == 3


@pytest.mark.parametrize("algorithm, parameters, control", [
    (MDH, {}, "MDH"),
    (DePDDP, {}, "DePDDP_pca"),
    (IPDDP, {}, "IPDDP_pca"),
    (KMPDDP, {}, "KMPDDP_pca"),
    (PDDP, {}, "PDDP_pca"),
    (IPDDP, {"decomposition_method": "ica"}, "IPDDP_ica"),
    (DePDDP, {"decomposition_method": "kpca"}, "DePDDP_kpca"),
    (IPDDP, {"decomposition_method": "kpca"}, "IPDDP_kpca"),
    (KMPDDP, {"decomposition_method": "kpca"}, "KMPDDP_kpca"),
    (PDDP, {"decomposition_method": "kpca"}, "PDDP_kpca"),
])
def test_results(datadir, algorithm, parameters, control):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    matrix_control = data_import[control]

    matrix_test = algorithm(
        max_clusters_number=3,
        random_state=0,
        **parameters,
    ).fit(data_import["data"]).output_matrix
    assert np.sum(matrix_test == matrix_control) == 400


def test_ipddp_tsne_results(datadir):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    try:
        _ = IPDDP(
            decomposition_method="tsne",
            max_clusters_number=3,
            random_state=0,
        ).fit(data_import["data"]).output_matrix
        assert True
    except Exception:
        assert False


def test_pddp_mds_results(datadir):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    dist_matrix = distance_matrix(data_import["data"], data_import["data"])

    matrix_control = data_import["PDDP_mds"]

    matrix_test = PDDP(
        decomposition_method="mds",
        max_clusters_number=3,
        distance_matrix=True,
        random_state=0,
    ).fit(dist_matrix).output_matrix
    assert np.sum(matrix_test == matrix_control) == 400


@pytest.mark.parametrize("algorithm, clusters", [
    (DePDDP, 3),
    (PDDP, 3),
    (BisectingKmeans, 3),
    (KMPDDP, 3),
    (IPDDP, 3),
    (IPDDP, 7),
    (IPDDP, 2),
])
def test_split_visualization_plot(datadir, algorithm, clusters):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = algorithm(max_clusters_number=clusters).fit(data_import["data"])
    try:
        viz.split_visualization(clustering)
        assert True
    except Exception:
        assert False


@pytest.mark.parametrize("mdh_split_plot", [True, False])
def test_split_visualization_plot_mdh(datadir, mdh_split_plot):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = MDH(
        max_clusters_number=3,
        random_state=0,
    ).fit(data_import["data"])
    try:
        viz.split_visualization(clustering, mdh_split_plot=mdh_split_plot)
        assert True
    except Exception:
        assert False


def test_split_visualization_type_error():
    try:
        viz.split_visualization(np.array([1, 2, 3]))
        assert False
    except Exception:
        assert True


@pytest.mark.parametrize("algorithm", [DePDDP, IPDDP])
def test_split_visualization_value_error(datadir, algorithm):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = algorithm(
        max_clusters_number=3,
        visualization_utility=False,
    ).fit(data_import["data"])

    try:
        viz.split_visualization(clustering)
        assert False
    except Exception:
        assert True


def test_dendrogram_visualization(datadir):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)
    success_score = 0

    clustering = DePDDP(max_clusters_number=3).fit(data_import["data"])

    new_plot = viz.dendrogram_visualization(clustering)
    if isinstance(new_plot, dict):
        success_score += 1

    new_plot = viz.dendrogram_visualization(clustering, above_threshold_color="C1")
    if isinstance(new_plot, dict):
        success_score += 1

    new_plot = viz.dendrogram_visualization(clustering, default_coloring=False)
    if isinstance(new_plot, dict):
        success_score += 1

    assert success_score == 3


def test_dendrogram_visualization_type_error(datadir):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = IPDDP(max_clusters_number=3).fit(data_import["data"])

    success_score = 0

    try:
        viz.dendrogram_visualization(np.array([1, 2, 3]))
    except Exception:
        success_score += 1

    try:
        viz.dendrogram_visualization(clustering, color_threshold=0.5)
    except Exception:
        success_score += 1

    assert success_score == 2


def test_linkage(datadir):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = DePDDP(max_clusters_number=3).fit(data_import["data"])
    links = viz.linkage(clustering)

    assert isinstance(links, np.ndarray)


def test_create_linkage(datadir):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)
    success_score = 0

    clustering = DePDDP(max_clusters_number=3).fit(data_import["data"])
    _, _, multiples, seq_check = uf.create_linkage(tree_in=clustering.tree, color_keys=True, debug=True)
    if multiples == 0:
        success_score += 1

    if seq_check:
        success_score += 1

    assert success_score == 2


def test_linkage_type_error():
    try:
        viz.linkage(np.array([1, 2, 3]))
        assert False
    except Exception:
        assert True


def test_utility_functions():
    success = 0

    try:
        uf.execute_decomposition_method(
            np.array([[1, 2, 3], [4, 5, 6]]),
            "tsne",
            True,
            {},
        )
    except Exception:
        success += 1
    try:
        uf.execute_decomposition_method(
            np.array([[1, 2, 3], [4, 5, 6]]),
            "asdf",
            False,
            {},
        )
    except Exception:
        success += 1

    assert success == 2


@pytest.mark.parametrize("algorithm", [DePDDP, IPDDP, KMPDDP, PDDP, MDH])
def test_cannot_split_errors(datadir, algorithm):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    with pytest.raises(RuntimeError):
        algorithm(
            max_clusters_number=3,
            min_sample_split=1000,
        ).fit(data_import["data"])


def test_bisecting_kmeans_cannot_split(datadir):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = BisectingKmeans(
        max_clusters_number=3,
        min_sample_split=1000,
    ).fit(data_import["data"])
    assert isinstance(clustering, BisectingKmeans)


def test_utility_functions_edge_cases():
    # Very large values can not be centered precisely
    with pytest.warns(UserWarning):
        uf.center_data(np.array([[1e20], [1e20 + 1e5], [3.0]]))

    # A zero projection vector gives no density estimation
    data = np.random.default_rng(0).normal(size=(300, 2))
    assert len(uf.initialize_b(np.zeros(3), data)) == 0


# %% Interactive visualization (executed without a server or a browser)
def _int_viz_cache(obj, tmpdir):
    # Recreate the temporary files the interactive visualization works on
    paths = {
        "input_object": str(tmpdir.join("input.inv")),
        "new_input_object": str(tmpdir.join("new_input.inv")),
        "figure_path": str(tmpdir.join("figure.png")),
    }
    for key in ["input_object", "new_input_object"]:
        with open(paths[key], "wb") as obj_file:
            pickle.dump(obj, obj_file)
    return json.dumps(paths)


def _int_viz_trigger(monkeypatch, prop_id):
    # Imitate the dash callback context of the element that was triggered
    monkeypatch.setattr(
        int_viz.dash,
        "callback_context",
        SimpleNamespace(triggered=[{"prop_id": prop_id}]),
    )


def test_interactive_visualization_input_errors(datadir):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    with pytest.raises(TypeError):
        int_viz.main(MDH(max_clusters_number=3).fit(data_import["data"]))

    with pytest.raises(ValueError):
        int_viz.main(
            PDDP(
                max_clusters_number=3,
                visualization_utility=False,
            ).fit(data_import["data"])
        )


def test_interactive_visualization_main(datadir, monkeypatch):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = DePDDP(max_clusters_number=3).fit(data_import["data"])

    cache = {}
    monkeypatch.setattr(int_viz.webbrowser, "open", lambda *args, **kw: None)
    monkeypatch.setattr(
        int_viz.app,
        "run",
        lambda **kw: cache.update(json.loads(int_viz.app.layout.children[-1].data)),
    )

    results = int_viz.main(clustering)
    assert isinstance(results, DePDDP)
    assert np.all(results.labels_ == clustering.labels_)
    # The temporary files are deleted at the end of the execution
    assert len(cache) == 3
    assert not any(os.path.exists(path) for path in cache.values())


def test_interactive_visualization_next_free_port():
    port = int_viz._next_free_port(8050)
    assert 8050 <= port <= 65535

    with pytest.raises(IOError):
        int_viz._next_free_port(10, max_port=5)


@pytest.mark.parametrize("algorithm", [DePDDP, IPDDP, KMPDDP, PDDP])
def test_interactive_visualization_menu(datadir, monkeypatch, algorithm):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = algorithm(max_clusters_number=3).fit(data_import["data"])
    cache = _int_viz_cache(clustering, datadir)

    for pathname in ["/", "/clustering_results", "/splitpoint_manipulation"]:
        div = int_viz.display_menu(pathname, cache)
        assert isinstance(div, int_viz.html.Div)

    # The shutdown page schedules the interruption of the server
    timers = []

    class Timer:
        def __init__(self, interval, function):
            timers.append((interval, function))
            self.daemon = False

        def start(self):
            pass

    monkeypatch.setattr(int_viz.threading, "Timer", Timer)
    div = int_viz.display_menu("/shutdown", cache)
    assert isinstance(div, int_viz.html.Div)
    assert timers == [(1.0, int_viz._thread.interrupt_main)]


@pytest.mark.parametrize("algorithm", [DePDDP, PDDP])
def test_interactive_visualization_splitpoint_callback(
    datadir, monkeypatch, algorithm
):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = algorithm(max_clusters_number=4).fit(data_import["data"])
    cache = _int_viz_cache(clustering, datadir)

    page = int_viz._Splitpoint_Manipulation(json.loads(cache)["new_input_object"])
    figure = page.children[2].children[0].figure.to_dict()
    splitpoint = page.children[3].children[1].value

    arguments = [cache, figure, 0, 2, {"0": "0", "1": "1", "2": "2"}]
    arguments += [splitpoint + 0.1, splitpoint - 5, splitpoint + 5, {}, 1]

    for prop_id in [
        "splitView.value",
        "splitpoint_Manipulation.value",
        "splitpoint_Man_apply.n_clicks",
        ".",
    ]:
        _int_viz_trigger(monkeypatch, prop_id)
        output = int_viz.Splitpoint_Manipulation_Callback(*arguments)
        assert len(output) == 7
        assert isinstance(output[0], int_viz.dcc.Graph)

    # The apply button saves the new split-point on the manipulated object
    with open(json.loads(cache)["new_input_object"], "rb") as obj_file:
        manipulated = pickle.load(obj_file)
    assert manipulated.tree.get_node(0).data["splitpoint"] == pytest.approx(
        splitpoint + 0.1
    )


def test_interactive_visualization_kmeans_centers(datadir):
    with open(datadir.join('test_data.dump'), "rb") as inf:
        data_import = pickle.load(inf)

    clustering = KMPDDP(max_clusters_number=3).fit(data_import["data"])
    cache = _int_viz_cache(clustering, datadir)

    data_matrix, splitpoint, _, _ = int_viz._data_preparation(
        json.loads(cache)["new_input_object"], 0
    )
    figure = int_viz._int_make_scatter_n_marginal_scatter(
        data_matrix,
        splitpoint,
        {"cluster": ["0", "1", "2"]},
        {"0": "#000000", "1": "#ffffff", "2": "#ff0000"},
        centers=np.array([-1, 1]),
    )
    assert "centers" in [trace.name for trace in figure.data]
    assert int_viz._convert_to_hex((1, 0, 0, 1)) == "#ff0000"
