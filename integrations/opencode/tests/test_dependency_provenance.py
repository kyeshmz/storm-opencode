import importlib.metadata
import inspect
import json
from pathlib import Path
import sysconfig
import tomllib
from urllib.parse import unquote, urlparse

import knowledge_storm
from knowledge_storm.collaborative_storm.engine import CoStormRunner

from run_costorm import HERE, REPO, UPSTREAM_COMMIT


def test_dependency_imports_the_forks_local_upstream_source():
    assert Path(knowledge_storm.__file__).resolve() == REPO / "knowledge_storm/__init__.py"
    assert Path(inspect.getfile(CoStormRunner)).resolve() == REPO / "knowledge_storm/collaborative_storm/engine.py"
    distribution = next(
        dist for dist in importlib.metadata.distributions(path=[sysconfig.get_path("purelib")])
        if dist.metadata["Name"] == "knowledge-storm"
    )
    assert distribution.version == "1.1.1"
    direct = json.loads(distribution.read_text("direct_url.json"))
    assert direct["dir_info"]["editable"] is True
    assert Path(unquote(urlparse(direct["url"]).path)).resolve() == REPO


def test_lock_pins_local_storm_and_existing_runtime_versions():
    packages = {p["name"]: p for p in tomllib.loads((HERE / "uv.lock").read_text())["package"]}
    assert packages["knowledge-storm"]["source"] == {"editable": "../../"}
    assert packages["knowledge-storm"]["version"] == "1.1.1"
    assert packages["torch"]["version"] == "2.10.0+cpu"
    assert packages["torch"]["source"] == {"registry": "https://download.pytorch.org/whl/cpu"}
    assert packages["dspy-ai"]["version"] == "2.4.9"
    assert packages["sentence-transformers"]["version"] == "5.7.0"
    assert packages["setuptools"]["version"] == "80.10.2"
    assert UPSTREAM_COMMIT == "fb951af7744dab086e34962e9bc6fe878e145f83"
