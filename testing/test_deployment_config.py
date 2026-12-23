"""
Consistency checks for the Docker / environment configuration.

These parse the files; they do NOT build or start containers. A real
`docker compose up --build` has to be run separately (see APPLY.md).
"""

import pathlib
import re

import yaml

from backend.config import Settings

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load(name):
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def merged_services():
    base, over = load("docker-compose.yml"), load("docker-compose.ollama.yml")
    services = {k: dict(v) for k, v in base["services"].items()}
    for name, svc in over["services"].items():
        if name in services:
            merged = dict(services[name])
            for key, val in svc.items():
                if isinstance(val, dict) and isinstance(merged.get(key), dict):
                    merged[key] = {**merged[key], **val}
                else:
                    merged[key] = val
            services[name] = merged
        else:
            services[name] = svc
    return services


def depends_on_names(svc):
    dep = svc.get("depends_on", {})
    return list(dep) if isinstance(dep, (list, dict)) else []


def test_default_stack_has_no_profile_gated_dependencies():
    services = load("docker-compose.yml")["services"]
    for name, svc in services.items():
        assert "profiles" not in svc, name
        for dep in depends_on_names(svc):
            assert dep in services, f"{name} depends on {dep}, which is not in the default stack"
            assert "profiles" not in services[dep], (name, dep)


def test_default_stack_does_not_point_at_an_ollama_container():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "ollama:11434" not in text
    api_env = load("docker-compose.yml")["services"]["api"]["environment"]
    assert api_env["LLM_PROVIDER"] == "${LLM_PROVIDER:-openai_compatible}"


def test_ollama_override_is_self_consistent():
    services = merged_services()
    api_env = services["api"]["environment"]
    assert api_env["LLM_PROVIDER"] == "ollama"
    host = re.match(r"https?://([^:/]+)", api_env["OLLAMA_BASE_URL"]).group(1)
    assert host in services, f"OLLAMA_BASE_URL host {host!r} is not a compose service"
    for dep in depends_on_names(services["api"]):
        assert dep in services, dep
    # the model that is pulled is the model the API asks for
    pull = services["ollama-pull"]["entrypoint"]
    assert pull[:2] == ["ollama", "pull"]
    default_model = Settings().ollama_model
    assert pull[2] == "${OLLAMA_MODEL:-%s}" % default_model
    assert api_env["OLLAMA_MODEL"] == "${OLLAMA_MODEL:-%s}" % default_model
    assert services["ollama-pull"]["environment"]["OLLAMA_HOST"].startswith(host + ":")


def test_env_example_is_a_valid_hosted_setup_with_no_secret():
    values = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            values[key] = val
    assert values["LLM_PROVIDER"] == "openai_compatible"
    assert values["LLM_API_BASE_URL"].startswith("https://")
    assert values["LLM_API_KEY"] == ""          # never ship a key
    assert "OLLAMA_BASE_URL" not in values      # localhost would break Docker


def test_readme_uses_the_compose_commands_that_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "--profile local-llm" not in readme
    assert "docker compose -f docker-compose.yml -f docker-compose.ollama.yml up --build" in readme
    assert "docker compose up --build" in readme
    assert (ROOT / "docker-compose.ollama.yml").exists()


def test_llm_config_problems():
    ok = Settings(llm_provider="ollama")
    assert ok.llm_config_problems() == []
    hosted = Settings(llm_provider="openai_compatible", llm_api_base_url="https://x/v1",
                      llm_api_key="k", llm_api_model="m")
    assert hosted.llm_config_problems() == []
    missing = Settings(llm_provider="openai_compatible", llm_api_base_url="", llm_api_key=" ",
                       llm_api_model="")
    problems = " ".join(missing.llm_config_problems())
    assert "LLM_API_BASE_URL" in problems and "LLM_API_KEY" in problems and "LLM_API_MODEL" in problems
    assert Settings(llm_provider="openia").llm_config_problems()
