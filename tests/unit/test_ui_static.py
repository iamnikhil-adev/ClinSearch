"""Unit tests for static literature dashboard serving."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from clinsearch.api.app import create_app
from clinsearch.service.app_service import ClinSearchAppService


def test_serve_dashboard_index_html(test_index_environment: dict[str, Any]) -> None:
    """Verify GET / serves dashboard index.html with safety notice and components."""
    env = test_index_environment
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )
    app = create_app(service=service)
    client = TestClient(app)

    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "ClinSearch" in response.text
    assert "Biomedical Research Notice" in response.text
    assert "Ask ClinSearch" in response.text
    assert "Search Literature" in response.text
    assert "Claim Grounding Verification" in response.text


def test_serve_static_assets(test_index_environment: dict[str, Any]) -> None:
    """Verify static CSS and JavaScript files are served correctly."""
    env = test_index_environment
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )
    app = create_app(service=service)
    client = TestClient(app)

    # CSS
    css_res = client.get("/static/style.css")
    assert css_res.status_code == 200
    assert "text/css" in css_res.headers.get("content-type", "")
    assert "--primary" in css_res.text
    assert "pulse-highlight" in css_res.text

    # JS
    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200
    content_type = js_res.headers.get("content-type", "")
    assert ("application/javascript" in content_type) or ("text/javascript" in content_type)
    assert "fetchAppStatus" in js_res.text
    assert "scrollToEvidence" in js_res.text


def test_serve_loading_animations(test_index_environment: dict[str, Any]) -> None:
    """Verify the loading-animation script is served and wired into the dashboard."""
    env = test_index_environment
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )
    client = TestClient(create_app(service=service))

    page = client.get("/")
    assert 'id="loader-canvas"' in page.text
    assert "/static/loaders.js" in page.text
    assert 'id="how-vessel"' in page.text

    js_res = client.get("/static/loaders.js")
    assert js_res.status_code == 200
    assert "ClinLoaders" in js_res.text
    assert "prefers-reduced-motion" in js_res.text
    effects_res = client.get("/static/effects.js")
    assert "flyTo" in effects_res.text
    assert "dockHeroHelix" in client.get("/static/app.js").text

    for loader_id in ("helices", "flow", "pulse", "centrifuge", "mitosis", "neurons", "plate"):
        assert f"{loader_id}:" in js_res.text


def test_serve_splash_screen(test_index_environment: dict[str, Any]) -> None:
    """Verify the splash screen is in the page and its script and styles are served."""
    env = test_index_environment
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )
    client = TestClient(create_app(service=service))

    page = client.get("/")
    assert 'id="splash"' in page.text
    assert 'id="splash-canvas"' in page.text
    # The splash script needs the loaders, so it must load after them.
    assert page.text.index("/static/loaders.js") < page.text.index("/static/splash.js")

    js_res = client.get("/static/splash.js")
    assert js_res.status_code == 200
    assert "ClinLoaders" in js_res.text
    assert "is-leaving" in js_res.text

    css_res = client.get("/static/style.css")
    assert ".splash.is-leaving" in css_res.text
    assert "splash-fallback" in css_res.text
