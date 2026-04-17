"""FastAPI application entrypoint."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import (
    get_redoc_html,
    get_swagger_ui_html,
    get_swagger_ui_oauth2_redirect_html,
)
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.logger import logger
from app.db.session import init_db
from app.routers import document_match, documents, feedback, rag, row_iteration


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting {} | env={}", settings.app_name, settings.app_env)
    try:
        init_db()
    except Exception as e:
        logger.exception("DB init failed: {}", e)
        raise

    # Surface critical operational warnings as an obvious banner so they
    # don't get lost in the noise of startup logs. These are the things
    # that silently degrade query quality if missed.
    from app.services.embedding_service import embedding_service
    from app.services.vision_service import vision_service

    issues = []
    if not vision_service.available:
        issues.append("vision (image table extraction)")
    if embedding_service.mock:
        issues.append("embeddings (semantic retrieval)")

    if issues:
        banner = "=" * 78
        logger.warning("\n" + banner)
        logger.warning("DEGRADED MODE — the following subsystems are NOT using OpenAI:")
        for item in issues:
            logger.warning("  • {}", item)
        logger.warning("Set OPENAI_API_KEY in your .env to enable them.")
        logger.warning("GET / for full mode/warnings JSON.")
        logger.warning(banner)
    else:
        logger.info("All subsystems operational with OpenAI.")

    yield
    logger.info("Shutting down {}", settings.app_name)


app = FastAPI(
    title="RAG Document Intelligence Platform",
    description=(
        "Production-style RAG backend: hybrid retrieval, row-level grounding, "
        "citations, audit, and feedback."
    ),
    version="0.1.0",
    lifespan=lifespan,
    # Disable the default Swagger and ReDoc routes. We serve them ourselves
    # below using assets that ship inside the container, so /docs works
    # even when the browser cannot reach cdn.jsdelivr.net (corporate
    # proxies, offline dev, ad blockers all break the default version).
    docs_url=None,
    redoc_url=None,
)

# CORS — wide open for dev; tighten in prod.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(document_match.router)
app.include_router(row_iteration.router)
app.include_router(rag.router)
app.include_router(feedback.router)


# ---------- Self-hosted API docs ----------
# Vendor Swagger UI assets so /docs always loads, even without internet.
# Files are downloaded once at image build time (see Dockerfile).
_static_root = Path(__file__).resolve().parent.parent / "static"
if _static_root.exists():
    app.mount("/static", StaticFiles(directory=str(_static_root)), name="static")


@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    """Self-hosted Swagger UI. Avoids the cdn.jsdelivr.net dependency that
    breaks /docs on offline machines, behind corporate proxies, or with
    aggressive ad blockers."""
    swagger_js = "/static/swagger-ui-bundle.js"
    swagger_css = "/static/swagger-ui.css"

    # If vendored assets are missing (e.g. someone ran outside Docker
    # and didn't run `scripts/fetch_docs_assets.sh`), fall back to the
    # CDN with a prominent note so they know what to fix.
    if not (_static_root / "swagger-ui-bundle.js").exists():
        swagger_js = (
            "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"
        )
        swagger_css = (
            "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css"
        )

    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title + " — API docs",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        swagger_js_url=swagger_js,
        swagger_css_url=swagger_css,
    )


@app.get(
    app.swagger_ui_oauth2_redirect_url or "/docs/oauth2-redirect",
    include_in_schema=False,
)
async def swagger_ui_redirect():
    return get_swagger_ui_oauth2_redirect_html()


@app.get("/redoc", include_in_schema=False)
async def custom_redoc_html():
    redoc_js = "/static/redoc.standalone.js"
    if not (_static_root / "redoc.standalone.js").exists():
        redoc_js = (
            "https://cdn.jsdelivr.net/npm/redoc@next/bundles/redoc.standalone.js"
        )
    return get_redoc_html(
        openapi_url=app.openapi_url,
        title=app.title + " — ReDoc",
        redoc_js_url=redoc_js,
    )

# Serve extracted images at /images/<doc_id>/<filename>
_images_root = Path(settings.upload_dir) / "images"
_images_root.mkdir(parents=True, exist_ok=True)
app.mount("/images", StaticFiles(directory=str(_images_root)), name="images")


@app.get("/")
def root():
    """Returns app info AND the operational mode of every external dependency.

    Check this first when something is misbehaving — `vision_enabled: false`
    means image tables won't be extracted, regardless of how the rest of
    the pipeline is configured.
    """
    from app.services.embedding_service import embedding_service
    from app.services.ocr_service import ocr_service
    from app.services.vision_service import vision_service

    warnings = []
    if not vision_service.available:
        warnings.append(
            "VISION DISABLED: OPENAI_API_KEY is not set. Images and tables "
            "embedded inside images (exhibits, scans, figures) will fall back "
            "to tesseract OCR which CANNOT preserve table structure. Set "
            "OPENAI_API_KEY in your .env or compose environment to enable "
            "structured table extraction from images."
        )
    if embedding_service.mock:
        warnings.append(
            "EMBEDDINGS IN MOCK MODE: deterministic hash-based pseudo-embeddings "
            "are in use. Retrieval quality will be poor and ordering between "
            "similar chunks will be near-random. Set OPENAI_API_KEY for real "
            "semantic embeddings."
        )
    if not ocr_service.available:
        warnings.append(
            "OCR DISABLED: tesseract binary not found. Images will not have "
            "any text extracted (vision will still work if enabled)."
        )

    return {
        "app": settings.app_name,
        "env": settings.app_env,
        "modes": {
            "vision_enabled": vision_service.available,
            "vision_model": vision_service.model if vision_service.available else None,
            "embeddings_enabled": not embedding_service.mock,
            "embedding_model": (
                embedding_service.model if not embedding_service.mock else "mock-hash"
            ),
            "ocr_enabled": ocr_service.available,
            "sqlite_dev": settings.use_sqlite_dev,
        },
        "warnings": warnings,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    """Liveness + readiness probe. Always returns 200 if the app process is up,
    but includes degraded subsystem flags so monitoring can alert on them."""
    from app.services.embedding_service import embedding_service
    from app.services.vision_service import vision_service
    return {
        "status": "ok",
        "vision": "ok" if vision_service.available else "degraded",
        "embeddings": "ok" if not embedding_service.mock else "degraded",
    }
