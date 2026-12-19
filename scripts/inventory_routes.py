"""Print the mounted HTTP API inventory, including routes hidden from OpenAPI."""

from fastapi.routing import APIRoute

from src.main import app


def iter_routes(routes, prefix=""):
    for route in routes:
        if isinstance(route, APIRoute):
            for method in sorted(route.methods):
                yield prefix + route.path, method, route
        elif hasattr(route, "original_router"):
            yield from iter_routes(route.original_router.routes, prefix + route.include_context.prefix)
        elif hasattr(route, "path") and hasattr(route, "methods"):
            for method in sorted(route.methods):
                yield prefix + route.path, method, route


def main():
    openapi_paths = app.openapi()["paths"]
    print("| Method | Path | Handler | OpenAPI security schemes |")
    print("| --- | --- | --- | --- |")
    for path, method, route in sorted(iter_routes(app.routes), key=lambda row: row[:2]):
        operation = openapi_paths.get(path, {}).get(method.lower(), {})
        schemes = sorted({name for entry in operation.get("security", []) for name in entry})
        security = ", ".join(schemes) or ("None declared" if operation else "Outside OpenAPI")
        print(f"| {method} | `{path}` | `{route.endpoint.__module__}.{route.endpoint.__name__}` | {security} |")


if __name__ == "__main__":
    main()
