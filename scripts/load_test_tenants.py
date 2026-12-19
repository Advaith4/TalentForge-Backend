"""Multi-tenant load and isolation check against a running TalentForge API (staging only).

Each tenant entry signs in with its own staff account, then all tenants send interleaved
read requests at the chosen concurrency. The run fails if any request errors, or if a
response contains another tenant's marker text (for example a department name that exists
only in that tenant).

Usage:
    python -m scripts.load_test_tenants https://staging.example.com/api tenants.json \
        --requests 50 --concurrency 20

tenants.json (keep it out of git; use staging accounts only):
    [{"slug": "acme", "public_id": "<tenant uuid>", "username": "acme-hr", "password": "...",
      "marker": "Acme-only dept"}, ...]
Omit "public_id" for the default organization. Others need TENANT_SWITCHING_ENABLED=true.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

READ_PATHS = ("/departments", "/jobs", "/employees")


async def _login(client: httpx.AsyncClient, tenant: dict) -> dict:
    response = await client.post("/auth/login", json={"username": tenant["username"], "password": tenant["password"]})
    response.raise_for_status()
    body = response.json()
    if tenant.get("public_id"):  # Login lands in the default organization; switch to the target one.
        switch = await client.post(
            "/auth/switch-tenant", headers={"Authorization": f"Bearer {body['access_token']}"},
            json={"tenant_public_id": tenant["public_id"]},
        )
        switch.raise_for_status()
        body = switch.json()
    return {"Authorization": f"Bearer {body['access_token']}"}


async def run(base_url: str, tenants: list[dict], requests: int, concurrency: int) -> int:
    gate = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    failures: list[str] = []
    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=30) as client:
        headers = [await _login(client, tenant) for tenant in tenants]

        async def probe(index: int, number: int) -> None:
            path = READ_PATHS[number % len(READ_PATHS)]
            async with gate:
                started = time.perf_counter()
                try:
                    response = await client.get(path, headers=headers[index])
                except httpx.HTTPError as error:
                    failures.append(f"{tenants[index]['slug']} {path}: {error!r}")
                    return
                latencies.append(time.perf_counter() - started)
            if response.status_code >= 400:
                failures.append(f"{tenants[index]['slug']} {path}: HTTP {response.status_code}")
            for other, tenant in enumerate(tenants):
                if other != index and tenant.get("marker") and tenant["marker"] in response.text:
                    failures.append(f"CROSS-TENANT: {tenants[index]['slug']} saw {tenant['slug']} on {path}")

        await asyncio.gather(*(probe(i, n) for n in range(requests) for i in range(len(tenants))))

    latencies.sort()
    if latencies:
        p95 = latencies[max(0, int(len(latencies) * 0.95) - 1)]
        print(f"{len(latencies)} responses, {len(tenants)} tenants, concurrency {concurrency}: "
              f"median {statistics.median(latencies) * 1000:.0f} ms, p95 {p95 * 1000:.0f} ms, "
              f"max {latencies[-1] * 1000:.0f} ms")
    for failure in failures[:50]:
        print("FAIL", failure)
    cross = sum(failure.startswith("CROSS-TENANT") for failure in failures)
    print(f"{len(failures)} failures ({cross} cross-tenant)")
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base_url", help="API base URL including /api")
    parser.add_argument("tenants_file", type=Path)
    parser.add_argument("--requests", type=int, default=50, help="requests per tenant")
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()
    tenants = json.loads(args.tenants_file.read_text(encoding="utf-8"))
    if len(tenants) < 2:
        parser.error("use at least two tenants so isolation is exercised")
    sys.exit(asyncio.run(run(args.base_url, tenants, args.requests, args.concurrency)))


if __name__ == "__main__":
    main()
