# Deployment

The engine listens on `127.0.0.1:21121` and serves plain HTTP. In production it sits behind an HTTPS reverse proxy and requires an API key.

## Listen and authenticate

```bash
export HYPER_ENGINE_API_KEY=$(openssl rand -hex 32)
bash scripts/serve_public.sh                      # binds 0.0.0.0:21121
```

Equivalent:

```bash
HYPER_ENGINE_HOST=0.0.0.0 HYPER_ENGINE_API_KEY=<token> python -m hyper_engine api
```

When `HYPER_ENGINE_API_KEY` is set, every route except `/`, `/health`, `/docs`, `/docs/oauth2-redirect` and `/openapi.json` requires `X-API-Key: <token>` or `Authorization: Bearer <token>`. A missing or wrong key returns 401. An empty value disables authentication.

## TLS and reverse proxy

The engine does not provide TLS. Do not expose port 21121 directly to the internet.

Caddy:

```caddyfile
hyper.example.com {
    reverse_proxy 127.0.0.1:21121
}
```

Nginx:

```nginx
server {
    listen 443 ssl;
    server_name hyper.example.com;
    ssl_certificate     /etc/ssl/hyper.crt;
    ssl_certificate_key /etc/ssl/hyper.key;
    location / {
        proxy_pass http://127.0.0.1:21121;
        proxy_set_header Host $host;
        proxy_read_timeout 600s;   # training requests can run long
    }
}
```

Without a public IP, use a tunnel: `cloudflared tunnel --url http://127.0.0.1:21121` or `ngrok http 21121`.

## Docker Compose

```bash
cp deploy/.env.example deploy/.env     # set HYPER_ENGINE_API_KEY
docker compose -f deploy/docker-compose.yml up -d --build
docker compose -f deploy/docker-compose.yml logs -f
```

The container runs as uid 10001 with a read-only root filesystem, all capabilities dropped and `no-new-privileges`. Data lives in the `/data` volume, the healthcheck calls `/health`, and the port is published on `127.0.0.1` unless `HYPER_ENGINE_BIND` is changed.

## systemd

`deploy/hyperagent-engine.service` documents its installation in the header: create the `hyperagent` user, install the code under `/opt/HypergraphAgent` with a virtual environment, write `/etc/hyperagent/engine.env` (mode 600) and enable the unit. Data is stored in `/var/lib/hyperagent` (`StateDirectory`).

## Data and backups

All persistent data is under `HYPERAGENT_DATA_ROOT` (`/data` in the container): datasets, model artifacts and `progress.sqlite3`. Back up that directory. `progress.sqlite3` uses WAL, so stop the service or copy the `-wal` and `-shm` files together with it.

## Production notes

- The token is a password: never commit it and never bake it into an image.
- Rate limits and IP allow-lists belong to the reverse proxy.
- One API key covers every tool; there is no per-user auth or quota.
- `/health` is exempt from authentication by design.
