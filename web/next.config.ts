import type { NextConfig } from "next";

// Production: a static export served by the FastAPI app (same origin as /api and /mcp).
// Development: `next dev` proxies /api to the local backend (`askmycv serve`).
const api = process.env.ASKMYCV_API ?? "http://127.0.0.1:8000";

const config: NextConfig =
  process.env.NODE_ENV === "development"
    ? { rewrites: async () => [{ source: "/api/:path*", destination: `${api}/api/:path*` }] }
    : { output: "export", trailingSlash: true, images: { unoptimized: true } };

export default config;
