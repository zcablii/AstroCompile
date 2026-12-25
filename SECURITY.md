# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `1.0.x` | Yes |

## Reporting a Vulnerability

If you discover a security vulnerability in **AstroCompile** (such as unsafe path traversal in dataset loaders, untrusted deserialization, web demo cross-site scripting, or credential exposure in scripts), please report it privately rather than opening a public GitHub issue:

* **Contact**: Yuxuan Li — [yuxuan.li.17@alumni.ucl.ac.uk](mailto:yuxuan.li.17@alumni.ucl.ac.uk)
* **Subject**: `[AstroCompile Security] <Brief Description>`

We aim to acknowledge reports within 72 hours and provide a coordinated remediation plan.

## Security & Integrity Architecture

* **Read-Only Public Planetary Ingestion**: All remote sensing fetchers perform read-only HTTPS Range-Read queries against official public NASA PDS4, USGS Astrogeology, and ASU endpoints—no cloud write credentials are required or stored.
* **Local-First VLM Execution**: The vision-language compiler defaults to a local loopback endpoint (`http://127.0.0.1:8091/v1`) via `ASTROCOMPILE_VLM_URL` and never requires hardcoding external API keys into source files.
* **Zero-Backend Static Web Demo**: The public product website and 3D interactive showcase (`demo_app/`) execute client-side terramechanics simulation in the browser with no server-side execution surface.
* **Cryptographic Benchmark Sealing**: Blind-test ground truth splits are excluded from public code/dataset releases and protected locally with strict `chmod 700/600` permissions and SHA-256 verification manifests.
