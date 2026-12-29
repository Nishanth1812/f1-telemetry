# F1 Telemetry Lab brand guide

![F1 Telemetry Lab banner](banner.png)

**Line:** Synthetic vehicle telemetry, contract-driven streaming, and reproducible Parquet replay.

## Idea

The brand mirrors the pit-wall instrumentation desk already built in `web/src/styles.css`: matte dark carbon, hairline instrument dividers, tabular monospace telemetry readouts, and the four-corner channel colours (`FL`, `FR`, `RL`, `RR`).

## Mark

- [mark.svg](mark.svg) — a four-corner telemetry reticle (`#58a6ff`, `#d2a8ff`, `#3fb950`, `#f0883e`) framing a crisp white channel trace over a carbon datum.
- Keep the geometry sharp and flat; avoid racing-stripe clichés or neon glows.

## Colour

| Role | Hex | Use |
|---|---|---|
| Carbon surface | `#0b0f14` | Primary canvas |
| Raised panel | `#131a22` | Instrument frames and tables |
| Border | `#2a3542` | Hairlines and trace grid |
| Alabaster text | `#e8edf2` | Primary values and headings |
| Slate muted | `#93a2b8` | Labels, units, timestamps |
| Channel blue (FL) | `#58a6ff` | Primary trace, active scenario, links |
| Healthy green (RL) | `#3fb950` | Nominal cadence, connected state |
| Delta amber | `#d8a026` | Synthetic caveat, p95 tail-delay bars |
| Corner orange (RR) | `#f0883e` | Rear-right channel accent |

## Typography

- **Display:** `Space Grotesk` (600–700, tight tracking) for headings and wordmark.
- **Data & UI:** `IBM Plex Mono` (`font-variant-numeric: tabular-nums`) for telemetry numbers, channel rates, and commands, paired with system sans for explanatory prose.

## Honesty rule

Always state plainly that the vehicle model is **synthetic and uncalibrated**; never imply real Formula 1 performance prediction.

## Files

| File | Use |
|---|---|
| [mark.svg](mark.svg) | Favicon and square mark |
| [banner.png](banner.png) | README header (`1280×360`) |
| [social-preview.png](social-preview.png) | GitHub social preview and Open Graph card (`1280×640`) |
