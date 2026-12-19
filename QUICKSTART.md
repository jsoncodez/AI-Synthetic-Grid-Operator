# Quick start: Grid AI Operator

Run all commands from the project folder.

**1. See the results**:

```bash
python3 -m http.server 8000 --directory frontend
```

Open http://localhost:8000. Stop with Ctrl+C.

**2. Try the page:**

- **Operator** (top left): switch between no AI, search, deep Q-learning and the hybrid. The map,
  stat tiles and charts follow.
- **▶ Play** runs it hour by hour,
  **Speed** sets how fast, the **hour** slider jumps within the day.
- **AI activity** (under the map) lists each breaker the AI opened or closed this hour, and why.
- **AI Agent Operator Results** (under the map) compares all four over 2023–2026.
