# The public MCP server (wnyload/mcp_server.py --web). It only looks up finished results, so the image
# holds no models, no training data and no part of the daily job. docker-compose.yml locks it down.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY requirements-lock-mcp.txt .
RUN pip install --no-cache-dir -r requirements-lock-mcp.txt
COPY wnyload/__init__.py wnyload/config.py wnyload/features.py wnyload/lineup.py wnyload/mcp_server.py ./wnyload/
COPY reports/test_forecasts.csv ./reports/

USER nobody
CMD ["python", "-m", "wnyload.mcp_server", "--web"]
