# CLAUDE.md

This file provides guidance to Claude Code when working on this project.

## Project Overview

claude-code-model-gateway is a command-line application built with Python using the Click framework.

## Development Commands

### Installation
```bash
pip install -e .              # Install in editable mode
pip install -e ".[dev]"       # Install with dev dependencies
pip install -r requirements.txt  # Install from requirements
```

### Testing
```bash
pytest                        # Run all tests
pytest -v                     # Run with verbose output
pytest --cov=src              # Run with coverage
pytest -k test_name           # Run specific test
```

### Code Quality
```bash
black src tests               # Format code
ruff check src tests          # Lint code
ruff check --fix src tests    # Auto-fix lint issues
```

### Running
```bash
python -m src.main            # Run from module
claude-code-model-gateway              # Run installed command
```

## Architecture

This is a standard Click CLI application structure:

- `src/__init__.py` - Package initialization with version
- `src/main.py` - Entry point that calls cli.main()
- `src/cli.py` - CLI commands using Click decorators
- `tests/` - Test files using pytest

## Code Style

- Follow PEP 8 conventions
- Use `black` for formatting (line length: 88)
- Use `ruff` for linting
- Type hints are encouraged
- Add docstrings to all functions and commands
- Keep functions small and focused
- Add tests for new functionality

## Adding New Commands

1. Open `src/cli.py`
2. Add a new function with `@main.command()` decorator
3. Use Click decorators for arguments and options
4. Add tests in `tests/test_cli.py`

Example:
```python
@main.command()
@click.argument("filename")
@click.option("--output", "-o", default="output.txt", help="Output file")
def process(filename: str, output: str):
    """Process a file and write results.

    FILENAME is the input file to process.
    """
    click.echo(f"Processing {filename} -> {output}")
```

## Dependencies

- `click` - CLI framework (similar to Cobra for Go)
- `pytest` - Testing framework
- `black` - Code formatter
- `ruff` - Fast Python linter

Add new dependencies:
```bash
pip install package-name
# Then add to pyproject.toml dependencies
```

## Testing

Write tests in `tests/` directory with `test_` prefix.

Example:
```python
from click.testing import CliRunner
from src.cli import main

def test_my_command():
    runner = CliRunner()
    result = runner.invoke(main, ["mycommand", "arg"])
    assert result.exit_code == 0
    assert "expected output" in result.output
```

## Built-in Providers

Built-in provider templates live in `src/providers.py` (`_BUILTIN_PROVIDERS` map + `_PROVIDER_ALIASES`). OpenAI-compatible providers (openai, openrouter, local, **do_inference**) reuse `OpenAITranslator` — the alias set is in `src/translators/registry.py` `_get_builtin_translator`. To add an OpenAI-compatible provider: add a `_xxx_provider()` template, register it in `_BUILTIN_PROVIDERS`, add the name to the OpenAI tuple in the translator registry, and add it to the `--from-builtin` Choice in `src/cli.py`. **DigitalOcean Inference** (`do_inference`, alias `digitalocean`): `https://inference.do-ai.run/v1`, Bearer auth, `DO_INFERENCE_API_KEY`, default `meta-llama/Llama-3.3-70B-Instruct` — added for Factory's PRD-AIControlPlane Phase 3.

## Remote Config Pull (centrally managed routing)

`src/remote_config.py` lets an external control plane own this gateway's
model→provider routing by serving a JSON config document the gateway polls.
Any producer works (config service, static file, orchestrator); AI Project
Factory is one such producer (it renders the document from its admin model
catalog — see PLAN-GatewayModelRouting in that project).

- `route serve --remote-config-url URL --remote-config-token TOKEN
  [--remote-config-interval 60]` (env: `GATEWAY_REMOTE_CONFIG_URL`,
  `GATEWAY_REMOTE_CONFIG_TOKEN`, `GATEWAY_REMOTE_CONFIG_INTERVAL`) starts a
  `RemoteConfigPuller` daemon thread that GETs the document (bearer auth; a
  bare base URL assumes `/api/gateway/config`, a URL with a path is used
  as-is), translates the payload (providers instantiated from built-in
  templates via `from_builtin`; `routing_rules` →
  `config.extra["routing_rules"]`), persists it to the config file when a path
  is resolvable (`-c` / `GATEWAY_CONFIG`, created if missing), and hot-applies
  it via `src.gateway.apply_config()`.
- `apply_config(server, config, ...)` rebuilds the interceptor chain
  (`create_default_chain`) and swaps it + the config on the handler class and
  server instance — the serving path routes via the chain's
  ModelRoutingInterceptor, NOT a standalone Router, so swapping a Router would
  do nothing. In-flight requests keep their old chain.
- Failure behavior: fetch/translate errors are logged and the last-good config
  is kept; unchanged payloads are skipped; interval is clamped to ≥5s.
- The remote never ships credentials — upstream keys (`ANTHROPIC_API_KEY`,
  `OPENROUTER_API_KEY`, `DO_INFERENCE_API_KEY`) must be set in this gateway's
  environment (`service/conf/environment`).
- The systemd units (`service/systemd/*.service`) run `route serve` (the
  multi-provider router). The `gateway` command is a separate Anthropic-only
  passthrough with no routing — remote config does not apply to it.
- Tests: `tests/test_remote_config.py` (translation, fetch auth + URL rules,
  puller lifecycle/skip/failure, hot-apply).

## Generated by AI Project Factory

This project was initialized by AI Project Factory.
Modify this file to add project-specific guidance for Claude Code.
